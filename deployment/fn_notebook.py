"""Serve Flash-Next (K5) on four L4s and run the Mini/NsJail controller.

Modes (ARC2_RUN_MODE): TEST solves the attached public evaluation tasks for a
bounded window, pacing as the full run would, and scores finished tasks;
COMPETITION solves the hidden tasks until the paced notebook deadline.
Live log: one STATUS line a minute, a line per task start/finish and per
pacer decision; full rows go to heartbeat.jsonl.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import shlex
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import httpx

from arcagi2 import config, files, jail, jail_runtime, lifecycle, submission
from arcagi2 import main as controller
from arcagi2.telemetry import gpu_sample

ALIAS = "flash-next-k5"
PORT = 18780
ENDPOINT = f"http://127.0.0.1:{PORT}/v1"
MAX_MODEL_LEN = 262144
PROBE_TOKENS = 250_000
SEQUENCES = 48
CLEANUP_SECONDS = 180
CODE = pathlib.Path(__file__).resolve().parents[1]
PATCHES = (
    "fn-kv-geometry-v032.diff",
    "0001-qsa-nvfp4-sw-kv-rev4.patch",
    "0001-qwen4exp-pp-ple-guards-and-stage-owned-vocab.patch",
    "0002-kv-planning-pp-54793-54795.patch",
    "0006-fn-mamba-latest-decode-checkpoint.patch",
    "0007-fn-c2-ple-into-gdn-group.patch",
    "0008-fn-gdn-w8a16-marlin.patch",
    "0009-fn-w8a16-qsa-lmhead.patch",
    "0010-fn-host-embed.patch",
    "0011-fn-blocklog.patch",
    "0012-fn-w8-check-all-hashes.patch",
    "0014-fn-pp-balance.patch",
    "0016-fn-w3-moe.patch",
    "0021-k5v4-output-end.patch",
    "0022-k5v41-stop-fence.patch",
    # W4 + P384: prune routed experts while loading (VLLM_FN_KEEP_MAP); inert
    # without that variable, and 0016 stays inert with VLLM_FN_W3MOE=0.
    "0017-fn-keep-map-load.patch",
    # Inert unless VLLM_FN_OFFLOAD_V4=1: keeps V4 output-end hits when a
    # host KV offload connector is active (0021 disables them otherwise).
    "0033-fn-offload-v4.patch",
)
# INT8 projections of K4 (GDN in/out, QSA qkv/o; lm_head via its own flag).
W8_TARGETS = (r".*\.(linear_attn\.(in_proj_qkvz|out_proj)"
              r"|self_attn\.(qkv_proj|o_proj))$")
# K5 = K4 + balanced PP decode (0014) + W3 gate/up MoE kernel (0016) on the
# ARC-pruned 384-expert checkpoint, 40 sequences. K4 = K3b + C2-PLE + INT8 dense (0008/0009) + host embedding (0010), in the
# 64K-output submission shape: 120K context, 20 sequences. Utilization is
# 0.96 only: at 0.97 K4 starts but runs out of memory on the first request
# (lazy sparse-indexer buffer), which a startup ladder cannot catch; 0.98
# leaves NCCL no memory for its lazy pipeline communicator.
ENGINE_ENV = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "64",
    "PYTORCH_ALLOC_CONF": (
        "pinned_max_round_threshold_mb:1024,pinned_max_cached_size_mb:1024"
    ),
    "VLLM_FN_MAMBA_DECODE_CKPT": "1",
    "VLLM_QWEN4EXP_PP": "1",
    "VLLM_PP_LAYER_PARTITION": "24,24",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_QSA_NVFP4_SW": "1",
    "VLLM_QSA_NVFP4_SW_PREFILL": "staging",
    "VLLM_FN_C2_PLE": "1",
    "VLLM_FN_GDN_W8": "1",
    "VLLM_FN_GDN_W8_CHECK": "1",
    "VLLM_FN_LM_HEAD_W8": "1",
    "VLLM_FN_GDN_W8_TARGETS": W8_TARGETS,
    "VLLM_FN_HOST_EMBED": "1",
    "VLLM_FN_PP_BALANCE": "1",
    "VLLM_FN_W3MOE": "0",  # W4 experts (W3 costs ~11 grids, no L4 speed gain)
    # V6: V3 bounded leases + V4 exact output-end checkpoints (0021) with the
    # V4.1 async-PP2 stop fence (0022) and the task lifecycle. Top-p splits stay
    # stock: 8 splits were not mask-exact. VLLM_API_KEY is generated in run().
    "VLLM_K5_CHECKPOINTS": "1",
    "VLLM_K5_PIN_MAX_FRAC": "0.25",
    "VLLM_K5_PIN_RESERVE_FRAC": "0.10",
    "VLLM_K5_RETAIN_TASK_CHECKPOINT": "1",
    "VLLM_K5_OUTPUT_END_CHECKPOINTS": "1",
    "VLLM_K5_TASK_API": "1",
    "VLLM_K5_TOPP_SPLITS": "0",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
# Host-RAM KV offload (vLLM OffloadingConnector). 0 = off (default). When on,
# prefix-cache blocks (attention KV + recurrent state) are also kept in host
# RAM and restored instead of re-prefilled after eviction. Kaggle 4xL4 11-01:
# 3x-oversubscribed pool, prefix hit 0% -> 85-88%, gen tok/s +32-42%.
KV_OFFLOAD_GB = int(os.environ.get("K5_KV_OFFLOAD_GB", "0"))
# Host RAM kept free at engine start: n-gram/PLE embedding tables loaded by
# the engine (~70-80 GiB on 4xL4) + 48 task jails and the OS (~24 GiB).
KV_OFFLOAD_HOST_MARGIN_GB = int(os.environ.get("K5_KV_OFFLOAD_MARGIN_GB", "104"))
if KV_OFFLOAD_GB:
    ENGINE_ENV["VLLM_FN_OFFLOAD_V4"] = "1"


def kv_offload_gb() -> int:
    """Requested offload size capped by host RAM available before engine load."""
    if KV_OFFLOAD_GB <= 0:
        return 0
    try:
        avail_kb = next(int(line.split()[1]) for line in
                        open("/proc/meminfo") if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return 0
    gb = min(KV_OFFLOAD_GB, avail_kb // (1 << 20) - KV_OFFLOAD_HOST_MARGIN_GB)
    return gb if gb >= 8 else 0


# After boot the engine's host tables and the pinned offload region are fully
# allocated; only the task jails (<= memory_mib each) and caches grow later.
HOST_RAM_MIN_FREE_GB = int(os.environ.get("K5_HOST_RAM_MIN_FREE_GB", "24"))


def host_ram_free_gb() -> float | None:
    try:
        return next(int(line.split()[1]) for line in open("/proc/meminfo")
                    if line.startswith("MemAvailable:")) / (1 << 20)
    except (OSError, StopIteration, ValueError):
        return None


def kv_offload_args() -> list[str]:
    gb = kv_offload_gb()
    if not gb:
        return []
    return ["--kv-transfer-config", json.dumps({
        "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": gb << 30,
                                      # default stores prompts only
                                      "offload_prompt_only": False}})]


METRICS = {
    "gen": "vllm:generation_tokens_total",
    "prompt": "vllm:prompt_tokens_total",
    "hits": "vllm:prefix_cache_hits_total",
    "queries": "vllm:prefix_cache_queries_total",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "kv": "vllm:kv_cache_usage_perc",
    "preempt": "vllm:num_preemptions_total",
    # Host-RAM offload hits (0 without a connector); counted as hits below.
    "ext_hits": "vllm:external_prefix_cache_hits_total",
}


def say(event: str, **fields) -> None:
    print(json.dumps({"event": event, "unix": round(time.time(), 1), **fields}),
          flush=True)


def engine_command(model: pathlib.Path, utilization: float) -> list[str]:
    """K4's measured arguments with the submission's context and batch."""
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model),
        "--served-model-name",
        ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--language-model-only",
        "--dtype",
        "bfloat16",
        "--generation-config",
        "vllm",
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-prompt-tokens-details",
        "--enable-expert-parallel",
        "--engram-config",
        '{"cpu_offload": true, "use_thp": true}',
        "--tensor-parallel-size",
        "2",
        "--pipeline-parallel-size",
        "2",
        "--kv-cache-dtype",
        "nvfp4",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(SEQUENCES),
        "--gpu-memory-utilization",
        f"{utilization:.2f}",
        "--max-num-batched-tokens",
        "1024",
        "--compilation-config",
        '{"cudagraph_capture_sizes": [1, 2, 4, 6, 8, 10, 12, 16, 20, 24]}',
        "--attention-config",
        '{"indexer_kv_dtype": "fp8"}',
        "--enable-prefix-caching",
        "--async-scheduling",
    ] + kv_offload_args()


def settings() -> config.Config:
    profile = pathlib.Path(config.__file__).with_name("flashnext.json")
    return config.load(profile)


def clean_env(**extra) -> dict:
    """The engine and pip must not see the solver's PYTHONPATH wheels."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(extra)
    return env


def sh(command: str, root: pathlib.Path, timeout: float, env=None) -> str:
    started = time.monotonic()
    result = subprocess.run(
        ["bash", "-o", "pipefail", "-c", command],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env or clean_env(),
    )
    output = (result.stdout + result.stderr).strip()
    files.append_jsonl(
        root / "setup-commands.jsonl",
        {"command": command, "rc": result.returncode, "output": output[-4000:],
         "seconds": time.monotonic() - started},
    )
    if result.returncode:
        raise RuntimeError(f"setup command failed: {command[:80]}: "
                           f"{output[-600:]}")
    return output


def marked(output: str, marker: str) -> list[str]:
    """Return the fields of the marker line; warnings may share the stream."""
    for line in reversed(output.splitlines()):
        if line.startswith(marker + " "):
            return line.split()[1:]
    raise RuntimeError(f"{marker} line missing: {output[-300:]}")


def k4_receipt(text: str) -> dict:
    """Prove INT8 and host embedding are active; the patches only log.

    K4's server log (G1, 4 ranks): every rank reaches 48 INT8 projections,
    the two stage-1 ranks add the INT8 lm_head, load-time checks agree with
    the dequantized reference to ~1.7e-3, and both stage-0 ranks move
    embed_tokens to pinned host memory.
    """
    w8 = re.findall(r"fn A2: W8A16 Marlin on (\d+) projection\(s\) "
                    r"\(last: (\w+)\)", text)
    errors = [float(x) for x in re.findall(
        r"fn A2 check \S+ \(\d+ x \d+\): Marlin vs dequant ref rel err "
        r"([0-9.eE+-]+)", text)]
    embed = re.findall(r"fn A3: embed_tokens[^\n]*", text)
    receipt = {"w8_ranks_at_48": sum(n == "48" for n, _ in w8),
               "w8_lm_head_ranks": sum(last == "lm_head" for _, last in w8),
               "w8_checks": len(errors),
               "w8_max_rel_err": max(errors) if errors else None,
               "host_embed": embed[-1:]}
    if receipt["w8_ranks_at_48"] < 4 or receipt["w8_lm_head_ranks"] < 2:
        raise RuntimeError(f"INT8 projections not reported on all ranks: "
                           f"{receipt}")
    if not errors or max(errors) > 1e-2:
        raise RuntimeError(f"INT8 load check missing or too large: {receipt}")
    if len(embed) < 2:
        raise RuntimeError(f"host embedding not reported: {receipt}")
    return receipt


def k5_receipt(text: str) -> dict:
    """Prove the pruned W4 model is loaded: weights and KV pool size.

    Kaggle 4xL4: K4 (512 experts) 16.3-16.5 GiB of weights per rank and a
    1.64M-token KV pool; W4/384 about 12.7-13.0 GiB and 3.50M tokens (W3/384
    11.0-11.3 and 3.81-4.28M). 0014 and 0017 log little themselves, so their
    effect is checked through these.
    """
    loads = [float(x) for x in re.findall(
        r"Model loading took ([0-9.]+) GiB", text)]
    kv = [int(x.replace(",", "")) for x in re.findall(
        r"GPU KV cache size:\s*([\d,]+) tokens", text)]
    receipt = {"weights_gib": loads, "kv_tokens_max": max(kv, default=0)}
    if len(loads) < 4 or max(loads) > 14.5:
        raise RuntimeError(f"pruned weights not on all ranks: {receipt}")
    if receipt["kv_tokens_max"] < 3_000_000:
        raise RuntimeError(f"KV pool too small: {receipt}")
    return receipt


def install_k5_ext(inputs: pathlib.Path, site: pathlib.Path) -> bool:
    """Copy the lead's W3 CUDA extension next to vLLM. Only W3 imports it (0016
    loads it lazily), so a W4 run works without it and uses it if present."""
    tag = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    exts = sorted(inputs.rglob(f"k5_cuda_ext.{tag}*.so"))
    if len(exts) != 1:
        if ENGINE_ENV.get("VLLM_FN_W3MOE") == "1":
            raise RuntimeError(f"expected one k5_cuda_ext for {tag}: {exts}")
        return False
    shutil.copy(exts[0], site)
    return True


def install_engine(root: pathlib.Path, inputs: pathlib.Path) -> pathlib.Path:
    """Install vLLM 0.32 offline, apply the K5 patches, check imports."""
    wheels = sorted(inputs.rglob("vllm-0.32.0*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("expected one vLLM 0.32.0 wheel in the wheelhouse")
    say("engine_install_started", wheelhouse=str(wheels[0].parent))
    started = time.monotonic()
    py = shlex.quote(sys.executable)
    sh(f"{py} -m pip install -q --no-index --find-links "
       f"{shlex.quote(str(wheels[0].parent))} vllm==0.32.0", root, 900)
    sh(f"{py} -m pip uninstall -y -q torchaudio || true", root, 300)
    site = pathlib.Path(marked(sh(
        f"{py} -c 'import os, vllm; print(\"FN_SITE\", "
        "os.path.dirname(os.path.dirname(vllm.__file__)))'",
        root, 300), "FN_SITE")[0])
    applied = []
    for name in PATCHES:
        patch = CODE / "deployment/fn_patches" / name
        sh(f"cd {shlex.quote(str(site))} && patch -p1 --forward --batch "
           f"< {shlex.quote(str(patch))}", root, 120)
        applied.append({"name": name, "bytes": patch.stat().st_size})
    has_ext = install_k5_ext(inputs, site)
    versions = marked(sh(
        f"{py} -c 'import vllm, torch, transformers; "
        "import vllm.entrypoints.openai.api_server; "
        "import vllm.v1.core.fn_kv_geometry; "
        "import vllm.models.qwen4_exp.common.pp_ownership; "
        "import vllm.model_executor.layers.quantization.fn_gdn_w8; "
        "import vllm.model_executor.layers.fn_host_embed; "
        + ("import k5_cuda_ext; " if has_ext else "") +
        "import vllm.model_executor.layers.fused_moe.fn_w3moe; "
        "import vllm.v1.core.k5_checkpoint_lifecycle; "
        "import vllm.v1.core.k5_output_end_diagnostics; "
        "print(\"FN_VERSIONS\", vllm.__version__, torch.__version__, "
        "transformers.__version__)'", root, 600), "FN_VERSIONS")
    if versions[0] != "0.32.0" or "+cu130" not in versions[1]:
        raise RuntimeError(f"engine identity differs: {versions}")
    receipt = {"site": str(site), "patches": applied,
               "vllm": versions[0], "torch": versions[1],
               "transformers": versions[2],
               "seconds": time.monotonic() - started}
    files.atomic_json(root / "engine-install.json", receipt)
    say("engine_install_finished", seconds=round(receipt["seconds"]),
        vllm=versions[0], torch=versions[1], patches=len(applied))
    return site


KEEP_MAP = CODE / "deployment/fn_patches/arc_keep384_combined.json"
PRUNED_EXPERTS = 384


def prune_view(model: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    """W4/384 without writing weights: a directory of symlinks to the attached
    checkpoint with num_experts 384 in config.json, plus the keep map that
    patch 0017 applies while loading (kept experts renumbered by rank, router
    rows sliced). A checkpoint that already has 384 experts is used as is."""
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    if text["num_experts"] == PRUNED_EXPERTS:
        ENGINE_ENV.pop("VLLM_FN_KEEP_MAP", None)
        say("model_pre_pruned", experts=PRUNED_EXPERTS)
        return model
    if text["num_experts"] != 512:
        raise RuntimeError(f"unexpected expert count: {text['num_experts']}")
    keep = json.loads(KEEP_MAP.read_text())
    if len(keep) != 48 or any(len(v) != PRUNED_EXPERTS for v in keep.values()):
        raise RuntimeError("keep map must hold 384 experts for 48 layers")
    view = root / "model_p384"
    view.mkdir(parents=True, exist_ok=False)
    for path in sorted(model.iterdir()):
        if path.name != "config.json":
            (view / path.name).symlink_to(path)
    text["num_experts"] = PRUNED_EXPERTS
    (view / "config.json").write_text(json.dumps(config, indent=2))
    ENGINE_ENV["VLLM_FN_KEEP_MAP"] = str(KEEP_MAP)
    say("model_prune_view", path=str(view), experts=PRUNED_EXPERTS,
        files=len(list(view.iterdir())))
    return view


def find_model(inputs: pathlib.Path, root: pathlib.Path) -> pathlib.Path:
    matches = [p.parent for p in inputs.rglob("config.json")
               if "albucino" in str(p).lower() and
               (p.parent / "model.safetensors.index.json").exists()]
    if len(matches) != 1:
        raise RuntimeError("expected one attached albucino checkpoint")
    model = matches[0]
    architectures = json.loads((model / "config.json").read_text()).get(
        "architectures")
    if architectures != ["Qwen4ExpForConditionalGeneration"]:
        raise RuntimeError(f"unexpected model architecture: {architectures}")
    rows = [{"name": p.name, "bytes": p.stat().st_size}
            for p in sorted(model.iterdir()) if p.is_file()]
    files.atomic_json(root / "model-identity.json",
                      {"path": str(model), "files": rows})
    say("model_found", path=str(model), files=len(rows),
        gib=round(sum(r["bytes"] for r in rows) / 2**30, 1))
    return model


def metrics_snapshot() -> dict:
    with httpx.Client(timeout=3, trust_env=False) as client:
        text = client.get(f"http://127.0.0.1:{PORT}/metrics").text
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, rest = line.partition(" ")
        base = name.split("{", 1)[0]
        for key, metric in METRICS.items():
            if base == metric:
                values[key] = values.get(key, 0.0) + float(rest.split()[0])
    if "hits" in values:
        # A prefix restored from host RAM is not re-read: count it as a hit.
        values["gpu_hits"] = values["hits"]
        values["hits"] += values.get("ext_hits", 0.0)
    return values


class Status:
    """Print the live log from the controller's files and server metrics."""

    def __init__(self, root: pathlib.Path, tasks: dict, solutions: dict | None,
                 notebook_started: float):
        self.root = root
        self.tasks = tasks
        self.solutions = solutions
        self.notebook_started = notebook_started
        self.phase = "setup"
        self.server = None
        self.guard = False
        self.solve_root = None
        self.output = None
        self.solve_started = None
        self.solve_tokens = None
        self.stop = threading.Event()
        self.offset = 0
        self.done = 0
        self.errors = 0
        self.correct = 0.0
        self.scored = 0
        self.points = {}  # task -> latest live score; a tail retry rescores
        self.retries = 0
        self.outputs = []
        self.cap = None
        self.last = None
        self.finished = []
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)

    def _task_output(self, task_id: str) -> int:
        ledger = self.solve_root / "tasks" / task_id / "tokens.json"
        if not ledger.exists():
            return 0
        return sum(r["output_tokens"] for r in
                   json.loads(ledger.read_text())["requests"].values()
                   if r["status"] == "reported")

    def _score(self, task_id: str) -> str:
        if not self.solutions or task_id not in self.solutions:
            return ""
        predicted = json.loads(self.output.read_text()).get(task_id, [])
        truth = self.solutions[task_id]
        hits = sum(
            any(row.get(k) == answer for k in ("attempt_1", "attempt_2"))
            for row, answer in zip(predicted, truth)
        )
        self.points[task_id] = hits / len(truth)
        self.correct = sum(self.points.values())
        self.scored = len(self.points)
        return (f" correct={hits}/{len(truth)}"
                f" score={self.correct:.2f}/{self.scored}")

    def _events(self):
        path = self.solve_root / "events.jsonl" if self.solve_root else None
        if not path or not path.exists():
            return
        with path.open() as stream:
            stream.seek(self.offset)
            lines = stream.readlines()
            self.offset = stream.tell()
        for line in lines:
            row = json.loads(line)
            kind = row.get("event")
            if kind == "attempt_started":
                print(f"TASK start {row['task_id']} cap={row.get('output_cap')}"
                      f" worker={row['worker']}", flush=True)
            elif kind == "attempt_finished":
                result = row.get("result", {})
                if row.get("attempt", 1) == 1:
                    self.done += 1
                else:
                    self.retries += 1
                self.errors += bool(result.get("error"))
                self.finished.append(row)
            elif kind == "tail_retry":
                print(f"RETRY {row['task_id']} cap={row.get('cap')} "
                      f"left={row['seconds_left'] / 60:.0f}m "
                      f"running={row['running']}"
                      + (f" skipped={row['reason']}" if row.get("reason")
                         else ""), flush=True)
            elif kind == "pacer":
                self.cap = row.get("cap")
                if "rate" in row:
                    print(f"PACER cap={row['cap']} rate={row['rate']} "
                          f"left={row['seconds_left'] / 60:.0f}m "
                          f"remaining={row['remaining']} "
                          f"committed={row['committed']}", flush=True)
        # The scheduler publishes a task's final answer after logging
        # attempt_finished, then records the attempt in task.json.
        for row in list(self.finished):
            task = self.solve_root / "tasks" / row["task_id"] / "task.json"
            if not task.exists() or len(json.loads(task.read_text())[
                    "attempts_finished"]) < row.get("attempt", 1):
                continue
            self.finished.remove(row)
            result = row.get("result", {})
            out = self._task_output(row["task_id"])
            label = "done" if row.get("attempt", 1) == 1 else "retry-done"
            if label == "done":
                self.outputs.append(out)
            print(f"TASK {label} {row['task_id']} exit="
                  f"{result.get('exit_status')} out={out} "
                  f"candidates={result.get('candidates')} "
                  f"tools={result.get('tool_actions')} "
                  f"min={(result.get('seconds') or 0) / 60:.1f}"
                  f"{self._score(row['task_id'])}"
                  + (f" error={str(result['error'])[:120]}"
                     if result.get("error") else ""), flush=True)
            if self.solutions is not None:  # TEST: answers for live scoring
                predicted = json.loads(self.output.read_text()).get(
                    row["task_id"], [])
                print(f"PRED {row['task_id']} "
                      + json.dumps(predicted, separators=(",", ":")),
                      flush=True)

    def _line(self, now: float, sample: dict, gpu: dict) -> None:
        free = None
        try:
            free = min(int(float(r.split(",")[3]) - float(r.split(",")[2]))
                       for r in gpu.get("lines", []))
        except (IndexError, ValueError):
            pass
        rate = avg = None
        if self.last and "gen" in sample and "gen" in self.last[1]:
            rate = (sample["gen"] - self.last[1]["gen"]) / (now - self.last[0])
        if self.solve_started and self.solve_tokens is not None and \
                "gen" in sample and now > self.solve_started:
            avg = ((sample["gen"] - self.solve_tokens)
                   / (now - self.solve_started))
        hit = (sample["hits"] / sample["queries"] * 100
               if sample.get("queries") else None)
        # Windowed since the last line: the cumulative hit hides collapses.
        hit_w = fresh_per_gen = host_w = None
        if self.last and all(k in sample and k in self.last[1]
                             for k in ("hits", "queries", "gen")):
            dq = sample["queries"] - self.last[1]["queries"]
            dh = sample["hits"] - self.last[1]["hits"]
            dg = sample["gen"] - self.last[1]["gen"]
            if dq > 0:
                hit_w = dh / dq * 100
                de = sample.get("ext_hits", 0) - self.last[1].get("ext_hits", 0)
                host_w = de / dq * 100
            if dg > 0:
                fresh_per_gen = (dq - dh) / dg
        mem = None
        if self.solve_root is not None:
            try:
                m = json.loads((self.solve_root / "memory.json").read_text())
                mem = (f"{m['demand'] / 1e6:.2f}/{m['pool'] / 1e6:.2f}M"
                       f"_run{m['running']}_paused{len(m['paused'])}")
            except (OSError, ValueError, KeyError):
                pass
        mean_out = (sum(self.outputs) / len(self.outputs)
                    if self.outputs else None)
        fields = {
            "t": f"{(now - self.notebook_started) / 60:.0f}m",
            "phase": self.phase,
            "done": f"{self.done}/{len(self.tasks)}",
            "retries": self.retries,
            "srv_run": sample.get("running"),
            "wait": sample.get("waiting"),
            "tok_s": None if rate is None else round(rate),
            "avg_tok_s": None if avg is None else round(avg),
            "gen_M": None if "gen" not in sample
            else round(sample["gen"] / 1e6, 2),
            "prompt_M": None if "prompt" not in sample
            else round(sample["prompt"] / 1e6, 2),
            "hit": None if hit is None else f"{hit:.0f}%",
            "hit_w": None if hit_w is None else f"{hit_w:.0f}%",
            "host_w": None if host_w is None else f"{host_w:.0f}%",
            "fresh_per_gen": None if fresh_per_gen is None
            else round(fresh_per_gen, 2),
            "mem": mem,
            "ram_free": None if host_ram_free_gb() is None
            else f"{host_ram_free_gb():.0f}G",
            "kv": None if "kv" not in sample else f"{sample['kv'] * 100:.0f}%",
            "preempt": sample.get("preempt"),
            "free": free,
            "errors": self.errors,
            "cap": self.cap,
            "out_mean": None if mean_out is None else round(mean_out),
        }
        if self.solutions is not None:
            fields["score"] = f"{self.correct:.2f}/{self.scored}"
        print("STATUS " + " ".join(f"{k}={v}" for k, v in fields.items()),
              flush=True)

    def _loop(self):
        next_line = 0.0
        next_row = 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            if self.guard and self.server is not None and \
                    self.server.poll() is not None:
                files.atomic_json(self.root / "SERVER_FATAL.json", {
                    "reason": "owned vLLM server exited during inference",
                    "exit_code": self.server.returncode, "unix": time.time()})
                print("STATUS STOP server exited", flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            try:
                self._events()
            except (OSError, ValueError) as exc:
                print(f"STATUS event read error {exc}", flush=True)
            if now >= next_row:
                next_row = now + 15
                sample, gpu = {}, gpu_sample()
                try:
                    sample = metrics_snapshot()
                except (httpx.HTTPError, ValueError):
                    pass
                files.append_jsonl(self.root / "heartbeat.jsonl",
                                   {"unix": time.time(), "metrics": sample,
                                    "gpu": gpu, "phase": self.phase})
                if now >= next_line:
                    next_line = now + 60
                    self._line(now, sample, gpu)
                    if sample:
                        self.last = (now, sample)
            self.stop.wait(5)


def server_headers() -> dict:
    """The run's API key: the server guards every /v1 path with it."""
    key = os.environ.get("VLLM_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def probe_payload() -> dict:
    """One prefill of nearly the full context, one output token.

    It runs before any task so lazily allocated buffers (the sparse indexer
    workspace) are sized at the longest request, not by the first long task.
    """
    assert PROBE_TOKENS + 1 < MAX_MODEL_LEN
    return {"model": ALIAS, "max_tokens": 1, "temperature": 0,
            "prompt": [100 + i % 5000 for i in range(PROBE_TOKENS)]}


def long_context_probe(server) -> bool:
    started = time.monotonic()
    try:
        with httpx.Client(timeout=900, trust_env=False,
                          headers=server_headers()) as client:
            response = client.post(ENDPOINT + "/completions",
                                   json=probe_payload())
        ok = response.status_code == 200 and server.poll() is None
        detail = response.text[:300]
    except httpx.HTTPError as exc:
        ok, detail = False, repr(exc)[:300]
    say("long_context_probe", ok=ok, tokens=PROBE_TOKENS,
        seconds=round(time.monotonic() - started),
        detail=None if ok else detail)
    return ok


def start_server(model, root, ladder, status, deadline):
    """Start vLLM; retry at lower utilization only on OOM after weights."""
    log = (root / "server.log").open("a")
    for number, utilization in enumerate(ladder):
        command = engine_command(model, utilization)
        env = clean_env(**ENGINE_ENV, FN_KV_GEOMETRY_OUT=str(root / "geometry"))
        files.atomic_json(root / "engine-command.json",
                          {"command": command, "env": ENGINE_ENV,
                           "utilization": utilization, "try": number + 1})
        say("server_starting", utilization=utilization, try_number=number + 1)
        log.write(f"\n==== server_try {number + 1} utilization "
                  f"{utilization}\n")
        log.flush()
        server = subprocess.Popen(command, env=env, stdout=log,
                                  stderr=subprocess.STDOUT,
                                  start_new_session=True)
        status.server = server
        until = min(time.monotonic() + 1500, deadline)
        started = time.monotonic()
        with httpx.Client(timeout=5, trust_env=False,
                          headers=server_headers()) as client:
            while time.monotonic() < until:
                if server.poll() is not None:
                    break
                try:
                    response = client.get(ENDPOINT + "/models")
                    if response.status_code == 200:
                        row = next(x for x in response.json()["data"]
                                   if x["id"] == ALIAS)
                        if row.get("max_model_len") != MAX_MODEL_LEN:
                            raise RuntimeError("effective context differs")
                        text = (root / "server.log").read_text(errors="replace")
                        receipt = {
                            "utilization": utilization,
                            "startup_seconds": time.monotonic() - started,
                            "kv_tokens": re.findall(
                                r"GPU KV cache size:\s*([\d,]+) tokens",
                                text)[-1:],
                            "c2": re.findall(r"fn C2: packed[^\n]*", text)[-1:],
                            "group_sizes": re.findall(
                                r"kv cache group sizes?[^\n]*", text,
                                re.IGNORECASE)[-1:],
                            "free_memory": re.findall(
                                r"Free memory on device[^\n]*", text)[-1:],
                        }
                        if not receipt["c2"]:
                            raise RuntimeError("C2 packing not reported")
                        tried = text.split("==== server_try")[-1]
                        receipt.update(k4_receipt(tried))
                        receipt.update(k5_receipt(tried))
                        if not long_context_probe(server):
                            break
                        receipt["host_ram_free_gb"] = host_ram_free_gb()
                        receipt["kv_offload_gb"] = kv_offload_gb()
                        files.atomic_json(root / "server-ready.json", receipt)
                        say("server_ready", **receipt)
                        free_gb = receipt["host_ram_free_gb"]
                        if KV_OFFLOAD_GB and free_gb is not None and \
                                free_gb < HOST_RAM_MIN_FREE_GB:
                            # Fail in minute ~15, not hours in: rebuild with
                            # a smaller --kv-offload-gb.
                            raise RuntimeError(
                                f"host RAM after engine boot {free_gb:.0f} GiB "
                                f"< {HOST_RAM_MIN_FREE_GB} GiB with "
                                f"{receipt['kv_offload_gb']} GiB offload")
                        return server
                except httpx.HTTPError:
                    pass
                time.sleep(2)
        text = (root / "server.log").read_text(errors="replace")
        jail._stop_group(server)
        # After the weights load, startup failures are memory: KV cache,
        # graphs, or NCCL's lazy communicators ("Failed to CUDA calloc").
        loaded = "Model loading took" in text.split("server_try")[-1]
        if loaded and number + 1 < len(ladder):
            remaining = lifecycle._children_of({os.getpid()})
            if remaining != {os.getpid()}:
                raise RuntimeError("lower-utilization restart held: "
                                   "descendants remain")
            for _ in range(60):  # wait for the driver to release memory
                used = [float(r.split(",")[2]) for r in
                        gpu_sample().get("lines", [])]
                if used and max(used) < 1024:
                    break
                time.sleep(2)
            files.atomic_json(root / f"startup-fallback-{number + 1}.json", {
                "from": utilization, "to": ladder[number + 1],
                "reason": "startup failed after weight load",
                "log_tail": text[-1500:], "unix": time.time()})
            say("server_retry_lower_utilization", previous=utilization,
                next=ladder[number + 1])
            continue
        raise RuntimeError("vLLM did not become ready; see server.log tail: "
                           + text[-800:].replace("\n", " | "))
    raise RuntimeError("no utilization left to try")


def run(root: pathlib.Path, inputs: pathlib.Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    # One secret per run, in memory only, shared by server and harness.
    os.environ["VLLM_API_KEY"] = secrets.token_hex(32)
    os.environ["ARC2_K5_TASK_LIFECYCLE"] = "1"
    mode = os.environ.get("ARC2_RUN_MODE", "TEST")
    if mode not in {"TEST", "COMPETITION"}:
        raise ValueError("unexpected run mode")
    deadline = float(os.environ["ARC2_NOTEBOOK_DEADLINE"])
    notebook_started = float(os.environ["FN_NOTEBOOK_STARTED"])
    challenge = pathlib.Path(os.environ["ARC2_CHALLENGE"])
    tasks = submission.load_challenges(challenge)
    solutions = None
    if mode == "TEST" and os.environ.get("FN_SOLUTIONS"):
        solutions = json.loads(
            pathlib.Path(os.environ["FN_SOLUTIONS"]).read_text())
    output = pathlib.Path("/kaggle/working/submission.json")
    initial, origin = submission.build(tasks, {})
    files.atomic_json(output, initial)
    files.atomic_json(root / "initial-provenance.json", origin)
    seconds_per_task = float(os.environ.get("FN_SECONDS_PER_TASK", "180"))
    # The run paces (and in competition stops) at N x 3 min after the first
    # cell, never past the notebook's own deadline minus cleanup. A test
    # window stops early but paces as the full run would.
    pace_deadline = notebook_started + len(tasks) * seconds_per_task
    if mode == "COMPETITION":
        pace_deadline = min(pace_deadline, deadline - CLEANUP_SECONDS)
    stop_at = (min(pace_deadline, deadline - CLEANUP_SECONDS)
               if mode == "COMPETITION" else deadline - CLEANUP_SECONDS)
    ladder = tuple(float(x) for x in (
        os.environ.get("FN_UTIL_LADDER") or "0.96").split(","))
    files.atomic_json(root / "RUN.json", {
        "mode": mode, "tasks": len(tasks),
        "test_outputs": sum(len(t["test"]) for t in tasks.values()),
        "deadline_in_s": deadline - time.monotonic(),
        "pace_deadline_in_s": pace_deadline - time.monotonic(),
        "stop_in_s": stop_at - time.monotonic(),
        "utilization_ladder": ladder, "scored": solutions is not None})
    say("run_started", mode=mode, tasks=len(tasks),
        pace_minutes=round((pace_deadline - time.monotonic()) / 60),
        stop_minutes=round((stop_at - time.monotonic()) / 60),
        utilization_ladder=ladder)
    status = Status(root, tasks, solutions, notebook_started)
    status.start()
    server = None
    failure = None

    def cancel(*_args):
        raise InterruptedError("notebook run cancelled")

    signal.signal(signal.SIGTERM, cancel)
    dry = os.environ.get("FN_DRY_RUN") == "1"
    try:
        hardware = gpu_sample()
        files.atomic_json(root / "hardware.json", hardware)
        if not dry and (len(hardware.get("lines", [])) != 4 or any(
                "NVIDIA L4" not in x for x in hardware["lines"])):
            raise RuntimeError("this run requires exactly four L4s")
        model = prune_view(find_model(inputs, root), root)
        status.phase = "install"
        install_engine(root, inputs)
        libcuda = sh("ldconfig -p | awk '/libcuda.so.1 /{print $NF; exit}'",
                     root, 60).strip()
        if libcuda:  # Triton links -lcuda when it compiles the QSA kernels.
            link = pathlib.Path("/tmp/fn_libcuda/libcuda.so")
            link.parent.mkdir(exist_ok=True)
            if not link.exists():
                link.symlink_to(libcuda)
            os.environ["LIBRARY_PATH"] = ":".join(
                filter(None, [str(link.parent),
                              os.environ.get("LIBRARY_PATH")]))
        status.phase = "sandbox"
        binaries = [p for p in inputs.rglob("nsjail") if p.is_file()]
        if len(binaries) != 1:
            raise RuntimeError("pinned native NsJail missing or ambiguous")
        nsjail = pathlib.Path("/tmp/arc2-fn-nsjail")
        shutil.copy2(binaries[0], nsjail)
        nsjail.chmod(0o755)
        runtime = pathlib.Path("/tmp/arc2-fn-jail/root")
        jail_runtime.build_runtime(runtime)
        with jail.NsJailEnvironment(
            nsjail, runtime, deadline=time.monotonic() + 60,
            journal=root / "sandbox-preflight.jsonl",
        ) as workspace:
            probe = (
                "import pathlib, numpy, scipy, socket; "
                'assert not pathlib.Path("/kaggle").exists(); '
                "\ntry: socket.socket()"
                '\nexcept PermissionError: print("NETWORK_BLOCKED")'
                '\nelse: raise RuntimeError("socket permitted")'
            )
            result = workspace.execute(
                {"command": "python3 -I -c " + shlex.quote(probe)})
            if result["returncode"] != 0 or "NETWORK_BLOCKED" not in \
                    result["output"]:
                raise RuntimeError("sandbox preflight failed: "
                                   + result["output"])
        say("sandbox_ready")
        resolved = settings()
        files.atomic_json(root / "solver-config.json", resolved.to_dict())
        if dry:  # CPU check of packaging, engine patches, sandbox and log.
            say("dry_engine_command", command=engine_command(
                model, ladder[0] if ladder else 0.96))
            status.phase = "dry"
            time.sleep(70)
            say("dry_run_passed")
            return
        status.phase = "server"
        server = start_server(model, root, ladder, status,
                              stop_at - 600)
        status.guard = True
        if resolved.memory_guard:
            # The guard budgets live contexts against the measured KV pool.
            ready = json.loads((root / "server-ready.json").read_text())
            pool = int(ready["kv_tokens"][-1].replace(",", "")) \
                if ready.get("kv_tokens") else 0
            if pool <= 0:
                raise RuntimeError("memory guard needs the server KV pool size")
            resolved = dataclasses.replace(resolved, memory_pool_tokens=pool)
            files.atomic_json(root / "solver-config.json", resolved.to_dict())
            say("memory_guard", pool_tokens=pool,
                start_tokens=round(resolved.memory_start_frac * pool),
                pause_tokens=round(resolved.memory_pause_frac * pool))
        args = SimpleNamespace(
            config=root / "solver-config.json", workers=None,
            attempts_per_task=None, endpoint=None, model_name=None,
            api_key_env=None, started=time.monotonic(), seconds=3600,
            cleanup_seconds=0, output_dir=root / "results", submission=output,
            challenges=challenge, input_root=inputs, runtime=runtime,
            nsjail=nsjail, model_file=None, server_binary=None,
            pace_deadline=None,
        )
        status.phase = "smoke"
        toy = {"00000000": {
            "train": [{"input": [[1, 2]], "output": [[1, 2]]},
                      {"input": [[3], [4]], "output": [[3], [4]]}],
            "test": [{"input": [[5, 6]]}]}}
        files.atomic_json(root / "smoke-challenges.json", toy)
        files.atomic_json(root / "smoke-config.json", dataclasses.replace(
            resolved, attempts_per_task=1, workers=1, pacer_steps=(),
            tail_retries=False, admission_levels=(),
            memory_guard=False).to_dict())
        smoke = SimpleNamespace(**vars(args))
        smoke.config = root / "smoke-config.json"
        smoke.challenges = root / "smoke-challenges.json"
        smoke.output_dir = root / "smoke"
        smoke.submission = root / "smoke-submission.json"
        smoke.started = time.monotonic()
        smoke.seconds = 900
        controller.run(smoke)
        origins = json.loads((root / "smoke/solve/provenance.json").read_text())
        if origins["00000000"][0]["attempt_1"]["source"] != \
                "model_candidate_fresh_audited":
            raise RuntimeError(
                "model/tool smoke produced no verified candidate")
        say("smoke_passed")
        status.phase = "solve"
        args.started = time.monotonic()
        args.seconds = stop_at - args.started
        args.pace_deadline = pace_deadline
        if args.seconds < 600:
            raise TimeoutError("less than ten minutes left to solve")
        files.atomic_json(root / "solving-start.json", {
            "unix": time.time(), "seconds": args.seconds,
            "pace_seconds": pace_deadline - args.started,
            "tasks": len(tasks), "workers": resolved.workers})
        status.solve_root = root / "results/solve"
        status.output = output
        status.solve_started = args.started
        try:
            status.solve_tokens = metrics_snapshot().get("gen")
        except (httpx.HTTPError, ValueError):
            pass
        say("solve_started", minutes=round(args.seconds / 60),
            pace_minutes=round((pace_deadline - args.started) / 60))
        result = controller.run(args)
        status.phase = "finished"
        files.atomic_json(root / "COVERAGE.json", result)
        submission.validate_submission(tasks, json.loads(output.read_text()))
        summary = {"result": result, "tasks_finished": status.done,
                   "mean_output_per_task": (sum(status.outputs) /
                                            len(status.outputs)
                                            if status.outputs else None)}
        if solutions is not None:
            summary["public_score"] = {"points": status.correct,
                                       "tasks_scored": status.scored}
        files.atomic_json(root / "FINAL.json", summary)
        say("run_finished", **{k: v for k, v in summary.items()
                               if k != "result"},
            status=result.get("status"))
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        say("run_failed", error=failure[:800])
        raise
    finally:
        status.guard = False
        try:
            status._events()
        except (OSError, ValueError):
            pass
        status.close()
        # A server that failed its readiness checks is still ours to stop.
        server = server or status.server
        if server is not None:
            jail._stop_group(server)
        files.atomic_json(root / "terminal.json", {
            "error": failure,
            "server_exit_code": server.returncode if server else None,
            "unix": time.time()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--inputs", type=pathlib.Path,
                        default=pathlib.Path("/kaggle/input"))
    args = parser.parse_args()
    run(args.root, args.inputs)


if __name__ == "__main__":
    main()
