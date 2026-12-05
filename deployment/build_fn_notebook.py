"""Build the Flash-Next V6 W4 notebook locally.

  python -m deployment.build_fn_notebook --output DIR --mode TEST
  python -m deployment.build_fn_notebook --output DIR --mode SAVE

TEST runs the public evaluation for --test-minutes including setup.
DRY checks the offline installation and sandbox without GPU inference.
SAVE writes a fallback on save. Kaggle's scoring rerun starts the full
solver. This builder only writes files locally.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import pathlib
import re
import zipfile

from deployment import fn_source

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Public K4 checkpoint (512 experts, W4A16). fn_notebook prunes it to the 384
# ARC experts while loading (patch 0017), so no private model upload is needed.
MODEL = (
    "dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/transformers/default/1"
)
KERNELS = [
    "ivanj0/flashnext-vllm032-wheels",
    "ivanj0/arc2-nsjail-cpu-probe-20261017",
    "ivanj0/arc2-mini-agent-cpu-dependencies-20261017",
]
DATASETS = ["ivanj0/arc2-scipy-cpu-wheels-20261021/2"]
# Same image as the Q27 submission notebooks (Python 3.13, cp313 wheels).
DOCKER = (
    "gcr.io/kaggle-private-byod/python@sha256:"
    "2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
)
DEFAULT_ASSETS = {
    "model_sources": [MODEL],
    "kernel_sources": KERNELS,
    "dataset_sources": DATASETS,
    "docker_image": DOCKER,
}


# Pin notebook inputs so scratch files never end up in the uploaded cell.
SOLVER_FILES = (
    "__init__.py",
    "attempt.py",
    "backend.py",
    "budget.py",
    "coding.py",
    "config.py",
    "context_trim.py",
    "credentials.py",
    "files.py",
    "flashnext.json",
    "jail.py",
    "jail_runtime.py",
    "k5_task_client.py",
    "lifecycle.py",
    "main.py",
    "memory_guard.py",
    "puzzle.py",
    "resources.py",
    "scheduler.py",
    "selection.py",
    "submission.py",
    "task_cache.py",
    "telemetry.py",
    "transport.py",
    "verification.py",
)
PATCH_FILES = (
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
    "0017-fn-keep-map-load.patch",
    "0021-k5v4-output-end.patch",
    "0022-k5v41-stop-fence.patch",
    "0033-fn-offload-v4.patch",
    "arc_keep384_combined.json",
    "fn-kv-geometry-v032.diff",
)


def payload() -> bytes:
    """Package only the W4 runtime and the engine inputs it expects."""
    paths = [ROOT / "arcagi2" / name for name in SOLVER_FILES]
    paths.append(ROOT / "deployment/fn_notebook.py")
    paths.extend(ROOT / "deployment/fn_patches" / name for name in PATCH_FILES)
    entries = {"deployment/__init__.py": b""}
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"expected a file inside the checkout: {path}")
        entries[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        for name, content in sorted(entries.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            bundle.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


def validate_assets(assets: dict) -> None:
    if not isinstance(assets, dict) or set(assets) != set(DEFAULT_ASSETS):
        raise ValueError("asset manifest must match the Kaggle input fields")
    for key in ("model_sources", "kernel_sources", "dataset_sources"):
        refs = assets[key]
        if not isinstance(refs, list) or not all(
            isinstance(ref, str) and ref.strip() for ref in refs
        ):
            raise ValueError(f"{key} must be a list of nonempty strings")
    if not assets["model_sources"]:
        raise ValueError("at least one model source is required")
    image = assets["docker_image"]
    if not isinstance(image, str) or not image.strip():
        raise ValueError("docker_image must be a nonempty string")


def build(output: pathlib.Path, mode: str, test_minutes: float = 100,
          test_ladder: str = "0.96",
          competition_ladder: str = "0.96",
          slug: str | None = None, kv_offload_gb: int = 48, *,
          owner: str = "ivanj0", assets: dict | None = None) -> dict:
    if mode not in {"TEST", "SAVE", "DRY"}:
        raise ValueError("mode must be TEST, SAVE or DRY")
    if not math.isfinite(test_minutes) or test_minutes <= 0:
        raise ValueError("test_minutes must be positive and finite")
    if type(kv_offload_gb) is not int or not 0 <= kv_offload_gb <= 160:
        raise ValueError("kv_offload_gb must be 0..160")
    slug = slug or {"TEST": "arc2-flashnext-v6w4-test-20261102",
                    "DRY": "arc2-flashnext-v6w4-dry-20261102",
                    "SAVE": "arc2-flashnext-v6w4-submit-20261102"}[mode]
    for name, value in (("owner", owner), ("slug", slug)):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
            raise ValueError(f"{name} must be a Kaggle slug")
    assets = DEFAULT_ASSETS if assets is None else assets
    validate_assets(assets)

    code = payload()
    source = (
        fn_source.SOURCE.replace("@MODE@", mode)
        .replace("@TEST_SECONDS@", str(int(test_minutes * 60)))
        .replace("'@TEST_LADDER@'", repr(test_ladder))
        .replace("'@COMPETITION_LADDER@'", repr(competition_ladder))
        .replace("@PAYLOAD@", base64.b64encode(code).decode())
    )
    # Host-RAM KV offload size, read by fn_notebook at engine start (0 = off).
    source = ("import os\nos.environ[\"K5_KV_OFFLOAD_GB\"] = "
              + repr(str(kv_offload_gb)) + "\n" + source)
    compile(source, "<fn-notebook>", "exec")
    if len(source.encode()) >= 1_000_000:
        raise ValueError("Kaggle notebook source must be below 1 MB")
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python3",
                                    "language": "python", "name": "python3"}},
        "cells": [{"cell_type": "code", "id": "arc2-flashnext",
                   "metadata": {}, "execution_count": None, "outputs": [],
                   "source": source.splitlines(True)}],
    }
    metadata = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": f"{slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": mode != "DRY",
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": [],
        **{key: assets[key] for key in DEFAULT_ASSETS},
        "competition_sources": ["arc-prize-2026-arc-agi-2"],
        "machine_shape": "NvidiaL4",
    }
    if mode == "DRY":
        del metadata["machine_shape"]
    notebook_bytes = json.dumps(notebook, indent=1).encode("utf-8")
    metadata_bytes = json.dumps(metadata, indent=2).encode("utf-8")
    receipt = {
        "kernel": metadata["id"],
        "mode": mode,
        "status": "built, not pushed",
        "source_base_commit": "e6b718061c326f25d67644cfc8f48188c421f0f3",
        "payload_sha256": hashlib.sha256(code).hexdigest(),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "notebook_sha256": hashlib.sha256(notebook_bytes).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
        "code_bytes": len(code),
        "source_bytes": len(source.encode()),
        "test_minutes": test_minutes if mode == "TEST" else None,
        "test_ladder": test_ladder,
        "competition_ladder": competition_ladder,
        "kv_offload_gb": kv_offload_gb,
        "profile": "arcagi2/flashnext.json",
        "patches": {
            name: (ROOT / "deployment/fn_patches" / name).stat().st_size
            for name in PATCH_FILES
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / f"{slug}.ipynb").write_bytes(notebook_bytes)
    (output / "kernel-metadata.json").write_bytes(metadata_bytes)
    (output / "build.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--mode", required=True,
                        choices=["TEST", "SAVE", "DRY"])
    parser.add_argument("--test-minutes", type=float, default=100)
    parser.add_argument("--test-ladder", default="0.96")
    parser.add_argument("--competition-ladder",
                        default="0.96")
    parser.add_argument("--slug")
    parser.add_argument("--owner", default="ivanj0")
    parser.add_argument("--assets", type=pathlib.Path,
                        help="JSON manifest for the notebook's Kaggle inputs")
    parser.add_argument("--kv-offload-gb", type=int, default=48,
                        help="requested host KV GiB, or 0 to disable offload")
    args = parser.parse_args()
    assets = json.loads(args.assets.read_text()) if args.assets else None
    print(json.dumps(build(args.output, args.mode, args.test_minutes,
                           args.test_ladder, args.competition_ladder,
                           args.slug, args.kv_offload_gb, owner=args.owner,
                           assets=assets), indent=2))


if __name__ == "__main__":
    main()
