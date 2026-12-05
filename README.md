# ARC-AGI-2

My [ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2) solver runs Qwen3.8-Flash-Next on four NVIDIA L4s. A coding agent writes a Python program for each puzzle, tests it against the examples and revises it using the feedback.

**[Read the full competition write-up](WRITEUP.md)** for the results, harness experiments and GPU benchmarks.

## How the solver works

- The [coding loop](arcagi2/coding.py) saves each revision. The [verifier](arcagi2/verification.py) runs it in a fresh sandbox and reports mistakes.
- The [scheduler](arcagi2/scheduler.py) decides which puzzles get another try. The [selector](arcagi2/selection.py) picks up to two distinct answers per test input.
- The [launcher](deployment/fn_notebook.py) applies the [vLLM patches](deployment/fn_patches/) and starts the solver with the [final settings](arcagi2/flashnext.json).

## Build the Kaggle notebook

Use Python 3.12 or newer from the repository root. Pick one command below. The [builder](deployment/build_fn_notebook.py) writes a notebook, Kaggle metadata and a build receipt to a new directory. It doesn't run or submit the notebook.

```sh
python3 -m deployment.build_fn_notebook --mode DRY --output build/dry
python3 -m deployment.build_fn_notebook --mode TEST --test-minutes 360 --output build/test
python3 -m deployment.build_fn_notebook --mode SAVE --output build/save
```

| Mode | What happens on Kaggle |
|---|---|
| `DRY` | Checks the installation and sandbox without GPU inference. |
| `TEST` | Runs the public evaluation for up to six hours with the setting above. |
| `SAVE` | Writes a fallback submission on save. A competition rerun starts the full solver with a 42,600-second limit. |

## Kaggle setup

I used four 24 GB L4s, [dfranzen's W4A16 checkpoint](https://www.kaggle.com/models/dfranzen/albucino-qwen3.8-flash-next-w4a16-fp8ple/transformers/default/1), the competition data, vLLM 0.32.0, PyTorch with CUDA 13, NsJail and offline Python 3.13 wheels. The [notebook setup](deployment/fn_source.py) pins the Python dependencies.

Some Kaggle inputs may require access. To supply your own, pass `--owner your-account --assets inputs.json` to the builder. Use the four fields in `DEFAULT_ASSETS` and keep `albucino` in the checkpoint path.

This repo packages the solver and settings from submission `57918426` with a notebook-only controller. I haven't rerun this packaged version on four L4s.
