# vLLM study notes

Notes for [the study plan](study-plan.md). One file per stage.

| Stage | Notes | Status |
| --- | --- | --- |
| 1. Serving mental model | [01-serving-mental-model.md](01-serving-mental-model.md) | In progress |

## Lab setup (CPU backend)

The labs use a release wheel in `~/.venvs/vllm-study`, separate from the vLLM
repo's `.venv`. The wheel (v0.35.0) is older than the vLLM checkout used for
source reading, so behavior and line numbers can differ slightly.

Code and docs references such as `vllm/v1/engine/core.py` refer to a separate
vLLM source checkout, not this notes repository. Keep that checkout current and
open both repositories side by side while studying.

Arm64 (this WSL laptop):

```bash
uv venv --python 3.14 --managed-python ~/.venvs/vllm-study
env VIRTUAL_ENV=$HOME/.venvs/vllm-study uv pip install --torch-backend cpu \
  "https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-manylinux_2_39_aarch64.whl"
```

On x86 or a GPU machine, use a different wheel: see
`docs/getting_started/installation/`.

Two problems hit on this machine:

| Error | Cause | Fix |
| --- | --- | --- |
| `libnuma.so.1: cannot open shared object file` | System library missing | `sudo apt install libnuma1` |
| `fatal error: Python.h: No such file or directory` | `torch.compile` needs Python headers | `--managed-python` (above) or `sudo apt install python3.14-dev` |

Without `sudo`, `libnuma.so.1` was unpacked into `~/.venvs/vllm-study/syslib`,
so lab commands here set `LD_LIBRARY_PATH`. Drop it if you install the package.
Re-creating the venv deletes `syslib`.
