# torch-tour

> **Personal self-study project.** I made this to learn PyTorch and its ecosystem for myself. It is not a maintained library or product: it is not actively developed for others, issues and pull requests may go unanswered, and it may fall behind new PyTorch releases. Use it as reference material at your own discretion.

A study app for PyTorch 2.15 and its official libraries. Each topic shows working code next to what it produces, in a [marimo](https://marimo.io) notebook with sliders, dropdowns and run buttons.

- **Part 1, Core**: the `torch` package.
- **Part 2, Ecosystem**: torchvision, torchaudio, torchcodec, torchdata, torchao, tensordict, TorchRL, torchrec, ExecuTorch, Captum, Opacus.

**Status:** all 117 topics are built: 50 for the `torch` package (Part 1) and 67 for the ecosystem libraries (Part 2). Each was tested on its own; see [docs/coverage.md](docs/coverage.md) for what each covers and what it skips.

## Setup

You need [uv](https://docs.astral.sh/uv/) and nothing else; uv installs Python 3.13 itself.

Pick **one** torch build, `cpu` or `cuda`, and add the libraries you want. The two builds cannot be installed together.

### Linux

```bash
uv sync --extra cpu --extra all
```

```bash
uv sync --extra cuda --extra all
```

### Windows (PowerShell, no WSL)

```powershell
uv sync --extra cpu --extra all
```

```powershell
uv sync --extra cuda --extra all
```

On Windows, `all` leaves out torchrec: its backend, fbgemm-gpu, only ships Linux wheels. The torchrec topics say so and skip.

### Choosing what to install

Every library has its own extra, so any one can be installed alone:

```bash
uv sync --extra cpu --extra vision --extra captum
```

| Extra | Installs |
|---|---|
| `cpu` | CPU build of torch from `download.pytorch.org/whl/cpu` |
| `cuda` | CUDA 13.2 build of torch from `download.pytorch.org/whl/cu132` (Linux and Windows) |
| `vision`, `audio`, `codec`, `data`, `ao`, `tensordict`, `rl`, `rec`, `executorch`, `captum`, `opacus` | one ecosystem library each |
| `onnx` | onnx, onnxscript and onnxruntime for the ONNX export topic |
| `cpp` | the ninja build tool for the C++ extension topic (a compiler is still needed) |
| `all` | every extra above except `cpu` and `cuda` |

With neither `cpu` nor `cuda`, torch comes from PyPI: a CUDA build on Linux, a CPU build on Windows and macOS.

The `gui` (marimo) and `dev` (pytest, ruff) dependency groups are installed by default. To leave them out: `uv sync --extra cpu --no-default-groups`.

Exact versions are pinned in `pyproject.toml` and `uv.lock`: torch 2.15.0, torchvision 0.29.2, torchaudio 2.11.1, torchcodec 1.0.0, torchao 0.18.0, torchdata 0.11.0, tensordict 0.15.7, torchrl 0.15.0, torchrec 1.10.0, executorch 1.6.0, captum 0.9.0, opacus 1.6.0.

### Optional tools

Nothing below is required. A demo that needs a missing tool shows the reason and skips.

| Tool | Needed for | Linux | Windows |
|---|---|---|---|
| C++ compiler | the inductor backend of `torch.compile`, AOTInductor, `torch.utils.cpp_extension` (which also needs the `cpp` extra for ninja) | `sudo apt install g++` | Visual Studio Build Tools with the C++ workload and the English language pack; start from a "Developer PowerShell" so `cl.exe` is on PATH |
| FFmpeg (shared libraries, version 4 to 9) | torchcodec video and audio, `torchaudio.load` | `sudo apt install ffmpeg` | `winget install Gyan.FFmpeg.Shared` |
| NVIDIA GPU and driver | everything marked "CUDA only" | | |

Triton has no Windows wheels, so compiled GPU kernels (`torch.compile` on CUDA) are not officially supported on native Windows.

### Changing dependencies

After editing `pyproject.toml`, regenerate the lockfile from scratch rather than with a plain `uv lock`:

```bash
rm uv.lock && uv lock
```

With uv 0.11.32, re-locking on top of the existing lockfile silently drops the `+cpu` and `+cu132` builds that the `cpu` and `cuda` extras select. Check afterwards that `uv export --extra cpu --extra vision` lists `torchvision==...+cpu`.

## Launch the GUI

Serve the whole folder and start from the home page, which links to every topic and shows the coverage table:

```bash
uv run marimo run notebooks
```

To study with the notebook cells visible and editable:

```bash
uv run marimo edit notebooks
```

To open a single topic:

```bash
uv run marimo edit notebooks/core/01_tensor_creation.py
```

Training topics log to TensorBoard under `runs/`:

```bash
uv run tensorboard --logdir runs
```

## How it is organised

```
docs/coverage.md             what is covered, skipped and excluded, and why
src/torch_tour/core/         one module per core topic: plain functions that return data
src/torch_tour/ecosystem/    the same, one subpackage per library
src/torch_tour/gui/          the only code that imports marimo
notebooks/                   one thin notebook per topic, plus home.py
tests/                       smoke tests for every demo and every notebook
tools/audit_api.py           compares the topics with the official API inventories
```

A topic module holds a `TOPIC` (title, the APIs it demonstrates with links to their docs, stability labels) and several `@demo` functions. A demo takes plain arguments and returns tensors, numbers or strings. The notebook calls it and renders the result beside the function's source. You can use the demos without the GUI:

```python
from torch_tour.core import t01_tensor_creation as topic

topic.promotion_matrix()["scalars"]
```

## Reading docs/coverage.md

The file maps every section of each official API reference to a topic.

1. **Versions and sources**: the pinned version of each library, its maintenance status and the docs it was checked against.
2. **Topic index**: every topic ID (`core/01`, `torchvision/03`, ...), its module, what it needs, and whether it is `planned` or `done`.
3. **Part 1 and Part 2**: one table per area or library. Each row is a docs section with:
   - **Stability**: `stable`, `beta`, `prototype`, `alpha`/`experimental` (the docs' own labels) or `maintenance`.
   - **Covered by**: the topic IDs that demonstrate it, or `skipped`, or `excluded`.
   - **Note**: for `skipped`, the reason (needs several GPUs, a vendor SDK, a paid service); for covered rows, limits such as "CUDA only".
4. **Excluded**: deprecated and legacy APIs with what replaces them and the topic that shows the replacement (TorchScript → `torch.export`, `torch.cuda.amp` → `torch.amp`, and so on).
5. **Libraries not covered**: archived, deprecated or untestable libraries, with the reason.

The same table is searchable on the home page of the GUI. The tests keep the file honest: every topic it marks `done` must exist, and every row must point to a known topic or give a reason.

## Tests and tooling

```bash
uv run pytest -ra
```

```bash
uv run ruff check
```

```bash
uv run ruff format
```

```bash
uv run python tools/audit_api.py --gaps torch
```

`pytest -ra` lists each skipped demo with the reason it cannot run on your machine.

## Tested on

Developed and tested on Linux x86_64, CPU only, Python 3.13, with gcc and ninja available (so the compiler topics ran here, not only their skip paths). The lockfile resolves for Windows and the code is written for it, but it has not been run on Windows, on a GPU, or on macOS yet. `.github/workflows/ci.yml` runs the tests on Ubuntu and Windows once the project is pushed to GitHub.
