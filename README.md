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

Pick one torch build, `cpu` or `cuda`, then add the extras you want:

```bash
uv sync --extra cpu --extra captum --extra opacus
```

The build extras also install the six libraries that ship separate CPU and CUDA builds: torchvision, torchaudio, torchcodec, ExecuTorch, and on Linux torchrec with fbgemm-gpu. Bundling them is how uv can pick the matching build of each. The other libraries (torchao, torchdata, tensordict, TorchRL, Captum, Opacus) are separate extras.

| Extra | Installs |
|---|---|
| `cpu` | CPU builds of torch and of the six libraries above, from `download.pytorch.org/whl/cpu` |
| `cuda` | CUDA 13.2 builds of the same, from `download.pytorch.org/whl/cu132` (Linux and Windows) |
| `vision`, `audio`, `codec`, `data`, `ao`, `tensordict`, `rl`, `rec`, `executorch`, `captum`, `opacus` | one ecosystem library each |
| `onnx` | onnx, onnxscript and onnxruntime for the ONNX export topic |
| `cpp` | the ninja build tool for the C++ extension topic (a compiler is still needed) |
| `all` | every extra above except `cpu` and `cuda` |

With neither `cpu` nor `cuda`, everything comes from PyPI (a CUDA build of torch on Linux, a CPU build on Windows and macOS), and then every library is its own extra, e.g. `uv sync --extra vision`.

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

## Launch the GUI

Every command in this README uses `uv run --no-sync`. A plain `uv run` first syncs the environment as if no extras were chosen, so it undoes what `uv sync --extra cpu` set up: for example, it replaces the CPU build of torch with the default one from PyPI.

Serve the whole folder and start from the home page, which links to every topic and shows the coverage table:

```bash
uv run --no-sync marimo run notebooks
```

To study with the notebook cells visible and editable:

```bash
uv run --no-sync marimo edit notebooks
```

To open a single topic:

```bash
uv run --no-sync marimo edit notebooks/core/01_tensor_creation.py
```

Training topics log to TensorBoard under `runs/`:

```bash
uv run --no-sync tensorboard --logdir runs
```

## Use it from VS Code or Jupyter

The notebooks are marimo notebooks: plain `.py` files, not Jupyter `.ipynb` files. Their controls (sliders, dropdowns, run buttons) only work in marimo, because marimo re-runs the cells that depend on a control when it changes. Every topic, though, is a module of plain functions that return data, so any Python tool can call them.

### VS Code

Open the project folder and choose the project's interpreter: **Python: Select Interpreter** → `.venv`. Then use any of these:

- **The full GUI inside VS Code.** Run `uv run --no-sync marimo edit notebooks` in VS Code's terminal. VS Code forwards the port and offers to open it; everything works as in a browser.
- **The marimo extension.** marimo publishes a VS Code extension that opens marimo notebooks in the editor. It has not been tested with this project.
- **Your own code.** Call a topic from a script, the debugger, or a `# %%` cell in the Python Interactive window:
  ```python
  from torch_tour.core import t01_tensor_creation as topic

  topic.dtype_table()
  ```
  The helpers in `torch_tour.viz` return matplotlib figures you can show or save.

To use VS Code's Jupyter extension with `.venv`, it asks to install `ipykernel` there. A later `uv sync` removes it again, because uv keeps the environment exactly as the lock file says; VS Code then asks again.

### Jupyter Notebook or JupyterLab

Start JupyterLab with the project's packages available (uv adds JupyterLab for this command only and leaves `.venv` unchanged):

```bash
uv run --no-sync --with jupyterlab jupyter lab
```

Then either:

- **Call the topics directly**, as in the VS Code example above. This is the most flexible way to experiment: you get the same data the GUI shows.
- **Convert a topic notebook** to `.ipynb`. The converter needs `nbformat`, which uv adds for this command:
  ```bash
  uv run --no-sync --with nbformat marimo export ipynb notebooks/core/01_tensor_creation.py -o 01_tensor_creation.ipynb
  ```
  The converted notebook runs in Jupyter and shows the code next to its tables and figures. Two things differ:
  - **Static controls.** Controls are drawn but changing them does nothing. To try other values, edit the call (for example `n=7` instead of `n=n.value`).
  - **Run buttons.** Demos slower than about a second stay behind their run buttons; call those functions directly.

## Run it in Google Colab

You can run the project in the Colab web app at <https://colab.research.google.com> without installing anything locally. These steps have not been tested on Colab yet; please treat them as a starting point.

### 1. Create a notebook and pick a runtime

1. Open <https://colab.research.google.com> and choose **File → New notebook in Drive**.
2. Choose **Runtime → Change runtime type**.
   - **CPU** is enough for almost every topic.
   - **T4 GPU** (or any GPU) lets the CUDA-only demos run. Those were never run during development, which had no GPU.

### 2. Install the project (first code cell)

Paste this into the first cell and run it with **Shift+Enter**:

```python
!pip install -q uv
!git clone https://github.com/Sulfuric-Cat/pytorch-demo
%cd pytorch-demo
!uv sync --extra cpu --extra all
```

- On a GPU runtime, use `--extra cuda` instead of `--extra cpu`.
- This builds the project's own environment in `pytorch-demo/.venv`, with the pinned versions. It leaves Colab's preinstalled PyTorch alone.
- uv downloads Python 3.13 itself if the runtime has a different version.
- Expect a few GB of downloads with `--extra all`. To install less, name only the extras you want, for example `--extra cpu --extra captum` (the build extra already brings torchvision, torchaudio, torchcodec, ExecuTorch and torchrec).

### 3. Start the GUI (second code cell)

The notebooks run in marimo, which is its own web server. Colab can open a port of the runtime in a new browser tab:

```python
import subprocess
from google.colab import output

PASSWORD = "choose-a-password"
server = subprocess.Popen(
    [
        "uv",
        "run",
        "--no-sync",
        "marimo",
        "run",
        "notebooks",
        "--headless",
        "--port",
        "2718",
        "--token-password",
        PASSWORD,
    ],
)
output.serve_kernel_port_as_window(2718, path=f"/?access_token={PASSWORD}")
```

- Click the link the cell prints. The home page opens in a new tab and links to every topic.
- Without the password in the link, marimo shows a login page; type the password there.
- To study with the code cells editable, replace `"run"` with `"edit"`. Edit mode needs websockets through Colab's proxy and may not work there. If it does not, use `run`.
- To stop the server, run `server.terminate()` in a new cell.

### 4. Or call the topics directly, without the GUI

Every topic is a module of plain functions, so a Colab cell can call them and show the results.

1. Install into Colab's own Python instead of a separate environment:
   ```python
   !git clone https://github.com/Sulfuric-Cat/pytorch-demo
   %cd pytorch-demo
   !pip install -e ".[vision]"
   ```
   This replaces Colab's PyTorch with 2.15.0 from PyPI (the CUDA 13.2 build).
2. Choose **Runtime → Restart session**, so the new PyTorch is the one that loads.
3. In a new cell:
   ```python
   from torch_tour.core import t01_tensor_creation as topic

   topic.promotion_matrix()["scalars"]
   ```
   The helpers in `torch_tour.viz` return matplotlib figures; put one on the last line of a cell to display it.

### Things to know on Colab

- **Sessions are temporary.** When the runtime disconnects or resets, the install, downloaded datasets and weights, and TensorBoard logs under `runs/` are gone. Run the cells again.
- **GPU drivers.** The CUDA builds need a recent NVIDIA driver. If Colab's driver is older, PyTorch reports no CUDA and every demo falls back to CPU, showing why instead of crashing.
- **Python version.** The project needs Python 3.12 or 3.13. The uv route in steps 2–3 takes care of this. The pip route in step 4 only works if Colab's own Python is one of those versions.
- **Optional tools are present.** Colab images usually include FFmpeg and a C++ compiler, so the torchcodec, `torch.compile` and C++ extension demos can run.

## How it is organised

```
docs/coverage.md             what is covered, skipped and excluded, and why
src/torch_tour/core/         one module per core topic: plain functions that return data
src/torch_tour/ecosystem/    the same, one subpackage per library
src/torch_tour/gui/          the only code that imports marimo
notebooks/                   one thin notebook per topic, plus home.py
snippets/                    every demo as a standalone script (generated; see below)
tests/                       smoke tests for every demo, notebook and snippet
tools/audit_api.py           compares the topics with the official API inventories
tools/snippets.py            writes snippets/ from the topic modules
```

A topic module holds a `TOPIC` (title, the APIs it demonstrates with links to their docs, stability labels) and several `@demo` functions. A demo takes plain arguments and returns tensors, numbers or strings. The notebook calls it and renders the result beside the function's source. You can use the demos without the GUI:

```python
from torch_tour.core import t01_tensor_creation as topic

topic.promotion_matrix()["scalars"]
```

## Copy-paste snippets

A demo in `src/torch_tour` is written to be read beside its output: it calls helpers defined elsewhere in the project, so copying the function alone does not give you working code. For copying, every demo also exists as a standalone script under `snippets/`, in the same layout as `notebooks/`:

```
snippets/core/01_tensor_creation/dtype_table.py
snippets/ecosystem/torchvision/01_transforms/color_gallery.py
```

Each file:

- starts with its imports and contains the demo function plus every helper, class and constant it uses, with the original comments;
- never imports `torch_tour`. It needs only torch and the libraries named in its docstring;
- ends with `if __name__ == "__main__":`, which calls the demo with its default arguments and prints the result.

Run one as a script, or copy the parts you need into your own code:

```bash
uv run --no-sync python snippets/core/01_tensor_creation/dtype_table.py
```

In the GUI, each demo has a **Standalone version** block under its output. It holds the same file and has a copy button.

Things to know:

- **Generated, not hand-written.** Edit the topic module, then run `uv run --no-sync python tools/snippets.py` to rewrite `snippets/`. The tests fail when `snippets/` is out of date, and they run every snippet in a process where `torch_tour` cannot be imported.
- **Worker processes need a file.** Snippets that start processes (distributed training, `torch.multiprocessing`, RPC) must run as a script. Pasted into a notebook cell or a REPL, the workers cannot import the functions they are meant to run.
- **Requirements are not always checked.** The GUI checks what a demo needs (a GPU, a C++ compiler, FFmpeg) before running it. A snippet may skip that check and fail with the library's own error instead.
- **Defaults are GUI-sized.** The `__main__` block uses the demo's default arguments. Some of them train for a while; pass smaller values to try it quickly.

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
uv run --no-sync pytest -ra
```

```bash
uv run --no-sync ruff check
```

```bash
uv run --no-sync ruff format
```

```bash
uv run --no-sync python tools/audit_api.py --gaps torch
```

```bash
uv run --no-sync python tools/snippets.py
```

`pytest -ra` lists each skipped demo with the reason it cannot run on your machine.

## Tested on

Developed and tested on Linux x86_64, CPU only, Python 3.13, with gcc and ninja available (so the compiler topics ran here, not only their skip paths). The lockfile resolves for Windows and the code is written for it, but it has not been run on Windows, on a GPU, or on macOS yet. `.github/workflows/ci.yml` runs the tests on Ubuntu and Windows once the project is pushed to GitHub.
