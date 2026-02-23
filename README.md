# Cellpose Segmentation

Cell segmentation using [Cellpose](https://github.com/MouseLand/cellpose) with GPU acceleration.

## Setup from scratch (GPU)

### Prerequisites

- **NVIDIA GPU** with up-to-date drivers installed ([check here](https://developer.nvidia.com/cuda-downloads))
- **uv** — handles Python installation, virtual environments, and dependencies all in one:
  ```
  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```

That's it. You do **not** need to install Python separately — uv will download and manage it.

### 1. Clone and enter the project

```
git clone <repo-url> cellpose-test
cd cellpose-test
```

### 2. Install Python + dependencies

```
uv sync
```

This automatically:
- Downloads Python 3.10+ if you don't have it
- Creates a `.venv` virtual environment
- Installs all dependencies from `pyproject.toml` (Cellpose, PyTorch with CUDA 12.6, matplotlib, etc.)

### 3. Verify GPU is working

```
uv run python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

You should see `CUDA available: True` and your GPU name. If not, make sure your NVIDIA drivers are up to date.

## Usage

### Single image

```
uv run python main.py <image_path> [options]
```

### Batch mode (input folder)

Drop images into the `input/` folder and run without arguments:

```
uv run python main.py
```

This processes every `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, and `.bmp` in `input/` and writes results to `output/`.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--diameter` | `15` | Expected cell diameter in pixels (0 = auto-detect) |
| `--cellprob` | `-2` | Cell probability threshold (-6 to 6, lower = more sensitive) |
| `--flow` | `0.6` | Flow error threshold (lower = stricter shape matching, 0 = off) |
| `--niter` | `0` | Dynamics iterations (0 = auto, higher e.g. 2000 helps separate clumps) |
| `--min_size` | `7` | Minimum cell size in pixels |
| `--max_size` | `1.0` | Maximum cell size as fraction of image |
| `--all` | off | Save all output types (not just outlines) |

### Examples

```
uv run python main.py                                          # process all images in input/
uv run python main.py cells.png                                # single image
uv run python main.py cells.png --diameter 20 --cellprob -4    # with options
uv run python main.py --all                                    # batch, all output types
```

## Output

Images are saved under `output/` in per-type subfolders:

| Folder | Description | Default |
|--------|-------------|---------|
| `output/outlines/` | Cell outlines overlaid on original image | Yes |
| `output/segmentation/` | Semi-transparent mask overlay on original | `--all` only |
| `output/original/` | Copy of the input image | `--all` only |
| `output/cellprob/` | Cell probability heatmap | `--all` only |
| `output/flows/` | Predicted flow field visualization | `--all` only |
| `output/masks/` | Raw colored segmentation masks | `--all` only |

## Diagnostics

To run a parameter sweep and find the best settings for your image:

```
uv run python diagnose.py
```

Edit the `configs` list in `diagnose.py` to test different parameter combinations.
