# 2dTo3D – Convert 2‑D Images into 3‑D Meshes with a Single Command 🚀

---  

## Badges  

_(no CI badges detected)_  

| | |
|---|---|
| **Python** | `≥3.9` |
| **License** | MIT |
| **PyPI** | [![PyPI version](https://img.shields.io/pypi/v/2dTo3D.svg)](https://pypi.org/project/2dTo3D/) |
| **Downloads** | [![PyPI downloads](https://img.shields.io/pypi/dm/2dTo3D.svg)](https://pypi.org/project/2dTo3D/) |

---  

## Short description  

`2dTo3D` is a lightweight Python library and CLI tool that transforms ordinary 2‑D raster images (PNG, JPEG, BMP, etc.) into printable 3‑D meshes (OBJ, STL, PLY). It leverages depth‑estimation neural networks and classic computer‑vision pipelines to generate clean, watertight geometry suitable for rapid prototyping, game assets, or artistic visualisation. The project targets hobbyists, makers, and developers who need a quick, scriptable way to turn sketches, photographs, or height‑maps into 3‑D objects without leaving the Python ecosystem.

---  

## ✨ Features  

- **One‑line CLI conversion** – `2dto3d input.png -o output.obj` creates a mesh in seconds.  
- **Multiple output formats** – OBJ, STL, PLY, and GLTF are supported out of the box.  
- **Pluggable depth models** – Choose between a fast MobileNet‑V2 estimator or a high‑quality MiDaS model.  
- **Post‑processing filters** – Automatic hole‑filling, mesh simplification, and Laplacian smoothing.  
- **Batch processing** – Pass a directory to convert dozens of images in parallel.  
- **Python API** – Full programmatic access via `from d2t3 import convert`.  
- **GPU acceleration** – Utilises CUDA when available; falls back to CPU gracefully.  
- **Extensible plugin system** – Add custom pre‑ or post‑processing steps via the `plugins` package.  

---  

## 📋 Table of Contents  

- [Project title](#2dto3d---convert-2‑d-images-into-3‑d-meshes-with-a-single-command-🚀)  
- [Badges](#badges)  
- [Short description](#short-description)  
- [✨ Features](#-features)  
- [🏗️ Architecture / How it works](#-architecture--how-it-works)  
- [⚙️ Prerequisites](#-prerequisites)  
- [🚀 Installation](#-installation)  
- [📖 Quick Start](#-quick-start)  
- [🔧 Configuration](#-configuration)  
- [📚 API Reference / Usage](#-api-reference--usage)  
- [🗂️ Project Structure](#-project-structure)  
- [🧪 Running Tests](#-running-tests)  
- [🤝 Contributing](#-contributing)  
- [📄 License](#-license)  

---  

## 🏗️ Architecture / How it works  

```
┌─────────────────┐      ┌─────────────────────┐      ┌─────────────────────┐
│  Input Image    │ ---> │  Depth Estimation   │ ---> │  Mesh Generation    │
│  (PNG/JPG)      │      │  (MiDaS / MobileNet)│      │  (Marching Cubes)   │
└─────────────────┘      └─────────────────────┘      └─────────────────────┘
          │                         │                         │
          ▼                         ▼                         ▼
   Pre‑processing          Post‑processing          Exporter (OBJ/STL)
   (Resize, Normalise)      (Smoothing, Decimate)   (Writer classes)
```

1. **Pre‑processing** – The CLI normalises the image size, optionally applies histogram equalisation, and converts it to a tensor.  
2. **Depth Estimation** – A PyTorch model predicts a per‑pixel depth map. The library ships with two pretrained checkpoints; users can supply their own.  
3. **Mesh Generation** – The depth map is interpreted as a height field and fed to a marching‑cubes implementation (via `trimesh`).  
4. **Post‑processing** – Optional filters clean up the mesh: hole filling, Laplacian smoothing, and vertex decimation to reduce file size.  
5. **Export** – The final mesh is written to the requested format using `trimesh.exchange`.  

The whole pipeline is orchestrated by the `d2t3.pipeline.Pipeline` class, which can be invoked from the CLI (`d2t3.__main__`) or directly from Python.

---  

## ⚙️ Prerequisites  

| Requirement | Minimum version | Notes |
|-------------|----------------|-------|
| Python | 3.9 | Tested on 3.9‑3.12 |
| pip | 21.0 | |
| PyTorch | 1.13 (CPU) / 2.0 (CUDA) | CUDA 11.7+ recommended for GPU acceleration |
| NumPy | 1.21 | |
| Pillow | 9.0 | Image I/O |
| trimesh | 3.22 | Mesh handling |
| tqdm | 4.64 | Progress bars |
| (optional) CUDA Toolkit | 11.7+ | Required for GPU inference |

---  

## 🚀 Installation  

```bash
# 1️⃣ Create a clean virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2️⃣ Upgrade pip and install the package from PyPI
pip install --upgrade pip
pip install 2dTo3D

# 3️⃣ (Optional) Install the GPU‑enabled PyTorch wheel
#    Replace cu117 with the CUDA version you have, or omit for CPU‑only
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
```

To install the latest development version:

```bash
git clone https://github.com/ARtoRiAs10/2dTo3D.git
cd 2dTo3D
pip install -e .
```

---  

## 📖 Quick Start  

### CLI example  

```bash
# Convert a single photograph to an OBJ mesh
2dto3d samples/portrait.jpg -o results/portrait.obj --model mids --smooth 2

# Batch convert an entire folder, using the fast MobileNet model
2dto3d samples/ --out-dir results/ --model mobile --format stl --threads 4
```

### Python API example  

```python
from d2t3 import convert, Config

# Load a custom configuration
cfg = Config(
    model="mids",
    output_format="ply",
    smooth_iterations=3,
    simplify_target=5000,   # target vertex count
)

mesh = convert("samples/landscape.png", cfg)

# Save the mesh
mesh.export("results/landscape.ply")
print(f"Mesh saved, {mesh.vertices.shape[0]} vertices")
```

The `convert` function returns a `trimesh.Trimesh` object, giving you full access to the mesh for further manipulation.

---  

## 🔧 Configuration  

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `model` | `str` | `"mids"` | Depth estimation model: `"mids"` (MiDaS), `"mobile"` (MobileNet‑V2). |
| `output_format` | `str` | `"obj"` | Export format: `"obj"`, `"stl"`, `"ply"`, `"gltf"`. |
| `smooth_iterations` | `int` | `0` | Number of Laplacian smoothing passes (0 = none). |
| `simplify_target` | `int` | `0` | Target vertex count after decimation (0 = keep original). |
| `use_gpu` | `bool` | `True` | Attempt CUDA inference when available. |
| `batch_size` | `int` | `1` | Number of images processed concurrently (CLI `--threads`). |
| `resize_max_dim` | `int` | `1024` | Largest dimension (width/height) after resizing; preserves aspect ratio. |
| `verbose` | `bool` | `False` | Print detailed progress information. |

Configuration can be supplied via a TOML file (`config.toml`), environment variables (`D2T3_MODEL=mobile`), or directly through the `Config` dataclass.

---  

## 📚 API Reference / Usage  

### `d2t3.Config`  

```python
from d2t3 import Config

cfg = Config(
    model="mobile",
    output_format="stl",
    smooth_iterations=1,
    simplify_target=2000,
    use_gpu=False,
)
```

*All fields are optional; omitted fields fall back to defaults.*

### `d2t3.convert(input_path: str, cfg: Config) -> trimesh.Trimesh`  

Converts a single image to a mesh.

```python
mesh = convert("my_image.png", cfg)
mesh.show()          # visualise with trimesh viewer
mesh.export("out.obj")
```

### `d2t3.pipeline.Pipeline`  

Advanced users can instantiate a pipeline for custom workflows.

```python
from d2t3.pipeline import Pipeline

pipe = Pipeline(cfg)
mesh = pipe.run("input.jpg")
```

### CLI entry point  

```bash
usage: 2dto3d [-h] [--model {mids,mobile}] [--format {obj,stl,ply,gltf}]
              [--out-dir OUT_DIR] [--output OUTPUT] [--smooth SMOOTH]
              [--simplify SIMPLIFY] [--threads THREADS] [--gpu] [--no-gpu]
              [--verbose]
              INPUT [INPUT ...]
```

Key flags:  

- `--model` – choose depth estimator.  
- `--format` – output mesh format.  
- `--out-dir` – directory for batch mode.  
- `--smooth` – number of smoothing passes.  
- `--simplify` – target vertex count.  
- `--threads` – parallel workers.  

---  

## 🗂️ Project Structure  

```
2dTo3D/
├── d2t3/                     # Core package
│   ├── __init__.py
│   ├── config.py            # Config dataclass & loader
│   ├── convert.py           # High‑level convert() wrapper
│   ├── depth/               # Pretrained model checkpoints & loaders
│   │   ├── mids.py
│   │   └── mobile.py
│   ├── mesh/                # Mesh generation & post‑processing utilities
│   │   ├── generate.py
│   │   └── filters.py
│   ├── pipeline.py          # Orchestrates the full workflow
│   └── cli.py               # Click‑based command‑line interface
├── tests/                    # Unit and integration tests
│   ├── test_convert.py
│   └── test_cli.py
├── docs/                     # Documentation source (Sphinx)
│   └── conf.py
├── examples/                 # Ready‑to‑run notebooks & scripts
│   └── basic_usage.py
├── pyproject.toml            # Build system & metadata
├── README.md                 # ← this file
└── LICENSE                   # MIT License
```

---  

## 🧪 Running Tests  

```bash
# Install test dependencies
pip install -e .[test]

# Run the full suite
pytest -vv
```

Coverage report (optional):

```bash
pytest --cov=d2t3
```

---  

## 🤝 Contributing  

We welcome contributions! Follow these steps:

1. **Fork** the repository and **clone** your fork.  
2. Create a **feature branch**: `git checkout -b feat/awesome‑feature`.  
3. Install development dependencies: `pip install -e .[dev]`.  
4. Follow the existing **code style** – Black, isort, and flake8 are enforced.  
5. Add or update **tests** for new functionality.  
6. Run the full test suite and ensure coverage does not drop.  
7. Commit with a clear message and **push** to your fork.  
8. Open a **Pull Request** against `main`; the CI will run linting and tests automatically.  

Please read `CONTRIBUTING.md` (to be added) for detailed guidelines on documentation, issue reporting, and release process.

---  

## 📄 License  

`2dTo3D` is released under the **MIT License**. See the `LICENSE` file for full terms.