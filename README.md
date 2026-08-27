# ORB: Omni-directional Reconstruction Backbone

**ORB (Omni-directional Reconstruction Backbone)** is a depth estimation model that predicts dense, scale-invariant depth & reconstructs from a single input in an end-to-end manner, with remarkable geometric fidelity and strong zero-shot generalization.

## 🛠️ Installation

Clone the repository first:

```bash
git clone https://github.com/speridlabs/orb.git
cd orb
```

Then pick **one** of the install methods below.

### Option B — uv (recommended)

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync                      # cu130 by default
uv sync --no-dev             # without ruff/mypy/pytest
```

To build against a different CUDA, change the URL in the `[[tool.uv.index]]` block of `pyproject.toml` (e.g. `.../cu124`) and re-run `uv sync`.

### Option B — pip

Install with the PyTorch wheel matching your NVIDIA driver:

```bash
# CUDA 13.0  (driver >= 580)
pip install . --extra-index-url https://download.pytorch.org/whl/cu130

# CPU only / macOS
pip install . --extra-index-url https://download.pytorch.org/whl/cpu
```

For editable installs, add `-e`:

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu121
```

> **macOS note**: xFormers does not provide macOS wheels
> ([facebookresearch/xformers#775](https://github.com/facebookresearch/xformers/issues/775#issuecomment-1611284979)).
> Remove the `xformers>=0.0.30` line from `pyproject.toml` before `pip install .` on macOS.
> The DINOv2 code detects its absence at runtime and falls back to the PyTorch SDPA path.


## ▶️ Run the example

```bash
# pip
python example.py <panorama.png> <output_dir> [colmap|normal] [scale]

# uv
uv run python example.py <panorama.png> <output_dir> [colmap|normal] [scale]
```

## 📦 Python API

```python
from orb import Orb

# Context manager (automatic cleanup of GPU memory)
with Orb() as predictor:
    distance = predictor.predict('panorama.png')

# One-liner
from orb import predict_pano_depth
distance = predict_pano_depth('panorama.png')

# Inspect the automatic yaw decision
with Orb() as predictor:
    result = predictor.predict_multiple('panorama.png')
    print(result['yaw_canonicalization'])

# Export to COLMAP reconstruction
from orb import export_to_colmap
export_to_colmap('panorama.png', distance, 'colmap_output/')
```

Yaw canonicalization is enabled by default and adds two lightweight provisional passes. Pass `canonicalize_yaw=False` to preserve the source frame.

See [`orb/api.py`](orb/api.py) for the full API and options.

## 🤝 Acknowledgement

This implementation is impossible without the awesome contributions of [MoGe](https://wangrc.site/MoGePage/), [UniK3D](https://lpiccinelli-eth.github.io/pub/unik3d/), [Lotus](https://lotus3d.github.io/), [Marigold](https://marigoldmonodepth.github.io/), [DINOv2](https://github.com/facebookresearch/dinov2), [Accelerate](https://github.com/huggingface/accelerate), [Gradio](https://github.com/gradio-app/gradio), [HuggingFace Hub](https://github.com/huggingface/huggingface_hub), and [PyTorch](https://pytorch.org/) to the open-source community.
Built upon the foundational work of the [DA-2](https://arxiv.org/abs/2509.26618).

---

Made with ❤️ by [Sperid Labs](https://github.com/speridlabs)
