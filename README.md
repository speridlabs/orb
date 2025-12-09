---
license: apache-2.0
tags:
  - depth-estimation
  - panorama
  - 360
  - computer-vision
  - pytorch
library_name: pytorch
---

# ORB: Omni-directional Reconstruction Backbone

**ORB (Omni-directional Reconstruction Backbone)** is a 360° panorama depth estimation model that predicts dense, scale-invariant distance from a single panorama in an end-to-end manner, with remarkable geometric fidelity and strong zero-shot generalization.

## 🛠️ Setup
> This installation was tested on: Ubuntu 20.04 LTS, Python 3.12, CUDA 12.2, NVIDIA GeForce RTX 3090.

1. Clone the repository:
```bash
git clone https://github.com/speridlabs/ORB.git
cd ORB
```

2. Install dependencies using conda:
```bash
conda create -n orb python=3.12 -y
conda activate orb
pip install -e src
```
> For macOS users: Please remove `xformers==0.0.28.post2` (line 16) from `src/pyproject.toml` before `pip install -e src`, as [xFormers does not support macOS](https://github.com/facebookresearch/xformers/issues/775#issuecomment-1611284979).

## 🤗 Gradio Demo
Local demo:
```bash
python app.py
```

## 📦 Python API

ORB provides a simple Python API for depth prediction:

```python
from orb import OrbPredictor

# Context manager (automatic cleanup)
with OrbPredictor() as predictor:
    distance = predictor.predict('panorama.png')

# One-liner
from orb import predict_pano_depth
distance = predict_pano_depth('panorama.png')
```

See `src/orb/predictor.py` for more examples and API documentation.

## 🤝 Acknowledgement

This implementation is impossible without the awesome contributions of [MoGe](https://wangrc.site/MoGePage/), [UniK3D](https://lpiccinelli-eth.github.io/pub/unik3d/), [Lotus](https://lotus3d.github.io/), [Marigold](https://marigoldmonodepth.github.io/), [DINOv2](https://github.com/facebookresearch/dinov2), [Accelerate](https://github.com/huggingface/accelerate), [Gradio](https://github.com/gradio-app/gradio), [HuggingFace Hub](https://github.com/huggingface/huggingface_hub), and [PyTorch](https://pytorch.org/) to the open-source community.

---

## 📚 Attribution

**ORB is based on DA²: Depth Anything in Any Direction**

**Original DA² Paper:**
```bibtex
@article{li2025depth,
  title={DA $^{2}$: Depth Anything in Any Direction},
  author={Li, Haodong and Zheng, Wangguangdong and He, Jing and Liu, Yuhao and Lin, Xin and Yang, Xin and Chen, Ying-Cong and Guo, Chunchao},
  journal={arXiv preprint arXiv:2509.26618},
  year={2025}
}
```
