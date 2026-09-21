# Orb: Omni-directional Reconstruction Backbone

Orb recovers geometry from a single panorama.

Panorama in; metric distance, normals, points and a sky mask out.

```python
import orb

model = orb.Orb().cuda()
out = model("room.jpg")                 # OrbOutput: rgb, distance (inf on sky), normal, mask, sky_radius

orb.save(out, "results/room")           # pano maps + 12 perspective views + pointcloud.ply
orb.export_to_colmap(out, "results/room")   # + colmap/0/{cameras,images,points3D}.bin
```



https://github.com/user-attachments/assets/3f38dad3-02ed-4167-9a1f-0f3e3d5b8267



## Install

Needs: Linux, Python 3.12, an NVIDIA GPU with a CUDA 13 driver. torch 2.11.0 + cu130 is pinned (native Blackwell, see [fornax → B300](https://github.com/speridlabs/fornax#prebuilt-wheel-recommended)).

```bash
uv sync            # runtime
uv sync --dev      # + ruff, basedpyright, pytest
uv run orb-prefetch    # optional: weights into the HF cache + first-run kernel compile
```

Pin in your project's `pyproject.toml`:

```toml
[project]
dependencies = ["torch==2.11.0", "orb @ git+https://github.com/speridlabs/orb.git@d7aeee1"]   # pin a commit

[tool.uv.sources]
torch = { index = "pytorch-cu130" }

[[tool.uv.index]]
explicit = true
name     = "pytorch-cu130"
url      = "https://download.pytorch.org/whl/cu130"
```

## Usage

### Call options

```python
out = model(pano, max_size=4096, fusion_size=2048, sky_threshold=0.2)
```

| argument | default | effect |
|---|---|---|
| `max_size` | 4096 | panorama width fed to MoGe-3 — only ever downscales (crops follow: 512 px at 2048, 1024 px at ≥ 4096); output maps stay at the input resolution |
| `fusion_size` | 2048 | width of the equirectangular solve grid (capped at the panorama width) |
| `sky_threshold` | 0.2 | pixels with surface probability below it are sky and placed on a far shell |

Input may be a path, `PIL.Image`, `numpy` array, `torch.Tensor` (HWC or CHW, 0–1 or 0–255) or an `orb.Panorama`; width must be twice the height.

Sky only (two light MoGe-3 passes on the panorama, ~0.3 s, no per-view depth):

```python
sky = model.sky_mask(pano)          # SkyMask: .mask (H, W) bool, .probability (H, W), .threshold
```

`out.distance` is metric radial distance with `inf` on sky; `out.sky_mask` / `out.geometry_mask` derive from it, `out.points()` places sky on a sphere of `out.sky_radius` (or a radius you pass), `out.rays()` gives the unit directions.

### Save and export

```python
from orb.io import ViewSet

orb.save(out, "results/room", views=ViewSet(count=12, fov_deg=100), pointcloud="geometry", budget=2_000_000)
```

```
results/room/
├── pano.jpg  pano_depth.tiff  pano_depth.png  pano_normal.png  pano_sky.png  pano_mask.png  meta.json
├── images/000.jpg …   depths/000.tiff …   normals/000.png …   masks/000.png …
├── pointcloud.ply
└── colmap/0/cameras.bin  images.bin  points3D.bin          (export_to_colmap)
```

Point-cloud kinds: `full`, `geometry`, `sky`, `full_no_edge`, `geometry_no_edge`. `hole_free` and `orb.io.export_mesh` raise `ExportNotImplementedError` for now.

### Compose your own

Every stage is importable and usable on its own — see [`examples/complex.py`](examples/complex.py).

```python
from orb.stages import Fusion, MoGe3, ScaleAlign, Sky, Split, Surface
```

## Development

```bash
uv run ruff check . && uv run basedpyright && uv run pytest
```

Architecture, conventions and gotchas: [`AGENTS.md`](AGENTS.md).
