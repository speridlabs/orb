# Orb: Omni-directional Reconstruction Backbone

Orb recovers geometry from a single panorama.

Panorama in; metric distance, normals, points and a sky mask out.

```python
import orb

model = orb.Orb().cuda()
out = model("room.jpg")                 # OrbOutput: rgb, distance, normal, mask, sky_mask, meta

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
out = model(pano, max_size=4096, fusion_size=4096, sky_threshold=0.2)
```

| argument | default | effect |
|---|---|---|
| `max_size` | 4096 | working panorama width — only ever downscales (90° crops are 1024 px at 4096; use `max_size=8192` with an 8192-wide input for 2048 px crops); output maps stay at the input resolution |
| `fusion_size` | 4096 | width of the equirectangular solve grid (capped at the working panorama width) |
| `sky_threshold` | 0.2 | pixels with surface probability below it are sky |

Input may be a path, `PIL.Image`, `numpy` array, `torch.Tensor` (HWC or CHW, 0–1 or 0–255) or an `orb.Panorama`; width must be twice the height.

Sky only (two MoGe-3 passes on the panorama, no per-view depth):

```python
sky = model.sky_mask(pano)          # SkyMask: .mask (H, W) bool, .probability (H, W), .threshold
```

`out.distance` is metric radial distance (metres along the ray), `inf` wherever there is no geometry. `out.mask` is where there is geometry, `out.sky_mask` where there is sky; `out.holes` (`~mask & ~sky_mask`) is what no view could predict. `out.points()` and `out.rays()` compute on demand; `OrbOutput` is keyword-only. The model never places sky on a shell — that is the consumer's call (see `sky_shell` below).

### Save and export

```python
from orb.io import ViewSet

orb.save(out, "results/room", views=ViewSet(count=12, fov_deg=100), pointcloud="geometry", budget=2_000_000, sky_shell=3.0)
```

`sky_shell` is a multiplier of the scene's far distance (0.999-quantile of geometry): sky pixels are placed at that radius in `pano_depth_with_sky.tiff`, the perspective depths and the `sky` / `full` point clouds. Pass `sky_shell=None` to keep sky at `inf` everywhere (kinds that place sky then raise `SkyShellRequiredError`). `orb.io.sky_radius(out, sky_shell)` gives the radius in metres, `orb.io.with_sky(out, radius)` the shelled map.

```
results/room/
├── pano.jpg  pano_depth.tiff  pano_depth_with_sky.tiff  pano_depth.png  pano_normal.png  pano_sky.png  pano_mask.png  meta.json
├── images/000.jpg …   depths/000.tiff …   normals/000.png …   masks/000.png …
├── pointcloud.ply
└── colmap/0/cameras.bin  images.bin  points3D.bin          (export_to_colmap)
```

Point-cloud kinds: `full`, `geometry`, `sky`, `full_no_edge`, `geometry_no_edge`. `pointcloud` may also be a list of kinds — then each is written as `pointcloud_<kind>.ply`. `orb.io.export_mesh` raises `ExportNotImplementedError` for now.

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
