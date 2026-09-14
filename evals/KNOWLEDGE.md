# ORB — Panorama Depth Knowledge Base

Single source of truth for the panorama→depth problem, everything we researched,
what we adopted, what we discarded and why, where to get the references, and the
plan ORB implements.

---

## 1. Problem

Input: one 360° equirectangular (ERP) RGB panorama.
Output (in-memory GPU tensors): a dense **distance** panorama (radial distance
from the panorama center, same resolution as input), a **normal** panorama, a
validity **mask**, a **sky** mask, and a 3D **point cloud** / COLMAP export.

Constraint that shaped every decision: **target GPU is an 8 GB RTX 5070 Laptop
(Blackwell, sm_120, needs CUDA 12.8 / cu128 wheels)**. 8 GB VRAM forces
microbatched per-view inference and 512² default crops.

---

## 2. The two families, and why we chose split-and-fuse

**Native-360 models** (DA² "Depth Anything in Any Direction", DAP): one
sphere-aware network ingests the ERP directly and outputs panorama depth/distance.
- Pros: end-to-end, fast, no fusion machinery.
- Cons: trained at low resolution on smaller datasets → blurry floors, weak fine
  detail, scale-invariant only, back-seam artifacts. This is what the *old* ORB
  was (a DA²/SphereViT wrapper).

**Split-and-fuse** (MoGe panorama, HY-World, 360MonoDepth, worldfm): split ERP
into perspective crops, run a strong perspective MDE per crop, fuse the per-view
predictions back into one ERP map.
- Pros: perspective MDEs (MoGe-2) are sharper, trained on far more data, give
  metric scale + normals. Production winners all use this family.
- Cons: per-view scale drift, seams, needs a fusion solver.

**Verdict: split-and-fuse with MoGe-2.** Confirmed by production data (see §7):
every top world-model on the leaked World-Score benchmark uses perspective
MDE + fusion, not native-360. DA²'s paper claim that it beats 360MonoDepth is
**structurally biased** — it compared `360MonoDepth + MiDaS (2020)` against
`DA² (2025)`, never against `360MonoDepth + MoGe-2`. The fusion algorithm was
never the weakness; the 2020 MDE backbone was.

---

## 3. Pipeline anatomy

```
ERP RGB
  → resize to working resolution (cap longest edge)
  → plan N virtual perspective cameras on the sphere (we own the cameras → exact FoV/intrinsics/extrinsics)
  → project ERP → N perspective crops  (GPU grid_sample)
  → MoGe-2 per crop  → per-view radial distance (points.norm), mask, [normal]
  → fuse views → one ERP log-distance field  (gradient + Laplacian, LSMR, wrap-x)
  → anchor scale  (front view metric → global scalar)
  → sky handling  (TSDF bound)
  → pole smoothing
  → resize distance to input res; rays = ERP directions; points = rays·distance; normals from points
  → export: point cloud / COLMAP
```

Key unit fact: the spherical quantity for panorama fusion is **radial distance =
`points.norm(dim=-1)`**, NOT MoGe's `output["depth"]` (which is z-depth in the
crop camera). Mixing them silently warps geometry.

We synthesize the cameras, so we always know `fov_x` exactly and pass it to
`MoGe.infer(..., fov_x=...)`. Not passing it makes MoGe estimate focal/shift
jointly and degrades the point map.

---

## 4. Components

### View planning
- Icosphere subdivision: L0=12, L1=42, L2=162, L3=642 vertices (`V = 10·4ⁿ + 2`).
- Fibonacci sphere: any N, golden-angle spiral, near-uniform.
- HY-World default: **icosphere L1 = 42 views @ 90° FoV @ 512²**.
- worldfm: 42 Fibonacci @ 45° FoV. Narrower FoV = less distortion, more overlap.
- At 90° FoV, 12 views already cover the sphere; 42 gives ~5–8 views per pano pixel.

### Projection (ERP → perspective)
- HY-World / MoGe use `cv2.remap` per view on CPU (`BORDER_WRAP` for the seam).
- ORB uses **`F.grid_sample` on GPU**, all views batched — faster and keeps data
  on-device. Sampling grids are precomputed per (resolution, view-set) and cached.

### MDE backend — MoGe-2 (`Ruicheng/moge-2-vitl-normal`, MIT, 331M)
- `infer()` returns `points (H,W,3)`, `depth (H,W)`, `mask`, `normal`,
  `intrinsics`. Internally: affine-invariant point map + cls-token metric scale,
  then focal/shift recovery (`recover_focal_shift`), then `metric_scale` applied.
- Metric scale is **per-image (one scalar)** → independent crops disagree by
  ~5–48% (MoGe issues #73/#91/#97). This is the per-view drift we must reconcile.
- `resolution_level` / `num_tokens` controls internal sharpness vs VRAM.

### Fusion — gradient + Laplacian + LSMR (the HY-World / MoGe-upstream solver)
- Work in **log-distance**. Each view warped to ERP gives gradient (∂x, ∂y) and
  Laplacian observations, mask-averaged across views.
- Solve over-determined sparse system `min ‖A x − b‖²` with **LSMR**, wrap-x=True,
  wrap-y=False, coarse-to-fine init (256→…→full). `panorama = exp(x)`.
- HY-World's only "GPU acceleration" is swapping `scipy.sparse.linalg.lsmr` for
  `cupyx.scipy.sparse.linalg.lsmr` (~10 lines). ORB does the same; CPU scipy is
  the fallback.
- Output is **relative** (log-space has an additive gauge nullspace) → needs a
  scale anchor for metric output.

### Scale anchor — front-view metric (ORB v1 choice)
- Take the front view (yaw=0, pitch=0) MoGe metric distance. Solve one scalar `c`
  so `exp(fused_log + c)` matches the front view's metric distance over its
  footprint (robust median/Huber). Multiply whole panorama by `exp(c)`.
- Future: joint all-views anchor (more robust to a bad front view).

### Sky — TSDF bound (ORB v1 choice)
- MoGe returns `inf`/garbage for sky. HY-World just fills invalid with
  `nanquantile(0.999)`.
- ORB: **TSDF-style** — detect invalid/over-range pixels, clamp them to a sky
  sphere radius (auto from a high depth quantile, or fixed), emit a `sky_mask`.
  Gives a bounded scene + a clean sky shell rather than `inf` floaters.
- Hook left for swapping in **segmentation** (ONNX skyseg / SegFormer) later.

### Normals (output and constraint)
- HY-World discards MoGe per-view normals. ORB derives the panorama normal map
  from the fused points (neighbor cross-products on the sphere grid).
- **Normal constraint** (`use_normal_constraint`, `normal_weight`, `normal_edge_tau`):
  MoGe per-view normals → extra log-distance gradient rows,
  `∂(log d)/∂u = -(n·∂ray/∂u)/(n·ray)` in ORB's z-up ERP convention
  (finite-difference verified). Rows are weighted by `|n·ray|` and **dropped at
  depth discontinuities** (`|∇log d| > normal_edge_tau`) — without that mask the
  constraint drags silhouettes into the background. HY-World's original version
  used a y-up convention and was inert/noisy in ORB before 2026-09. See §12.

### Pole smoothing
- ERP over-samples poles; nadir shows left/right inconsistency.
- `smooth_south_pole_depth(ratio=0.05)` — quantile-robust averaging of bottom rows
  blended upward. Copied from HY-World.

### Point cloud — see §6 for the discussion the user asked for.

---

## 5. Reference implementations

| Source | Repo / link | What we take |
|---|---|---|
| MoGe / MoGe-2 | https://github.com/microsoft/MoGe — weights `Ruicheng/moge-2-vitl-normal` | backend; upstream `merge_panorama_depth`, `grad_equation`, `poisson_equation` |
| HY-World 2.0 | https://github.com/Tencent-Hunyuan/HY-World-2.0 ; report https://3d-models.hunyuan.tencent.com/world/world2_0/HY_World_2_0.pdf | `panorama_utils.py` is ~70% of our pipeline: `get_panorama_cameras_v2`, `split_panorama_image`, `merge_panorama_depth_gpu` (cupy LSMR), `smooth_south_pole_depth`, `pred_pano_depth`, `convert_rgbd2pcd_panorama`, `normal_to_log_distance_gradient` (unused) |
| HY-World 1.0 | https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0 | sky/edge cleanup, `depth_match`, Sobel edge mask (deferred) |
| worldfm | https://github.com/inspatio/worldfm | 42 Fibonacci @ 45° clue |
| 360MonoDepth | https://github.com/manurare/360monodepth ; arXiv 2111.15669 | deformable 5×8 scale/offset alignment (Phase 2, port residuals to torch; we skip their correspondence code — our cameras are known) |
| DA² | https://github.com/EnVision-Research/DA-2 ; arXiv 2509.26618 | baseline only; biased comparison noted |
| MoGe issues | #73 #91 #97 on microsoft/MoGe | confirm per-view metric drift |
| Spaitial audit | internal | confirms `fixed_sky_tsdf` is a real production filter |

---

## 6. Point cloud conversion — old ORB vs HY-World

**Old ORB** (`utils/distance.py` + `colmap/export.py`):
`distance_to_points` builds rays from an ERP grid with `yaw=(u-0.5)·2π`,
`pitch=(v-0.5)·π`, `dir=[sinYaw·cosPitch, sinPitch, cosYaw·cosPitch]`, then
`points = dir·distance`; `points_to_ply` masks + writes binary PLY.

**HY-World** (`convert_rgbd2pcd_panorama`): same `points = distance·rays` core,
but adds practical machinery:
- GPU tensors throughout, optional resize to `max_size`.
- **Renormalizes ray directions after interpolation** (important when downscaling
  rays — interpolated unit vectors are no longer unit length).
- Optional random dropout to cap at ~1M points.
- A `convert_rgbd2pcd_multi_scale_panorama` variant that **densifies by depth
  band** (more points near, fewer far) — point density ∝ depth so far surfaces
  aren't starved and near surfaces aren't over-dense.
- A `convert_rgbd2mesh_panorama` (triangle mesh + boundary spike fill) — out of
  ORB scope (we stop at point cloud + COLMAP).

**Why HY's is better for us**: ray renormalization-after-resize correctness, GPU
residency, and the multi-scale density option. **Why ours stays relevant**: the
ray convention must match `orb/colmap` exactly. **Decision**: port a clean
`distance_to_points` / `points_to_normals` / `points_to_ply` into `orb/pointcloud.py`
using HY's correctness fixes, keep ORB's ray convention so COLMAP export is
unchanged, expose the multi-scale option as a flag, and route COLMAP export
through it.

---

## 7. Production reality (leaked World-Score benchmark, Apr 2026)

```
Echo-2 (Spaitial)   72.86   MoGe + iterative Difix + fixed_sky_tsdf + vertex_normal_filtering + ...
Marble 1.1 (WL)     69.53
HY-World 2.0        69.37   MoGe-2 + 42 views + GPU LSMR + sky mask
Lyra 2.0 (Decart)   62.28
```
- None of the leaders use native-360 (DA²/DAP). Split-and-fuse wins.
- HY-World 2.0 is **not** SOTA; Spaitial beats it with iterative refinement +
  filters (3DGS-stage, out of ORB scope).
- `fixed_sky_tsdf` is verbatim in Spaitial's production config string → our TSDF
  choice is production-validated.

---

## 8. Discarded (and why)

- **Native-360 as primary (DA²/DAP)** — blurry, scale-invariant; production
  doesn't use it. Kept only as historical baseline; old ORB model removed.
- **cedarconnor ComfyUI z_buffer/affine/poisson merge** — real and interesting,
  but we follow HY's LSMR first; revisit merge variants only if needed.
- **360MonoDepth binary drop-in** — GLIBC hell, 22 vendored .so, Py3.8-only
  wheel, Linux-x86_64-only, 4K sparse-matrix overflow. If we want their
  alignment, port the 3 Ceres residuals to torch+LBFGS (~300 LOC); skip their
  correspondence code (we know our cameras analytically).
- **Difix iterative refinement, VLM gating, cameras_fix, novel-view depth
  augment** — all 3DGS-stage, outside ORB (panorama→depth only).
- **Edge masks / per-view affine / joint anchor** — deferred by user; add later
  if quality needs it.

---

## 9. ORB v1 — locked decisions

- Backend: MoGe-2 ViT-L Normal, called as an `nn.Module` submodule (lifecycle via
  standard torch `.to()/.eval()/.half()`).
- Views: icosphere L1 = 42 @ 90° @ 512² default; FoV / N / crop res / max input
  all configurable with defaults.
- Projection: GPU `grid_sample`, batched.
- Fusion: HY-World LSMR (cupy GPU default, scipy CPU fallback), exactly HY's math.
- Scale: front-view metric anchor → scale whole panorama.
- Sky: TSDF bound, segmentation hook left.
- Pole smoothing: on (0.05).
- Normals: derived from fused points; `normal_to_log_distance_gradient` present
  but commented/disabled for A/B.
- Output: in-memory GPU tensors (shapes in code/types.py).
- Point cloud: HY-style util in `orb/pointcloud.py`, used by COLMAP export.
- Removed: old DA² model, eval, configs, example, old utils. Kept: `orb/colmap`.

---

## 10. Future phases

- Phase 2 quality (if needed): per-view affine alignment, 360MonoDepth deformable
  grids (torch port), normal-gradient constraint, edge masks, joint scale anchor.
- Phase 2 sky: ONNX skyseg / SegFormer behind the existing hook.
- Phase 2 speed: multi-CUDA-stream render/infer/fuse overlap; profile-gated.

---

## 12. Findings — the "wavy straight surfaces" investigation (2026-09)

Full detail and numbers: `PLAN.md`. Tools: `bench/cache_views.py`, `bench/fuse_cached.py`,
`bench/straightness.py` + `bench/columns.json`, `bench/pair_residuals.py`,
`bench/synthetic.py`, `bench/panoinfinigen.py`.

- **Metric**: for a true vertical at ERP column x, `r(y) = d(y)·sin φ(y)` is constant;
  *bend %* = low-passed, detrended peak-to-peak / mean. Validated on PanoInfinigen GT
  (true verticals: 0.02 % median bend).
- **Root cause**: each MoGe-2 view already bows elongated verticals along the ray
  (china torii 4.5–5.8 % per view vs 6.5 % fused). Views share the panorama center →
  no parallax → cross-view fusion cannot correct an along-ray error all views share.
  LSMR convergence, warping and view rigs are not the cause.
- **Cross-view disagreement** of MoGe-2 views is large (robust std of log distance
  20 % china, 24 % inca, 7 % cozy, 45 % white); a per-view scalar explains 91–97 %.
  `orb/align.py` (joint IRLS, bases `scale | affine_z | loglin | disp_affine | gridG`)
  reduces it to 1.2–2.7 %. On 24 PanoInfinigen GT scenes `grid3` **worsens** AbsRel
  (3.51 → 4.88 %) — deformable grids absorb geometry; `scale` + frustum weights +
  fidelity rows **improves** it (→ 2.96 %, best config).
- **Fidelity rows** (`fidelity_weight`, 360MonoDepth λ=0.1 idea) make the fused
  panorama metric by construction (front-view factor 0.8–1.1 instead of 1.7–4.8;
  synthetic 1.002). Harmful without alignment. Fixes MoGe #97 as a side effect.
- **Normal constraint** straightens smooth verticals: china torii 6.5 → 1.4 % (w=10),
  white posts 7.3 → 2.6 %, cozy 5.4 → 4.5 %, PanoInfinigen bend mean 2.99 → 2.80 %
  (18/24 scenes improve). Cost ≤ 0.3 pt AbsRel and a visible global scale shift at
  w=10 on real scenes. Carved/relief columns (inca) do not respond — only a better
  per-view backbone (MoGe-3) can help there.
- **Rig bug fixed**: the two icosphere-42 vertices at ±z gave NaN extrinsics with
  `up=[0,0,1]` (since v1); those views were silently discarded and poisoned the
  normal accumulation. `geometry.view_cameras` now uses an alternate up vector.
- `views92` snaps to 42 (icosphere levels 12/42/162/642); use `fibonacci` for other N.
- Defaults are **unchanged** pending human A/B; candidate:
  `align_basis="scale", fusion_weights="frustum", fidelity_weight=0.1,
  use_normal_constraint=True, normal_weight=3–10, scale_mode="consensus"`.
- GT sources vetted for benchmarks: PanoInfinigen (prs-eth, HF, BSD-3 indoor/nature,
  4K ERP + metric radial depth + Y-up normals, 90 panos/shard), Structured3D (form),
  Replica (self-render), Pano3D/Stanford2D3D (real scans, mask holes).

## 11. Open decisions for the user

1. **Output tensor layout** — channel-first (NCHW/3HW) vs channel-last (HWC).
   See `orb/types.py`. Default chosen = channel-last maps + CHW rgb option.
2. **Multi-scale point cloud density** — on/off by default in COLMAP export.
3. **Working/crop resolution** — pending the `bench/resolution_sweep.py` results
   on the 8 GB GPU.
