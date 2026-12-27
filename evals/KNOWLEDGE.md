# ORB — Panorama Depth Knowledge Base

Single source of truth for the panorama→depth problem, everything we researched,
what we adopted, what we discarded and why, where to get the references, and the
plan ORB implements.

**Read §13 first**: it describes the shipped pipeline (v4, Sep 2026) and supersedes
§9 (v1 locked decisions) and the "candidate defaults" in §12 wherever they differ.
Numbers there are measured; the reasoning behind each is in the sections they cite.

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

## 9. ORB v1 — locked decisions (superseded by §13; kept for history)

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

---

## 13. Shipped pipeline (v4, 2026-09)

Package layout, contract and gotchas live in `/AGENTS.md`; per-decision history with all
intermediate numbers in `data/legacy/INFO.md` (untracked). This section is the digest.

### 13.1 Architecture and defaults

`Orb()` (no config object) → `model(pano, max_size=4096, fusion_size=2048, sky_threshold=0.2)`
→ `OrbOutput(rgb, distance, normal, mask, sky_mask, meta)` at the input resolution
(`distance` is `inf` wherever `~mask`; `sky_mask` ⊂ `~mask`, the rest are holes; `rays()` /
`points()` computed on demand; the sky shell is an export argument, `sky_shell`, never baked
into the model — 2026-09-21). Stages, each an independently usable `Stage[In, Out]`:
`Split` (42 icosphere views @ 90°, crop = W·90/360 clamped 256..1024, gnomonic `grid_sample`)
→ `MoGe3` (ViT-L, 3 refine steps, bf16 encoder, VRAM-adaptive batch, cap 8)
→ `Sky` (§13.3) → `ScaleAlign` (joint per-view log-scale, Huber IRLS, float64 42×42 solve)
→ `Fusion` (§13.2) → `Surface` (marks sky/holes as `inf`, nadir smoothing, normals).
`max_size` only downscales (bilinear — MoGe-3 loses accuracy on area-resampled input:
GT aligned AbsRel 4.01 → 3.76 %). Everything else is a module constant.

`Orb.sky_mask(pano)` gives the sky alone (two light MoGe passes, 0.25 s H100 / 0.9 s laptop).
`Orb.from_pretrained(path)` / `orb-prefetch <path>`: MoGe-3's single `model.pt` (1.48 GB)
is all of orb's weights. JPEGs decode on the GPU (nvjpeg): 8–10 K in 0.1–0.2 s.

### 13.2 Fusion — what was learned since §12

- Old numpy/scipy/cupy fusion replaced by a torch matrix-free LSMR (gather/`index_add_`
  blocks); bit-identical to the old code on the same views, 6 s → 0.6 s (laptop),
  0.5–1 s on an H100 at 2048 grid. **Scipy's LSMR stops on `test1 <= rtol`, not the
  documented `t1`** — using `t1` stops 5× too early (17 % error). float32 rows are fine.
- **Normal rows are vertical-direction only (v3).** The x rows copied MoGe's noisy wall
  *azimuth* into flat walls as 20–40 px stripes (grid-independent; the old 2k output had
  them too, coarser). Refuted as causes: LSMR convergence, edge threshold scaling with grid,
  row weights, view count. Straightness on the 20 annotated real verticals: no normals 5.29 %,
  x+y 4.35 %, **y-only 4.19 %** (cozy); GT bend 1.53 → 0.81 % holds. Smoothing the normals
  (31 px) or deriving them from the fused depth halves the stripes but does not remove them.
  Root cause: MoGe-3's normal head is a *base-model* head, never refined, noisy on textureless
  planes — the useful signal is its "this is vertical" verdict, the harmful one its azimuth.
- Five real bugs fixed in v2 (Oracle review): gnomonic sampling missed the −0.5 px centre
  (0.5 px RGB↔geometry misregistration), warp sampled log-distance/normals bilinearly across
  invalid (sky) pixels (wobble on thin poles), geometry and shell were upsampled together
  (silhouette streaks into the shell), normals accumulated with binary validity instead of
  frustum weights, x-row edge exclusion covered one endpoint.
- **Rig study (H100, 22 scenes, same rows)**: 162 views @ 90° = identical bend at 3× cost
  (same rays → same bend — confirms §12's root cause); 42 @ 110° worse (4.47 vs 4.06 %);
  12 @ 110° slightly worse (4.28) at half the time (fast-mode candidate); 42×90 + 12×130
  two-scale rig the only improvement (3.94). Views and FOV are not the lever; the constraint is.
  MoGe is told the FOV (`fov_x`), so any rig works without a focal solve.

### 13.3 Sky — the whole story

- **Detector = MoGe-3's mask head on the panorama**, sky = probability < 0.2 (user decision).
  It is "P(finite surface)", not a semantic class and not a confidence map; MoGe has no per-pixel
  confidence. Threshold study (14 panos, prob maps in `data/sky_compare`): 0.5/0.4 paint
  floors (casa 11 %/9 %), 0.3 → 0.6 %, 0.25 → 0.1 %, **0.2 → 0** with 1.2 % of branch-gap sky
  lost on gardenR (0.15 loses 2.4 %). Painted/hazy sky (white) and sky behind windows are
  invisible at any threshold (mid-gray to white in the map).
- Compared on the ERP: EoMT (semantic, +1.3 GB, gets painted sky), skyseg U²-Net (false
  ceilings 15 % on game, false Pokéballs), MoGe-2 L/B mask heads (miss painted sky / false
  floors). Per-crop majority voting matched the panorama pass at IoU 0.96–0.99 and cost 20×.
- **Per-crop fusion of the mask fails the other way**: shown a perspective crop full of sky,
  MoGe-3 says "surface" (garden 41.6 → 0.3 %, pokemon 32 → 1 %). The ERP pass sees sky well
  but the ERP is degenerate at the poles: the nadir floor is a smeared stripe MoGe has never
  seen → "no surface" band on smooth floors (pavilion 13 %, tomb 17 % of the bottom rows).
- **Fix (v4)**: a second pass on the panorama with the poles rotated to the horizon supplies the
  probability for the nadir cap only (72°–80° below the horizon). Nadir bands → 0, every other
  pixel unchanged. The rotated pass must NOT be used elsewhere: MoGe only recognises painted
  sky when it sits at the top of the image (pokemon 32 → 0.1 % if blended everywhere).
- Component filter (user spec): drop a sky blob only if small (< 0.05 % of the image), unseeded
  (no pixel < 0.10) and not within 8 px of a kept blob. Cleans speckle; does not touch the
  large indoor false blobs on GT ids 70/44.
- **Shell radius is still open.** 3 × q0.999 of geometry followed MoGe's far haze once EoMT
  left (china 2978 m, fantasy 993 m — invisible beyond the viewer's 1000 m far plane).
  HY-World 2 uses `max(depth)` only *after* clipping geometry to q0.99 and (outdoors)
  contracting distances beyond 8 × median into [c, 2c) — its sky hugs the last geometry.
  Candidate: 1 × q0.99 of edge-free geometry (china 42 m, garden 20 m, crossing 72 m);
  ~1 % of geometry pixels (haze) then sit beyond the sphere. The raw fused depth of sky
  pixels is meaningless (solver default 1 m where no view has data; 30–80 m guesses
  elsewhere), so a rule outside the network is unavoidable.
- **Sky diffusion**: my first test copied the nearest geometry pixel's depth along a ramp to
  a 3 km sphere — streaky skirts, wrong. HY-World's real method is an iterative 31×31
  flood-mean fill of the geometry depth into the sky, smoothstep over 100 px to the sky value,
  in linear depth, computed once at the end over the *final* scene (after expansion) as a
  supervision cloud for the GS trainer — not something orb should bake in. Curtains
  (extruding foreground along the ray to the background depth) were tested as points and
  rejected by the user: they read as horizontal striped walls.

### 13.4 Accuracy (24 PanoInfinigen indoor GT, 2560 input, sky px excluded)

| config | aligned AbsRel | metric AbsRel | δ1 | bend median |
|---|---|---|---|---|
| MoGe-2 + HY fusion (base) | 3.51 | 9.3 | 0.989 | 1.53 |
| old final stack (sky off, front anchor) | 3.14 | 9.9 | 0.987 | 0.95 |
| v1 2048/1024 | 3.24 (3.15) | 12.0 | 0.987 | 0.95 |
| v1 4096/2048 | 3.35 (3.09) | 13.0 | 0.987 | 0.98 |

Metric scale is consensus-only now (front anchor deleted) and ≈ 6 % too far on this set.
Pipeline is bit-deterministic run to run. Real panos, 20 annotated verticals: old 3.95 %,
4k 3.71 %, y-only 3.79 %.

**Competitors on the same 24 scenes (H100, sky masked)**: PaGeR metric 0.90 aligned / 4.6
metric — but PanoInfinigen is PaGeR's own training set; zero-shot field: DAP 4.21, DA² 5.22,
UniK3D-L 9.45, DA360 11.0 (4.2 affine-disparity), Depth Anywhere 33.5; MoGe-2
`infer_panorama.py` did not finish (930 s/scene SciPy fusion). Ours 3.15 → best zero-shot on
shape, 7–20× slower. No published PanoInfinigen depth table exists; published SI numbers on
Matterport/Stanford2D3D: PaGeR 5.9–9.7, DA² 6.7–7.2, DA360 7.1–7.9, split-and-fuse MoGe 10–16.
Details: `evals/competitors/README.md`.

### 13.5 Performance

| | RTX 5070 Laptop 8 GB | H100 SXM |
|---|---|---|
| warm call, 4K | ≈ 30 s (MoGe 27–30 = 93 %) | 4.6 s (MoGe 3.5, fusion 0.5–1.1, sky 0.25) |
| 8K / 10K input | +1–2 s (maps only; MoGe sees ≤ 4096) | ≈ 5 s |
| peak VRAM | 4.1–6.8 GB (batch 1–2) | 14 GB (batch 8; 24 GB at 16 for the same speed) |
| import + weights | 3.4 s | 4.5 s (meta-device build + `assign=True`; was 8.5) |
| first run on a machine | +15–35 s Triton/FlexGEMM compile | idem; FlexGEMM autotune fires once after 100 kernel calls (+19 s) |

Levers not taken: refine steps 3 → 1 (−10 s laptop / −1.3 s H100, per-view bend 2.84 → 3.19 %),
12 views @ 110° (H100 2.4 s), token level 9 → 7 (unmeasured). Memory rule: anything chunked
sizes itself from free VRAM (MoGe batch, fusion warp, normal bands) — a fixed chunk that slows
an H100 to fit 8 GB is a bug. Remaining cold-start item: ship `~/.triton/cache` and
`~/.flex_gemm/autotune_cache.json` per GPU name (`TRITON_CACHE_DIR`,
`FLEX_GEMM_AUTOTUNE_CACHE_PATH`).

### 13.6 Point clouds and what mundus should know

- Kinds: `full | geometry | sky | *_no_edge` (depth-edge rtol 0.1); `hole_free` and meshes raise.
- Density is per pixel, i.e. ∝ 1/d²: cozy 186 k pts/m² at 1 m vs 6 k at 5 m; china 99 % of the
  surface area (far haze) holds 4 % of the points. Planned `Budget(geometry, sky)`: sample the
  ERP quads by area (uniform inside R ≈ 4 × median, per-pixel beyond, colour from full-res
  RGB), sky budgeted separately on the sphere. Pure uniform density outdoors would spend the
  whole budget on the far field.
- The viewer's "homogeneous" look of a test cloud was a regular lattice vs a random subset,
  not a 3D effect.
- Sky handling for splats belongs to the consumer, done once over the final scene (HY-World
  order: geometry → expansion → sky cloud). Orb exports mask + shell + probability; blending,
  curtains and TSDF are downstream.
- 12 views @ 100° FOV cover the sphere with 90 % of pixels seen twice (`save()` default);
  42 @ 90° give ≥ 5 views per pixel.

### 13.7 Working rules that came out of this

- Nothing quality-related changes without a before/after in the viewer (`data/viewer`,
  configs listed and described in `evals/helpers/viewer_manifest.py`); every version of the
  default is kept as `final_vN` next to `final`.
- GPU jobs run on the persistent RunPod H100 (`data/pod.json`, `POD.md`); the laptop is for
  smoke tests. Inputs are normalised copies (`data/panos_4k`, `_8k`) — never the 10–15 K originals.
- Imports are pyramid-sorted by line length (`scripts/sort_imports.py --check`).
- Experiments live in `data/experiments/*.py` and write viewer configs by hand; they never
  touch the package until the user picks a winner.

## 14. Resolution comparison (final_v5, 2026-12-27)

The working width still defaults to 4096. Fusion now defaults to 4096 or the working
width if smaller. Both sky passes take at most 2048 × 1024. The 90° crops are 1024 at
4K work and 2048 at 8K work (`max_size=8192`). Fusion projects views in memory-sized
bands instead of projecting the full rig before batching.

Warm medians on one H100 SXM, `69e5900` vs `final_v5`, including input but not file
exports. Excluded the first scene (`blue`) in each process; repeated the 4K baseline
after kernel autotuning. Numbers below compare identical inputs within each row.

| Input / work | Scenes | Before | After | Peak allocated after |
|---|---:|---:|---:|---:|
| 4K / 4K | 8 | 4.26 s | 4.82 s | 13.75 GB |
| 8K / 4K | 3 | 4.57 s | 5.22 s | 14.15 GB |
| 8K / 8K | 3 | 5.07 s | 5.80 s | 18.41 GB |

Across all 24 warm 4K viewer scenes, the new median was 5.11 s (3.93–6.29 s).
On the paired 4K subset, median fusion rose from 0.68 to 1.21 s; median sky time
stayed at 0.18 s. The viewer keeps `final` unchanged alongside `final_v5`.
