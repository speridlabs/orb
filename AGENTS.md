# AGENTS.md

Orb turns one equirectangular panorama into metric distance, normals, points and a sky mask. It is a `torch.nn.Module` (`Orb`) built from independently usable stages, and the geometry seed of [mundus](https://github.com/speridlabs/mundus). Read `data/legacy/INFO.md` before touching quality-affecting code: it holds every measured decision (what was tried, kept, dropped and why).

## Layout

```
orb/
├── model.py            # Orb(Stage[PanoramaLike, OrbOutput]) — forward() is one screen, call kwargs are the only config
├── errors.py           # typed exceptions, one dataclass per failure
├── types/              # boundary types: Panorama, Rig, Crops, Views, SkyMask, FusedDistance, FusedScene, OrbOutput; erp.py = ERP ray math
├── stages/             # every block is Stage[In, Out](nn.Module) with load()/unload()
│   ├── split/          # Panorama → Crops       icosphere-42 rig, gnomonic crops, ERP ray math
│   ├── depth/          # Crops → Views          MoGe-3 ViT-L (3 refine steps, bf16 encoder, VRAM-adaptive batch)
│   ├── sky/            # Panorama → SkyMask     MoGe-3 surface probability on the panorama (+ poles-rotated pass for the nadir cap), threshold 0.2; mark.py marks sky/holes as inf
│   ├── align/          # Views → Views          joint per-view log-scale (Huber IRLS) + crops↔ERP warp shared with fuse
│   ├── fuse/           # Views → FusedDistance  gradient/Laplacian/fidelity + vertical-only normal rows, torch LSMR
│   └── surface/        # FusedScene → OrbOutput nadir smoothing, sky-aware upsample, normals
├── io/                 # save(), export_to_colmap(), point clouds, perspective renders, sky shell (sky_shell multiplier); mesh raises
└── prefetch.py         # orb-prefetch: weights into the HF cache + first-run kernel compile
evals/                  # results (*.json), KNOWLEDGE.md, helpers/ (benchmarks, GT eval, straightness, viewer manifest), competitors/
scripts/                # repo maintenance (sort_imports.py)
tests/                  # CPU-only, synthetic inputs
data/                   # untracked: panos, outputs, viewer, caches, legacy notes (INFO.md), old code
```

Data flow: `Split → MoGe3 → (Sky) → ScaleAlign → Fusion → Surface`. `Orb.forward(x, max_size=4096, fusion_size=4096, sky_threshold=0.2)` are the only knobs; everything else is a module constant, decided by A/B in the viewer and recorded in `data/legacy/INFO.md`.

## Design contract

1. **One `Stage` per transformation, typed at both ends.** `Stage[In, Out]` with `forward(self, x: In) -> Out`. Extra inputs are a dataclass in `types/` (`FusedScene`), never tuples or dicts. Optional call arguments are keyword-only with defaults.
2. **Constants over config objects.** A tuned value is a module-level constant next to the code that uses it. It becomes a call argument only when the user asked for it (`max_size`, `fusion_size`, `sky_threshold`). No `OrbConfig`, no flags that select between algorithms.
3. **Parse at the boundary.** `Panorama.parse` and `__post_init__` checks are the only validation. Downstream trusts the types.
4. **Heavy imports live in `load()`** (`moge`, weights). `import orb` and `Orb()` never touch CUDA or the network; `Orb.load()` / `Orb.unload()` move weights in and out of VRAM. The depth model is the only weight holder; the sky stage borrows it.
5. **Unimplemented exports raise `ExportNotImplementedError`**, never a silent no-op (`mesh`). Failed image writes raise `ImageWriteError`.
6. **One file, one thing; past ~150 LOC, split.** Exports and classes at the top, private helpers at the bottom.
7. **Pure math is a function, state is a class.** Stages hold weights and buffers; `erp_directions`, `lsmr`, `mark_sky` are functions.

## Code style

- No top-of-file comments, no docstrings, no inline comments. A comment is a failure to name something.
- Single-line `if cond: return x` / `if cond: raise E(...)` is house style (E701 ignored). `ruff format` is not a gate; `ruff check` and `basedpyright` are.
- No `Any`, no `cast`, no `# type: ignore`. If the type does not fit, fix the design.
- Explicit imports; `__init__.py` re-exports with `__all__`; no wildcards.
- **Imports are pyramid-sorted by line length, not alphabetically** (ruff's isort rule is off). Blocks in this order, one blank line between them: `from __future__`; `import x` lines; `from x import` lines for external packages; then one block per `orb.<subpackage>` (alphabetical), each block shortest line first. `uv run python scripts/sort_imports.py` applies it to every file (`--check` in CI).
- Python 3.12, `type` aliases, `class Stage[In, Out]` generics, `from __future__ import annotations`.

## How to work here

- **Nothing quality-related changes without a before/after the user can look at.** Run `evals/helpers/bench_panos.py --tag <name>` on `data/panos`, regenerate `evals/helpers/viewer_manifest.py`, and point the user at the viewer (`python -m http.server 8000` inside `data/`, then `http://localhost:8000/viewer/`). `evals/helpers/straightness.py` gives the bend metric on annotated verticals; `evals/helpers/panoinfinigen.py` the GT metrics. Result JSONs live in `evals/`, the lessons in `evals/KNOWLEDGE.md`.
- When asking the user to decide, give a status table (implemented / testing / pending) and the numbers.
- Every measured result goes into `data/legacy/INFO.md` (decisions, timings, what was dropped and why). It is the memory across sessions.
- Benchmarks and caches never enter git: everything under `data/` is ignored.
- GPU jobs run on the persistent RunPod H100 described in `data/pod.json` / `data/experiments/pod_configs/POD.md` (reuse it; never create or delete pods; the local RTX 5070 is for smoke tests only).
- Use `uv`; never install into the system Python. The single venv is `.venv` (Python 3.12, torch 2.11 cu130).

## Gotchas

- **MoGe-3 mask head is the sky detector.** Its output is "probability that a finite surface exists"; sky is `probability < 0.2` on a pass over the whole panorama at up to 2048×1024, or native resolution if smaller. The ERP is degenerate at the poles and MoGe calls the smeared nadir floor "no surface", so the bottom cap (72°–80° below the horizon) takes its probability from a second pass on the panorama with the poles rotated to the horizon (`stages/sky/nadir.py`). Do not use the rotated pass elsewhere: MoGe only recognises painted/cartoon sky when it sits at the top of the image. It misses painted/hazy sky and sky behind windows (see INFO.md §5 for the comparison against EoMT/skyseg/MoGe-2 — EoMT was better there but costs 1.3 GB; the user chose MoGe-3).
- **Verticals bow per view.** MoGe bends elongated verticals along the ray and no cross-view fusion can fix it (all views share the centre). The snapped normal rows in `stages/fuse/normals.py` are the lever (bend 1.53 % → 0.81 % on GT). They are **vertical-direction only** (v3, user decision 2026-09-15): the horizontal rows copied MoGe's noisy wall azimuth into the depth as stripes. Do not turn them into all-surface normals — it curves floors and stairs.
- **The model never bakes a sky shell.** `OrbOutput.distance` is `inf` wherever there is no geometry (`~mask`); `sky_mask` says which of those are sky, the rest are holes. The shell is a consumer choice: `save()` / `export_pointcloud()` / `export_to_colmap()` take `sky_shell` (multiplier of the 0.999-quantile of geometry, default 3.0, `None` = no shell) and `io.sky_radius` / `io.with_sky` are the helpers. Geometry beyond 30× the far quantile is treated as sky by `mark_sky`; never clamp valid geometry.
- **LSMR stops on `test1 <= rtol`** (`normr / normb`), as scipy does. Using the documented `t1` stops 5× too early.
- **Float64 is 1/64 rate on consumer GPUs.** Row operations run in float32; only the 42×42 alignment solve is float64.
- **Memory fallbacks must be adaptive, never a fixed cost.** Anything chunked for small cards (MoGe batch size, normal row bands) sizes itself from free VRAM at run time and runs in one shot on large GPUs. A constant chunk size that slows an H100 to fit an 8 GB laptop is a bug.
- **Keep the ViewSet off the GPU after fusion** on 8 GB cards: the 8K output maps need the headroom.
- `Panorama.parse` insists on `W == 2H`. `torch.from_numpy` on PIL arrays needs a writable copy.
- **Downscale the panorama with bilinear, not area.** MoGe-3 loses accuracy on the anti-aliased image (GT aligned AbsRel 4.01 → 3.76 %, bend 1.58 → 1.25 % on 6 scenes). The pipeline is otherwise bit-deterministic run to run.

## Commands

```bash
uv sync --dev
uv run ruff check . && uv run basedpyright && uv run pytest
uv run python examples/simple.py data/panos/china.png data/results/china
uv run python evals/helpers/bench_panos.py --tag FINAL        # all panos, default config → data/out, data/results
uv run python evals/helpers/bench_panos.py --tag v1_2k --max-size 2048 --fusion-size 1024
uv run python -m evals.helpers.panoinfinigen --tag FINAL        # GT metrics on the 24 PanoInfinigen scenes
uv run python evals/helpers/straightness.py china inca cozy white --configs FINAL v1_2k
uv run python evals/helpers/viewer_manifest.py
uv run python scripts/sort_imports.py --check
```
