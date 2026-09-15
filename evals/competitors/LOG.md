# Competitor Evaluation Log

## 2026-09-14

- 12:03 CEST: Started common-protocol evaluation for 24 PanoInfinigen indoor scenes: `000`, `012`, `017`, `019`, `022`, `029`, `030`, `034`, `040`, `043`, `044`, `048`, `050`, `055`, `061`, `063`, `065`, `067`, `070`, `072`, `076`, `079`, `080`, `085`.
- 12:03 CEST: Baseline `runpodctl pod list` recorded. Existing pod IDs, which must not be touched: `1d0rvrmm34qqto`, `v174idtw9pm3od`, `epfrx3js1fjw1t`, `avg2k8b1evxs64`, `8qkqgr6z80e3d3`, `gewqpeilt99hp6`.
- 12:03 CEST: Local worktree already contained unrelated modifications under `orb/`, `tests/`, and `examples/`; this evaluation will not edit or revert them.
- 12:04 CEST: Created dedicated pod `tccn373e4lvc0l` (`orb-competitors`), H100 SXM 80 GB, at $3.49/hour. RunPod creation timestamp: 2026-09-14 10:04:21 UTC.
- 12:13 CEST: Completed `orb` and `orb_4k`, 24 maps each. Each configuration discarded a scene-000 warm-up before recording per-scene wall times and peak allocated VRAM.
- 12:18 CEST: Completed UniK3D ViT-L, 24 maps. Its advertised `nearest` interpolation crashes because `_postprocess` always passes `align_corners`; patched that call on the pod to omit `align_corners` for nearest modes.
- 12:23 CEST: Completed PaGeR unified checkpoint, 24 metric maps and 24 scale-invariant maps from the same forward pass. Forced the indoor scale head for this indoor-only benchmark.
- 12:29 CEST: Completed DA2, 24 maps. Disabled cuDNN SDPA after torch 2.5/cu124 returned `No execution plans support the graph` on H100; CUDA SDPA then ran successfully.
- 12:31 CEST: Completed DAP, 24 maps. Used its fixed 1024x512 input and converted the released normalized radial output to metres with the repository's documented 100 m dataset normalization.
- 12:33 CEST: Completed DA360 ViT-L, 24 disparity-derived radial maps at its native 1036x518 size.
- 12:39 CEST: Completed an initial Depth Anywhere pass with the default CLI checkpoint, then replaced it with the stronger released UniFuse Structured3D checkpoint selected from the paper's zero-shot table, 24 maps. Installed only inference dependencies because the full requirements failed building unused PyTorch3D; copied the official `py360converter` utility into this evaluation directory.
- 12:40 CEST: Started pinned MoGe panorama v2 run using the official script adapted from its hardcoded v1 import; the protocol patch changes only the final resize to nearest and adds timing/NPY output.
- 13:00 CEST: Stopped only the MoGe-2 benchmark process after its first timed scene took 930 seconds in the official SciPy panorama fusion (warm-up was 177 seconds). At that throughput 24 scenes would cross the six-hour pod guard. No partial MoGe maps are included. MoGe-3 is recorded as unsupported because the pinned panorama script hardcodes `moge.model.v1.MoGeModel`; loading a v3 checkpoint is not an official supported path.
- 13:17 CEST: Final artifacts were rsynced locally. Deleted pod `tccn373e4lvc0l`; `runpodctl pod list` confirmed it absent. Total rental interval was 1:13:05 (1.218 hours), approximately $4.25 at $3.49/hour. No other pod was stopped or deleted.
