# PanoInfinigen Panorama-Depth Comparison

All values below were measured on the same 24 indoor PanoInfinigen scenes on one RunPod H100 SXM 80 GB. Percent columns are arithmetic means of the 24 per-scene values in `results.json`.

| Model | Metric AbsRel % | Metric delta1 % | Median AbsRel % | Median delta1 % | Log AbsRel % | Log delta1 % | Affine-disp AbsRel % | Affine-disp delta1 % | Excluded % | s/scene | Peak VRAM GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orb` | 11.880 | 85.552 | 3.154 | 98.466 | 3.154 | 98.466 | - | - | 0.0067 | 4.462 | 24.016 |
| `orb_4k` | 12.914 | 83.424 | 3.263 | 98.429 | 3.263 | 98.429 | - | - | 0.0067 | 4.144 | 24.155 |
| `pager_metric` | 4.577 | 99.540 | 0.903 | 99.522 | 0.903 | 99.522 | - | - | 0.0067 | 0.641 | 11.514 |
| `pager_scale_invariant` | 40.755 | 3.471 | 0.903 | 99.522 | 0.903 | 99.522 | - | - | 0.0067 | 0.641 | 11.514 |
| `da2` | 72.549 | 0.019 | 5.222 | 98.992 | 5.222 | 98.992 | - | - | 0.0067 | 0.302 | 3.150 |
| `dap` | 19.548 | 67.291 | 4.209 | 97.557 | 4.209 | 97.557 | - | - | 0.0067 | 0.246 | 3.990 |
| `da360_vitl` | 99.734 | 0.010 | 11.007 | 98.603 | 11.007 | 98.603 | 4.213 | 98.422 | 0.0067 | 0.328 | 4.130 |
| `depth_anywhere` | 71.580 | 0.577 | 33.534 | 86.300 | 33.534 | 86.300 | 38.059 | 85.863 | 0.0067 | 0.240 | 0.554 |
| `unik3d_vitl` | 20.263 | 67.209 | 9.445 | 91.466 | 9.445 | 91.466 | - | - | 0.0067 | 0.193 | 3.618 |

## Protocol

- Scenes: `000`, `012`, `017`, `019`, `022`, `029`, `030`, `034`, `040`, `043`, `044`, `048`, `050`, `055`, `061`, `063`, `065`, `067`, `070`, `072`, `076`, `079`, `080`, `085`.
- RGB was resized from the source ERP to 2560x1280 with OpenCV `INTER_AREA`. Models with a fixed native shape received a further area resize to that shape. Their output was resized to 2560x1280 with `INTER_NEAREST`.
- GT radial distance was loaded from each `depth.npy`, converted to float32, and resized to 2560x1280 with `INTER_NEAREST`.
- Base GT validity was finite and `0.3 m < GT < 70 m`. A pixel was scored only when the prediction was finite and positive and was not in the union of Orb's default `sky_mask` and the evaluated model's own invalid/sky mask. `Excluded %` is the image fraction removed by this union; `valid_fraction` is also stored per scene.
- AbsRel is `mean(abs(pred - GT) / GT)`. Delta1 is the fraction for which `max(pred / GT, GT / pred) < 1.25`; equality is excluded.
- Metric uses the radial map without alignment. Median alignment uses `s = median(GT / pred)` per scene. Log alignment uses `s = exp(median(log(GT) - log(pred)))` per scene. Both aligned maps are scored with the same AbsRel and delta1 definitions.
- DA360 and Depth Anywhere additionally use an ordinary least-squares affine fit `GT_disparity = a * predicted_disparity + b`; positive fitted disparity is inverted and scored as radial distance. Fit coefficients and per-scene metrics are in `results.json`.
- Timings are warm per-scene model paths after one discarded call on scene `000`; output file writes are excluded. Peak VRAM is `torch.cuda.max_memory_allocated()` after the discarded warm-up. PaGeR's two rows share one forward pass and therefore share timing and peak memory.
- Contact sheets use the GT 2nd and 98th depth percentiles as the common color limits for every panel in that scene. Scale/affine-invariant model panels are median-scale aligned for visibility. Each 2x4 sheet shows GT and one panel per successful model family; `orb_4k` and PaGeR's scale-invariant output appear as labeled insets in their family panels.

## Model Setups

- **Orb**: local snapshot at `aadb9dfdd0f2bdd882a600abdc26e0bb3267afa8`; Python 3.12, torch 2.11.0+cu130, `/workspace/orb/.venv`. Input was 2560x1280. `orb` used `max_size=2048, fusion_size=1024`; `orb_4k` used `4096, 2048`. `out.distance` is metric radial distance. The existing local worktree had unrelated I/O/export edits, but no model or stage file was changed for this evaluation.
- **PaGeR**: `prs-eth/PaGeR@99188f256a5220c37ed6aacb25804ac1dca1589a`; `prs-eth/PaGeR` unified Hugging Face checkpoint; Python 3.10, torch 2.14.0+cu130, isolated `.venv`. PaGeR converted the 2560x1280 ERP to six 504px faces. Its official postprocess exponentiated log z-depth, converted face z-depth to Euclidean distance, and stitched radial ERP distance. The metric row applied the forced indoor scale head; the scale-invariant row omitted that scale head. PaGeR's predicted sky was unioned into the exclusion mask.
- **DA2**: `EnVision-Research/DA-2@d659838585f2bc9967c7e9367af573795271dbbb`; `haodongli/DA-2`; Python 3.12, torch 2.5.0+cu124, isolated `.venv`. The 2560x1280 input was internally reduced to the official 580k-620k pixel range. Output is scale-invariant radial ERP distance. cuDNN SDPA was disabled after its graph planner found no H100 execution plan; CUDA SDPA ran the same model weights.
- **DAP**: `Insta360-Research-Team/DAP@595492dba4eabf741aaa549f87c767facb82275b`; `Insta360-Research/DAP-weights/model.pth`; Python 3.12, torch 2.7.1+cu128, isolated `.venv`. Input was the configured 1024x512. The released output is radial depth normalized by the repository's 100 m training maximum, so it was multiplied by 100 to obtain metres, resized nearest, and unioned with DAP's predicted invalid mask.
- **DA360**: `Insta360-Research-Team/DA360@93dd3fc32e8e8751ac1e4b26ff1a575adfc55661`; Google Drive `DA360_large.pth`; Python 3.10, torch 2.1.1+cu118, isolated `.venv`. Input was the checkpoint's 1036x518 shape. Scale-invariant disparity was guarded at nonpositive values, inverted to radial distance, and resized nearest.
- **Depth Anywhere**: `albert100121/Depth-Anywhere@ce119c27a147573597fcaddabd2779767c3822cf`; released `UniFuse_st3d.pth`; Python 3.8, torch 2.3.0+cu121, isolated `.venv`. The Structured3D checkpoint was selected from the paper's released zero-shot configurations rather than by this target GT. Input was 1024x512. The network's `pred_depth` field is treated by its official `Affine_Inv_Evaluator` as disparity; it was resized nearest, guarded at nonpositive values, and inverted to radial distance. The full requirements failed while building unused PyTorch3D, so only UniFuse inference dependencies were installed and the repository's own `py360converter.py` was copied unchanged into this evaluation directory.
- **UniK3D**: `lpiccinelli-eth/UniK3D@29f7862f3c3ee79c53ef0153dfc901ce511df575`; `lpiccinelli/unik3d-vitl`; Python 3.11, torch 2.11.0+cu128, isolated `.venv`. The 2560x1280 input used a `Spherical` camera with half-FOVs pi and pi/2 at resolution level 9. Radial distance is the norm of the metric point map. Its advertised nearest mode passed `align_corners` to `interpolate` and crashed, so the pod clone was patched to omit `align_corners` only for nearest modes.

## Failed Runs

- **MoGe-2 panorama**: `microsoft/MoGe@74fbce054ebed49800de42d0ad0e83495065719a`, `Ruicheng/moge-2-vitl-normal`, Python 3.12, torch 2.11.0+cu130. The pinned `infer_panorama.py` hardcodes the v1 class; changing only that import to v2 loaded and inferred successfully. Its official SciPy panorama fusion took 177 seconds for the discarded warm-up and 930 seconds for the first timed scene at the protocol resolution. Completing 24 scenes at that rate would cross the six-hour pod guard, so the process was stopped and the two partial maps were not included.
- **MoGe-3 panorama**: the same pinned panorama script does not support `Ruicheng/moge-3-vitl`: it hardcodes `moge.model.v1.MoGeModel` and has no v3/refinement option. No result is reported.

## Artifacts And Cost

- Machine-readable metrics: `evals/competitors/results.json`.
- Float32 2560x1280 radial maps: `data/competitors/<model>/<id>.npy`. Disparity and invalid-mask sidecars are retained where used.
- Contact sheets: `data/competitors/sheets/<id>.jpg`.
- Run log: `evals/competitors/LOG.md`.
- RunPod pod: `tccn373e4lvc0l`, H100 SXM 80 GB, $3.49/hour.
- Total pod time: 1.218 hours (1:13:05, from 10:04:21 to 11:17:26 UTC). Total cost: approximately $4.25.
