"""Held-out acceptance gate for the panorama rectification: does the correction generalise, or does
it only satisfy what it was told?

Measuring the rectification by how flat the floor came out is circular — the floor is one of the
two quantities the field optimises, so it improves by construction and proves nothing. A judge
based on vertical lines is independent but silent in organic scenes (12 lines per pose in one, 3 in
another), so it cannot decide the question in general.

This splits the panorama into contiguous blocks in a checkerboard, solves the field with the
constraints of one half only, and then measures the floor in the OTHER half, which never entered
the system. There the correction comes from smoothness and from neighbouring cells rather than from
a fitted datum: if the held-out floor also straightens, the correction generalises. Both folds are
run and the verdict is their mean.

Blocks are contiguous rather than per-pixel because the solve aggregates into coarse cells and
smooths: a fine partition leaks through the neighbourhood and the test would pass every time.
"""

import numpy as np
from typing import Optional

from orb.colmap.rectify import FIELD_GRID, extract_gauge_constraints, solve_gauge_field
from orb.utils.distance import distance_to_points, grid_normals


BLOCK = 16              # coarse cells per side of a held-out block
UP = np.array([0.0, 1.0, 0.0])
TILT_EPS = 0.05         # deg; below this a fold is noise, not a change


def _folds(H: int, W: int, block: int) -> np.ndarray:
    hc, wc = FIELD_GRID
    rows = (np.arange(H) * hc // H)[:, None] // block
    cols = (np.arange(W) * wc // W)[None, :] // block
    return ((rows + cols) % 2).astype(bool)


def _floor_plane(depth: np.ndarray, unit_dirs: np.ndarray, select: np.ndarray) -> Optional[dict]:
    """Tilt of the floor's own plane against the rig axis, and how flat it is.

    Near-nadir and strongly floor-facing on purpose: a wide band swallows furniture tops and then
    reports a tilt that belongs to a table.
    """
    points = unit_dirs * depth[..., None]
    normals = grid_normals(points)
    mask = (select & np.isfinite(depth) & (depth > 0.02)
            & (unit_dirs[..., 1] > np.sin(np.deg2rad(50))) & (np.abs(normals[..., 1]) > 0.9))
    if mask.sum() < 2000:
        return None

    pts = points[mask][::7]
    centred = pts - np.median(pts, 0)
    radius = np.linalg.norm(centred, axis=1)
    centred = centred[radius < np.percentile(radius, 85)]
    normal = np.linalg.svd(centred, full_matrices=False)[2][-1]
    normal = normal / np.linalg.norm(normal)
    normal *= 1 if normal[1] > 0 else -1

    height = points[mask][..., 1]
    p10, p50, p90 = np.percentile(height, [10, 50, 90])
    return {"tilt": float(np.degrees(np.arccos(abs(np.clip(normal @ UP, -1, 1))))),
            "spread": float((p90 - p10) / max(p50, 1e-9)), "px": int(mask.sum())}


def _wall_plumb(depth: np.ndarray, unit_dirs: np.ndarray, select: np.ndarray) -> Optional[float]:
    """Lean of the held-out walls, as the null direction of their normals against the rig axis.

    This is the channel the solve weights 50x above the floor, so it is the one most able to look
    good by construction; measuring it where it had no say is what closes that hole.
    """
    if select.sum() < 2000:
        return None
    normals = grid_normals(unit_dirs * depth[..., None])[select][::5]
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    axis = np.linalg.eigh(normals.T @ normals)[1][:, 0]
    axis = axis / np.linalg.norm(axis)
    axis *= 1 if axis[1] > 0 else -1
    return float(np.degrees(np.arccos(abs(np.clip(axis @ UP, -1, 1)))))


def run_heldout_gate(panorama_depth: np.ndarray, block: int = BLOCK, verbose: bool = True,
                     device: Optional[str] = None) -> dict:
    """Cross-validate the rectification of one panorama.

    Args:
        panorama_depth: (H,W) ERP distance map.
        block: Coarse cells per side of each held-out block.
        verbose: Print the two folds and the verdict.
        device: Torch device for the plane search.

    Returns:
        Dict with the extraction stats, one entry per fold, and 'verdict' in
        {'generalises', 'neutral', 'damages', 'refused'}.
    """
    depth = np.asarray(panorama_depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    H, W = depth.shape

    # Median-normalised, because every threshold below is a fraction of the scene's own scale. A
    # panorama whose distances happen to be small numbers would otherwise lose its floor to the
    # validity floor, and the gate would report "no floor to judge" on a scene that has one.
    valid = np.isfinite(depth) & (depth > 0)
    depth = depth / float(np.median(depth[valid]))

    constraints, stats = extract_gauge_constraints(depth, verbose=False, device=device)
    if constraints is None:
        if verbose:
            print(f"  refused at extraction: {stats}")
        return {"stats": stats, "verdict": "refused"}

    unit_dirs = distance_to_points(np.ones((H, W), np.float32))
    wall_mask = constraints["wall"]["mask"]
    checker = _folds(H, W, block)
    result = {"stats": stats, "folds": {}}

    for name, keep in (("A->B", checker), ("B->A", ~checker)):
        test = ~keep
        field, _ = solve_gauge_field(constraints, keep=keep)
        corrected = depth * np.exp(field)
        before = _floor_plane(depth, unit_dirs, test)
        after = _floor_plane(corrected, unit_dirs, test)
        if before is None or after is None:
            result["folds"][name] = None
            if verbose:
                print(f"  {name}: not enough held-out floor to judge")
            continue

        walls = wall_mask & test
        plumb_before, plumb_after = (_wall_plumb(depth, unit_dirs, walls),
                                     _wall_plumb(corrected, unit_dirs, walls))
        result["folds"][name] = {
            "before": before, "after": after,
            "d_tilt": after["tilt"] - before["tilt"],
            "d_spread": after["spread"] - before["spread"],
            "plumb_before": plumb_before, "plumb_after": plumb_after,
            "d_plumb": (plumb_after - plumb_before) if plumb_before is not None else None,
            "field_p99_heldout": float(np.percentile(np.abs(field[test]), 99))}
        if verbose:
            wall = (f" | wall {plumb_before:5.2f} -> {plumb_after:5.2f}"
                    if plumb_before is not None else " | wall: no px")
            print(f"  {name}  floor {before['tilt']:5.2f} -> {after['tilt']:5.2f}° "
                  f"({after['tilt'] - before['tilt']:+.2f}) | flatness {before['spread']:.4f} -> "
                  f"{after['spread']:.4f}{wall}")

    folds = [f for f in result["folds"].values() if f]
    if not folds:
        result["verdict"] = "refused"
        return result

    d_tilt = float(np.mean([f["d_tilt"] for f in folds]))
    d_spread = float(np.mean([f["d_spread"] for f in folds]))
    result["d_tilt_mean"] = d_tilt
    result["d_spread_mean"] = d_spread
    result["verdict"] = ("generalises" if d_tilt < -TILT_EPS and d_spread <= 0
                         else "neutral" if d_tilt < TILT_EPS else "damages")
    if verbose:
        print(f"  -> {result['verdict'].upper()}  (mean: tilt {d_tilt:+.2f}°, "
              f"flatness {d_spread:+.4f})")
    return result
