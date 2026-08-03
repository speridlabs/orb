import numpy as np
import cv2
import torch
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from typing import Optional


# Field resolution: the correction is a low-frequency gauge error, so it is solved on a coarse
# ERP grid and upsampled. Solving at panorama resolution fits texture, not pose.
_HC, _WC = 256, 512

# Weights and smoothing measured over 20 scenes (2026-07-30): the rectification improves 15 and
# damages 0. Walls dominate the floor by 50x because a floor plane is nearly parallel to the rays
# that see it, so it constrains the gauge weakly; the identity term only keeps unconstrained cells
# finite. LAM is deliberately low: over-smoothing spreads a local wall correction over the whole
# panorama and the scene comes out rotated instead of squared.
_LAM = 0.03
_W_FLOOR, _W_WALL, _W_FAR, _W_ID = 0.1, 5.0, 0.05, 1e-3
_G_CLAMP = 1.0

_FLOOR_NY, _WALL_NY = 0.75, 0.5
_FLOOR_TUKEY_C = 2.5
_RANSAC_K, _MAX_PLANES, _SAMPLE = 512, 48, 400_000
_EPS_REL = 0.02
_FAR_PCT = 97.0

# Refusal gates. A scene without a readable floor gets no correction at all: the camera height is
# what fixes the gauge, and guessing it is how a rectifier damages a world instead of squaring it.
_GATE_H0 = 3.0
_GATE_FLOOR_FRAC = 0.25
_GATE_FLOOR_PX = 20000


def _geom(H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """(H,W,3) ray directions and cos(latitude), in the same ERP convention as distance_to_points."""
    pitch = ((np.arange(H) + 0.5) / H - 0.5) * np.pi
    yaw = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    sp_, cp = np.sin(pitch)[:, None].astype(np.float32), np.cos(pitch)[:, None].astype(np.float32)
    sy, cy = np.sin(yaw)[None, :].astype(np.float32), np.cos(yaw)[None, :].astype(np.float32)
    dirs = np.stack([np.broadcast_to(sy * cp, (H, W)),
                     np.broadcast_to(sp_, (H, W)),
                     np.broadcast_to(cy * cp, (H, W))], -1)
    return dirs, np.broadcast_to(cp, (H, W)).copy()


def _grid_normals(points: np.ndarray) -> np.ndarray:
    dr = np.gradient(points, axis=0)
    dc = (np.roll(points, -1, 1) - np.roll(points, 1, 1)) * 0.5
    n = np.cross(dr, dc)
    return n / np.maximum(np.linalg.norm(n, axis=-1), 1e-12)[..., None]


def _tukey_constant(x: np.ndarray, w: np.ndarray, iters: int = 30) -> tuple[float, np.ndarray]:
    """Robust constant fit; returns (mode, per-sample weights in [0,1])."""
    c = np.average(x, weights=w)
    wt = np.ones_like(x)
    for _ in range(iters):
        r = x - c
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        t = np.clip(r / (_FLOOR_TUKEY_C * s), -1, 1)
        wt = (1 - t ** 2) ** 2
        c = np.average(x, weights=np.maximum(w * wt, 1e-12))
    return float(c), wt


def _floor_constraint(depth: np.ndarray, dirs: np.ndarray, cos_lat: np.ndarray, valid: np.ndarray,
                      normal_y: np.ndarray) -> tuple[Optional[dict], dict]:
    """Target log-gain that puts every floor pixel at one constant height below the camera."""
    elev = (dirs * depth[..., None])[..., 1]        # +Y is down, so floor pixels have elev > 0
    dir_y = dirs[..., 1]

    steep = valid & (dir_y > np.sin(np.deg2rad(50)))
    h0 = float(np.median(elev[steep])) if steep.sum() > 100 else np.nan
    band = valid & (dir_y > np.sin(np.deg2rad(8)))
    band = band & (elev > 0.4 * h0) & (elev < 2.5 * h0)
    floor = band & (normal_y > _FLOOR_NY)
    floor_frac = float(floor.sum()) / max(float(band.sum()), 1.0)

    stats = {"camera_height": round(h0, 3), "floor_frac_of_band": round(floor_frac, 3),
             "floor_px": int(floor.sum())}
    if not (h0 < _GATE_H0) or floor_frac < _GATE_FLOOR_FRAC or floor.sum() < _GATE_FLOOR_PX:
        return None, stats

    # Furniture tops sit inside the height band with a plausible gain, so a binary gate keeps them
    # and levels the world onto a bed. The Tukey weights leave them at ~0 instead.
    log_h, weights = _tukey_constant(np.log(elev[floor]), cos_lat[floor])
    target = log_h - np.log(np.maximum(elev, 1e-9))      # only read inside `mask`, where elev > 0
    px_weight = np.zeros(depth.shape, np.float32)
    px_weight[floor] = weights
    mask = floor & (np.abs(target) <= _G_CLAMP) & (px_weight > 0.05)
    stats["floor_kept_frac"] = round(float(mask.sum()) / max(float(floor.sum()), 1.0), 3)
    return {"mask": mask, "target": target, "px_weight": px_weight}, stats


def _wall_constraint(depth: np.ndarray, dirs: np.ndarray, valid: np.ndarray, normals: np.ndarray,
                     device: str, verbose: bool) -> tuple[dict, int]:
    """Target log-gain that puts each planar wall core back on its own vertical plane."""
    H, W = depth.shape
    normal_y = np.abs(normals[..., 1])
    points = dirs * depth[..., None]
    target = np.zeros((H, W), np.float32)
    weight = np.zeros((H, W), np.float32)

    wallish = valid & (normal_y < _WALL_NY) & (np.abs(dirs[..., 1]) < np.sin(np.deg2rad(65)))
    if wallish.sum() < 2000:
        return {"mask": weight > 0, "target": target}, 0

    pool_all = torch.as_tensor(points[wallish], device=device)
    eps = _EPS_REL * float(torch.as_tensor(depth[valid]).median())
    gen = torch.Generator(device="cpu").manual_seed(3)
    take = torch.randint(0, pool_all.shape[0], (min(_SAMPLE, pool_all.shape[0]),), generator=gen)
    sub = pool_all[take.to(device)]
    remaining = torch.ones(sub.shape[0], dtype=torch.bool, device=device)

    points_t = torch.as_tensor(points.reshape(-1, 3), device=device)
    dirs_t = torch.as_tensor(dirs.reshape(-1, 3), device=device)
    depth_t = torch.as_tensor(depth.reshape(-1), device=device)
    eligible = torch.as_tensor((valid & (normal_y < 0.6)).reshape(-1), device=device)
    assigned = torch.zeros(H * W, dtype=torch.bool, device=device)

    n_planes = 0
    for _ in range(_MAX_PLANES):
        pool = sub[remaining]
        if pool.shape[0] < 2000:
            break
        tri = pool[torch.randint(0, pool.shape[0], (_RANSAC_K, 3), generator=gen).to(device)]
        nrm = torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1)
        nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        dist = (pool @ nrm.T - (nrm * tri[:, 0]).sum(-1).view(1, -1)).abs()
        best = int(dist.le(eps).sum(0).argmax())
        inliers = dist[:, best] <= eps
        if float(inliers.float().mean()) < 0.004:
            break

        pts = pool[inliers]
        centred = pts - pts.mean(0)
        _, evec = torch.linalg.eigh((centred.T @ centred) / pts.shape[0])
        plane_n = evec[:, 0]
        remaining[torch.nonzero(remaining, as_tuple=True)[0][inliers]] = False
        if float(plane_n[1].abs()) > _WALL_NY:
            continue

        vertical_n = torch.stack([plane_n[0], torch.zeros((), device=device), plane_n[2]])
        vertical_n = vertical_n / vertical_n.norm().clamp(min=1e-12)
        offset = torch.median(pts @ vertical_n)
        denom = dirs_t @ vertical_n
        corrected = offset / denom
        gain = torch.log(corrected.clamp(min=1e-9)) - torch.log(depth_t.clamp(min=1e-9))
        member = eligible & (~assigned) & (((points_t @ plane_n) - float(plane_n @ pts.mean(0))).abs() <= eps)
        good = member & (denom.abs() > 0.2) & (corrected > 1e-6) & (gain.abs() <= _G_CLAMP)
        if int(good.sum()) < 400:
            continue

        good_np = good.cpu().numpy().reshape(H, W)
        # A real wall is one large connected region whose grid normals agree with the plane. A
        # RANSAC pseudo-plane sliced through clutter is speckle with random normals, and accepting
        # one drags unrelated geometry onto an invented surface.
        _, labels = cv2.connectedComponents(good_np.astype(np.uint8), connectivity=8)
        sizes = np.bincount(labels.ravel())[1:]
        coherence = float(sizes.max()) / max(float(good_np.sum()), 1.0)
        agreement = float(np.mean(np.abs(normals[good_np] @ plane_n.cpu().numpy()) > 0.8))
        if coherence < 0.4 or agreement < 0.5:
            continue

        assigned |= good
        target[good_np] = gain[good].cpu().numpy()
        weight[good_np] = 1.0
        n_planes += 1
        if verbose:
            tilt = float(np.degrees(np.arcsin(min(float(plane_n[1].abs()), 1.0))))
            print(f"        wall plane tilt={tilt:.2f}° px={int(good.sum()):,} coher={coherence:.2f}")

    return {"mask": weight > 0, "target": target}, n_planes


def _solve_field(channels: list, cos_lat: np.ndarray, H: int, W: int) -> tuple[np.ndarray, float]:
    """Screened-Poisson log-gain field on the coarse grid. Returns (field, clamped fraction)."""
    px_per_cell = (H / _HC) * (W / _WC)
    rows = (np.arange(H) * _HC // H)[:, None]
    cols = (np.arange(W) * _WC // W)[None, :]
    cell = np.broadcast_to(rows * _WC + cols, (H, W))

    data_w = np.zeros(_HC * _WC)
    data_g = np.zeros(_HC * _WC)
    for mask, target, channel_w, px_weight in channels:
        w = (cos_lat * channel_w)[mask]
        if px_weight is not None:
            w = w * px_weight[mask]
        np.add.at(data_w, cell[mask], w)
        np.add.at(data_g, cell[mask], w * target[mask])
    data_w /= px_per_cell
    data_g /= px_per_cell
    observed = np.where(data_w > 0, data_g / np.maximum(data_w, 1e-12), 0.0)

    # Smoothness is scaled by 1/cos(lat) along azimuth: ERP cells shrink toward the poles, so a
    # constant weight would over-couple them and pull the poles into the field.
    cos_cell = np.clip(np.cos(((np.arange(_HC) + 0.5) / _HC - 0.5) * np.pi), 0.15, 1.0)
    a, b, w = [], [], []
    for i in range(_HC):
        a.append(i * _WC + np.arange(_WC))
        b.append(i * _WC + (np.arange(_WC) + 1) % _WC)
        w.append(np.full(_WC, _LAM / cos_cell[i]))
    for i in range(_HC - 1):
        a.append(i * _WC + np.arange(_WC))
        b.append((i + 1) * _WC + np.arange(_WC))
        w.append(np.full(_WC, _LAM * 0.5 * (cos_cell[i] + cos_cell[i + 1])))
    a, b, w = map(np.concatenate, (a, b, w))

    diag = data_w + _W_ID
    np.add.at(diag, a, w)
    np.add.at(diag, b, w)
    n = _HC * _WC
    A = sp.csr_matrix((np.concatenate([-w, -w, diag]),
                       (np.concatenate([a, b, np.arange(n)]),
                        np.concatenate([b, a, np.arange(n)]))), shape=(n, n))
    field = spsolve(A, data_w * observed).reshape(_HC, _WC)

    constrained = data_w.reshape(_HC, _WC) > 0
    clamped = float(np.mean(np.abs(field[constrained]) >= _G_CLAMP * 0.98)) if constrained.any() else 0.0
    return np.clip(field, -_G_CLAMP, _G_CLAMP), clamped


def _upsample_wrap(field: np.ndarray, H: int, W: int) -> np.ndarray:
    fy = (np.arange(H) + 0.5) / H * _HC - 0.5
    fx = (np.arange(W) + 0.5) / W * _WC - 0.5
    y0 = np.clip(np.floor(fy).astype(int), 0, _HC - 1)
    y1 = np.clip(y0 + 1, 0, _HC - 1)
    ty = np.clip(fy - y0, 0, 1)[:, None]
    x0 = np.floor(fx).astype(int) % _WC
    x1 = (x0 + 1) % _WC
    tx = (fx - np.floor(fx))[None, :]
    return (field[y0][:, x0] * (1 - ty) * (1 - tx) + field[y0][:, x1] * (1 - ty) * tx +
            field[y1][:, x0] * ty * (1 - tx) + field[y1][:, x1] * ty * tx)


def solve_rectification_field(panorama_depth: np.ndarray, verbose: bool = False,
                              device: Optional[str] = None) -> tuple[Optional[np.ndarray], dict]:
    """Solve the log-gain field that squares a panorama's geometry.

    A single-panorama reconstruction is metrically plausible but not square: the same depth map is
    consistent with a range of gauges, and the estimator picks one in which floors slope and walls
    lean. The correction is a smooth field g(elevation, azimuth) applied along each ray, so it
    changes distances and leaves every direction — and therefore every camera and every colour —
    untouched. Two observations fix the gauge: floor pixels are all at one height below the camera,
    and the pixels of a planar wall lie on one vertical plane.

    Args:
        panorama_depth: (H,W) ERP distance map, same convention as distance_to_points.
        verbose: Print the accepted wall planes and the resulting field.
        device: Torch device for the plane search. Defaults to cuda when available.

    Returns:
        (field, stats). The field is (H,W) float32 log-gain, to be applied as depth * exp(field),
        or None when the scene is refused — see the refusal gates. stats always carries what was
        measured, plus 'verdict'.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    depth = np.asarray(panorama_depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    H, W = depth.shape

    # The gauge observations are scale-free, so the solve runs on median-normalised depth and the
    # resulting gain applies unchanged to the original.
    valid = np.isfinite(depth) & (depth > 0)
    scale = float(np.median(depth[valid]))
    depth = depth / scale
    valid = np.isfinite(depth) & (depth > 0.02)

    dirs, cos_lat = _geom(H, W)
    normals = _grid_normals(dirs * depth[..., None])

    floor, stats = _floor_constraint(depth, dirs, cos_lat, valid, np.abs(normals[..., 1]))
    if floor is None:
        stats["verdict"] = "refused"
        return None, stats

    wall, n_planes = _wall_constraint(depth, dirs, valid, normals, device, verbose)
    far = valid & (depth > np.percentile(depth[valid], _FAR_PCT))
    stats["wall_planes"] = n_planes

    coarse, clamped = _solve_field(
        [(floor["mask"], floor["target"], _W_FLOOR, floor["px_weight"]),
         (wall["mask"], wall["target"], _W_WALL, None),
         (far, np.zeros((H, W), np.float32), _W_FAR, None)], cos_lat, H, W)
    field = _upsample_wrap(coarse, H, W).astype(np.float32)

    stats.update({"verdict": "rectified", "clamped_frac": round(clamped, 3),
                  "max_abs_gain": round(float(np.abs(coarse).max()), 3),
                  "median_abs_gain": round(float(np.median(np.abs(field))), 4)})
    return field, stats


def rectify_panorama_depth(panorama_depth: np.ndarray, verbose: bool = False,
                           device: Optional[str] = None) -> tuple[np.ndarray, dict]:
    """Square a panorama's geometry, or return it untouched when the scene is refused.

    Args:
        panorama_depth: (H,W) ERP distance map.
        verbose: Print progress.
        device: Torch device for the plane search.

    Returns:
        (depth, stats) — corrected distances in the input's own units, and the solve's stats.
    """
    field, stats = solve_rectification_field(panorama_depth, verbose=verbose, device=device)
    if field is None:
        if verbose:
            print(f"    - Rectification refused ({stats})")
        return np.asarray(panorama_depth, dtype=np.float32), stats
    if verbose:
        print(f"    - Rectified: {stats['wall_planes']} wall planes, "
              f"median |gain|={stats['median_abs_gain']:.4f}, clamped={stats['clamped_frac']:.1%}")
    return (np.asarray(panorama_depth, dtype=np.float32) * np.exp(field)).astype(np.float32), stats
