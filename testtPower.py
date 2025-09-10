# -*- coding: utf-8 -*-
"""
3D Weighted Power Diagram from (x,y,z,grain_id).npy — fixed & streamlined

- Full 3D fitting (no z-slab). One center per grain (min_points, min_layers filters).
- Centers are robust (default 'medoid'); choose mean/median/medoid via param.
- Fit weights w in normalized [0,1]^3; keep the training box as train_box.
- Check only when needed:
  * Actual layer slice scatter (s=7.0, edgecolors='none', alpha=0.99), no centers.
  * Generated slice (exact 2D Laguerre polygons from 3D weights), no centers.
  * Generated 3D Power diagram preview as voxel-labeled point cloud (fast).

Requirements: numpy, matplotlib, scipy
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.spatial import ConvexHull
from collections import defaultdict

# =========================
# I/O
# =========================
def load_xyz_gid(npy_path):
    arr = np.load(npy_path)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("(N,4) [x,y,z,grain_id] expected.")
    xyz = arr[:, :3].astype(float)
    gid = arr[:, 3].astype(np.int64)
    m = gid >= 1
    if not np.any(m):
        raise ValueError("No grain_id >= 1 rows.")
    return xyz[m], gid[m]

# =========================
# z-layer inference & indexing
# =========================
def infer_z_step(zvals):
    z = np.unique(np.sort(np.asarray(zvals, float)))
    if len(z) < 2:
        return 1.0
    d = np.diff(z)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else 1.0

def index_layers_by_step(zvals, step, z0=None):
    z = np.asarray(zvals, float)
    zmin = float(z.min())
    if z0 is not None:
        base = float(np.round((z0 - zmin)/step) * step + zmin)
    else:
        base = zmin
    idx = np.rint((z - base)/step).astype(np.int64)
    layer_z = {int(k): float(z[idx==k].mean()) for k in np.unique(idx)}
    return idx, base, layer_z

# =========================
# robust center utils
# =========================
def center_medoid(pts, batch=200_000):
    c = pts.mean(axis=0)
    best_i, best_v = -1, np.inf
    n = len(pts)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        chunk = pts[s:e]
        d2 = np.einsum('ij,ij->i', chunk - c, chunk - c, optimize=True)
        j = int(np.argmin(d2)); v = float(d2[j])
        if v < best_v: best_v, best_i = v, s + j
    return pts[best_i]


def center_median(pts):
    return np.median(pts, axis=0)

def center_mean(pts):
    return pts.mean(axis=0)

# =========================
# 3D grain summarize / filters
# =========================
def summarize_grains_3d(
    xyz, gid,
    min_points=30, min_layers=2,
    center_method="medoid"  # "medoid" | "median" | "mean"
):
    """
    Keep grains with:
      - at least min_points
      - at least min_layers distinct z-layers (per-grain quantization)
    Return list of dicts: gid, pts(N,3), center(3,), count, nz_layers, hull_vol (or None)
    """
    out = []
    by_gid = defaultdict(list)
    for i, g in enumerate(gid):
        by_gid[int(g)].append(i)

    for g, idxs in by_gid.items():
        pts = xyz[np.asarray(idxs, int)]
        if len(pts) < int(min_points):
            continue

        # per-grain layer count (quantize by per-grain median z-step/5)
        z = pts[:, 2]
        z_sorted = np.unique(np.sort(z))
        if len(z_sorted) >= 2:
            diffs = np.diff(z_sorted)
            diffs = diffs[diffs > 0]
            zstep = np.median(diffs) if len(diffs) else (z_sorted[-1] - z_sorted[0] + 1.0)
            q = zstep/5.0 if zstep > 0 else 1e-6
        else:
            q = 1e-6
        zq = np.round(z / q)
        n_layers = int(np.unique(zq).size)
        if n_layers < int(min_layers):
            continue

        if center_method == "mean":
            center = center_mean(pts)
        elif center_method == "median":
            center = center_median(pts)
        else:
            center = center_medoid(pts)

        hull_vol = None
        if len(pts) >= 4:
            try:
                hull_vol = float(ConvexHull(pts).volume)
            except Exception:
                hull_vol = None

        out.append(dict(
            gid=int(g),
            pts=pts,
            center=center.astype(float),
            count=int(len(pts)),
            nz_layers=n_layers,
            hull_vol=hull_vol
        ))
    return out

# =========================
# 2D power diagram (exact slice polygons)
# =========================
def clip_poly_with_halfplane(poly, a, b, c):
    if len(poly) == 0:
        return poly
    out=[]; S=poly[-1]; Sd=a*S[0]+b*S[1]-c
    for E in poly:
        Ed=a*E[0]+b*E[1]-c
        if Ed <= 0:
            if Sd > 0:
                t=Sd/(Sd-Ed+1e-15); out.append(S + t*(E-S))
            out.append(E)
        else:
            if Sd <= 0:
                t=Sd/(Sd-Ed+1e-15); out.append(S + t*(E-S))
        S, Sd = E, Ed
    return np.array(out, float)

def power_cell_polygon(i, seeds_xy, w, box):
    (xmin,xmax),(ymin,ymax) = box
    poly = np.array([[xmin,ymin],[xmax,ymin],[xmax,ymax],[xmin,ymax]], float)
    si = seeds_xy[i]; si2 = si.dot(si)
    for j in range(len(seeds_xy)):
        if j == i: continue
        sj = seeds_xy[j]; sj2 = sj.dot(sj)
        # Fixed Laguerre halfplane (no direction flipping!)
        a = 2.0*(sj[0]-si[0])
        b = 2.0*(sj[1]-si[1])
        c = (sj2 - si2) + (w[j]-w[i])
        poly = clip_poly_with_halfplane(poly, a, b, c)
        if len(poly) < 3:
            return np.empty((0,2), float)
    return poly

def power_diagram(seeds_xy, w, box):
    return [power_cell_polygon(i, seeds_xy, w, box) for i in range(len(seeds_xy))]

def polygon_area(poly):
    if len(poly) < 3: return 0.0
    x, y = poly[:,0], poly[:,1]
    return 0.5*np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

# =========================
# 3D voxelized power volumes (normalized box)
# =========================
def estimate_power_volumes_grid(seeds, w, grid=(64,64,64), chunk=8, seed_block_mb=256):
    """
    seeds,w: in [0,1]^3 (normalized). Returns approx volumes for each seed (sum≈1).
    Memory-safe: z-chunks + seed-blocks.
    """
    seeds = np.asarray(seeds, float); w = np.asarray(w, float)
    M = len(seeds)
    nx, ny, nz = map(int, grid)
    xs = np.linspace(0.0, 1.0, nx, endpoint=False) + 0.5/nx
    ys = np.linspace(0.0, 1.0, ny, endpoint=False) + 0.5/ny
    zs = np.linspace(0.0, 1.0, nz, endpoint=False) + 0.5/nz
    vvox = (1.0/nx)*(1.0/ny)*(1.0/nz)

    vols = np.zeros(M, float)
    sx, sy, sz = seeds[:,0], seeds[:,1], seeds[:,2]; sw = w
    bytes_budget = int(seed_block_mb * 1024**2)  # ~256MB

    for k0 in range(0, nz, chunk):
        k1 = min(k0+chunk, nz); K = k1-k0
        Z = zs[k0:k1][:,None,None]; Y = ys[None,:,None]; X = xs[None,None,:]

        best_val = np.full((K, ny, nx), np.inf, dtype=float)
        best_idx = np.zeros((K, ny, nx), dtype=np.int32)

        Mb = max(1, min(M, int(bytes_budget // (8 * K * ny * nx)) ))
        m0 = 0
        while m0 < M:
            m1 = min(m0+Mb, M)
            DX = X - sx[m0:m1][:,None,None,None]
            DY = Y - sy[m0:m1][:,None,None,None]
            DZ = Z - sz[m0:m1][:,None,None,None]
            D2 = DX*DX + DY*DY + DZ*DZ - sw[m0:m1][:,None,None,None]
            D2 = np.moveaxis(D2, 0, -1)  # (K,ny,nx,Mb)

            cur_min = np.min(D2, axis=-1)
            cur_arg = np.argmin(D2, axis=-1).astype(np.int32)
            cur_winner = (cur_arg + m0).astype(np.int32)

            mask = cur_min < best_val
            best_val[mask] = cur_min[mask]
            best_idx[mask] = cur_winner[mask]
            m0 = m1

        mi, ma = int(best_idx.min()), int(best_idx.max())
        assert mi >= 0 and ma < M, f"winner idx out of range [{mi},{ma}] vs M={M}"

        bc = np.bincount(best_idx.reshape(-1), minlength=M)
        vols += bc.astype(float) * vvox

    return vols  # sum≈1 (unit cube)

def _fit_once_grid(seeds_xyz, T_raw, w_init=None, grid=(64,64,64),
                   eta0=1.0, clamp=6.0, iters=250, verbose=True):
    """
    한 해상도(grid)에서만 w를 적합. 반환: dict(w, A, max_rel, box)
    - seeds_xyz: (M,3) 물리 좌표
    - T_raw: 목표 부피(양수), 합은 내부에서 정규화
    """
    seeds_xyz = np.asarray(seeds_xyz, float)
    T = np.asarray(T_raw, float)
    T = T / (T.sum() + 1e-15)

    mins = seeds_xyz.min(axis=0)
    span = np.maximum(seeds_xyz.max(axis=0) - mins, 1e-12)
    seeds_n = (seeds_xyz - mins) / span
    WMAX = float(clamp)

    # 해상도 진단
    Nvox = int(np.prod(grid))
    Tmin = float(T.min())
    exp_vox = Nvox * Tmin
    if verbose:
        print(f"[grid {grid}] min target frac={Tmin:.3e} → expected vox≈{exp_vox:.1f}")
        if exp_vox < 8:
            print("  ⚠️ 너무 작음 — grid를 올리거나 더 작은 그레인은 필터링 고려")

    # 초기값
    if w_init is None:
        mu, sig = float(T.mean()), float(T.std() + 1e-12)
        z = (T - mu) / sig
        w = 0.8 * 3.0 * z
        w -= w.mean()
    else:
        w = np.array(w_init, float)
        w -= w.mean()
        w = np.clip(w, -WMAX, WMAX)

    # 초깃값 평가
    A = estimate_power_volumes_grid(seeds_n, w, grid=grid)
    r = T - A
    best_rel = float(np.max(np.abs(r) / (T + 1e-12)))
    if verbose:
        print(f"  [iter 000] max_rel = {best_rel*100:.2f}%")
    eta = float(eta0)

    for it in range(1, iters + 1):
        # A_i < T_i → w_i ↑ (부피 키움)
        w_try = w + eta * r
        w_try -= w_try.mean()
        w_try = np.clip(w_try, -WMAX, WMAX)

        A_try = estimate_power_volumes_grid(seeds_n, w_try, grid=grid)
        r_try = T - A_try
        rel_try = float(np.max(np.abs(r_try) / (T + 1e-12)))

        if rel_try < best_rel - 1e-6:
            w, A, r = w_try, A_try, r_try
            best_rel = rel_try
            eta = min(eta * 1.12, 2.0)
            if verbose and (it % 20 == 0 or it == 1):
                print(f"  [iter {it:03d}] max_rel = {best_rel*100:.2f}%  (eta={eta:.3f})")
        else:
            eta *= 0.55
            if verbose:
                print(f"  [iter {it:03d}] no improvement → eta = {eta:.3f}")
            if eta < 1e-4:
                break

    return dict(w=w, A=A, max_rel=best_rel, box=(mins, mins + span))


def fit_weights_3d_multires(seeds_xyz, target_vols,
                            grids=((32,32,32),(64,64,64),(96,96,96)),
                            iters=(160,220,300), eta0=1.0, clamp=6.0, verbose=True):
    """
    coarse→fine 다중 해상도 적합. 반환: dict(weights, centers, box, last_model_vols, target_vols, last_rel_err)
    """
    w = None
    last = None
    for lev, grid in enumerate(grids):
        it = iters[lev] if isinstance(iters, (list, tuple)) else int(iters)
        if verbose:
            print(f"\n== multires level {lev+1}/{len(grids)} : grid={grid}, iters={it}")
        last = _fit_once_grid(seeds_xyz, target_vols, w_init=w, grid=grid,
                              eta0=eta0, clamp=clamp, iters=it, verbose=verbose)
        w = last["w"]  # 다음 레벨 초기값

    return dict(
        weights=last["w"],
        centers=np.asarray(seeds_xyz, float),
        box=last["box"],                  # 학습에 쓴 train_box
        last_model_vols=last["A"],        # 마지막 레벨 부피(합≈1)
        target_vols=np.asarray(target_vols, float) / (np.sum(target_vols) + 1e-15),
        last_rel_err=float(last["max_rel"])
    )




# =========================
# 3D: weight fitting in normalized box
# =========================
def fit_weights_3d(seeds_xyz, target_vols, grid=(64,64,64), iters=800, eta0=1.0,
                   tol_rel=0.03, clamp=6.0, verbose=True):
    """
    seeds_xyz: physical coords (M,3) → normalized to [0,1]^3 inside
    target_vols: positive, normalized to sum=1
    """
    seeds_xyz = np.asarray(seeds_xyz, float)
    T_raw = np.asarray(target_vols, float)
    if np.any(T_raw <= 0):
        raise ValueError("target_vols must be positive.")

    mins = seeds_xyz.min(axis=0)
    span = np.maximum(seeds_xyz.max(axis=0)-mins, 1e-12)
    seeds_n = (seeds_xyz - mins)/span

    T = T_raw / (T_raw.sum() + 1e-15)

    # Resolution sanity
    Nvox = int(np.prod(grid)); Tmin = float(T.min())
    if verbose:
        print(f"[check] grid={grid}, total_vox={Nvox}, min target frac={Tmin:.3e}, "
              f"expected vox≈{Nvox*Tmin:.1f}")

    # init weights via z-score (diag^2≈3 scale)
    mu, sig = float(T.mean()), float(T.std() + 1e-12)
    z = (T - mu)/sig
    w = 0.8 * 3.0 * z
    w -= w.mean()
    WMAX = float(clamp)

    A = estimate_power_volumes_grid(seeds_n, w, grid=grid)
    r = T - A
    best_rel = float(np.max(np.abs(r)/(T+1e-12)))
    if verbose: print(f"[iter 000] max_rel = {best_rel*100:.2f}%")
    eta = float(eta0)

    for it in range(1, iters+1):
        # correct sign: if A_i<T_i → w_i↑ (cell grows)
        w_try = w + eta * r
        w_try -= w_try.mean()
        w_try = np.clip(w_try, -WMAX, WMAX)

        A_try = estimate_power_volumes_grid(seeds_n, w_try, grid=grid)
        r_try = T - A_try
        rel_try = float(np.max(np.abs(r_try)/(T+1e-12)))

        if rel_try < best_rel - 1e-6:
            w, A, r = w_try, A_try, r_try
            best_rel = rel_try
            eta = min(eta*1.1, 2.0)
            if verbose and (it % 10 == 0 or it == 1):
                print(f"[iter {it:03d}] max_rel = {best_rel*100:.2f}%  (eta={eta:.3f})")
            if best_rel <= tol_rel:
                break
        else:
            eta *= 0.6
            if verbose:
                print(f"[iter {it:03d}] no improvement → eta ↓ {eta:.3f}")
            if eta < 1e-4:
                break

    return dict(
        weights=w,                 # in normalized coords
        centers=seeds_xyz,         # physical coords
        box=(mins, mins+span),     # training box used for normalization
        last_rel_err=best_rel,     # max relative error
        last_model_vols=A,         # sum≈1
        target_vols=T              # sum=1
    )

# =========================
# (optional) center dedup by proximity — OFF by default
# =========================
def dedup_centers_keep_largest(centers, targets, gids, eps_abs):
    # keep largest target if centers are within eps_abs (absolute distance)
    from scipy.spatial import cKDTree
    C = np.asarray(centers, float); T = np.asarray(targets, float); G = np.asarray(gids, int)
    tree = cKDTree(C)
    keep = np.ones(len(C), bool)
    for i in np.argsort(-T):  # big to small
        if not keep[i]: continue
        neigh = tree.query_ball_point(C[i], r=float(eps_abs))
        for j in neigh:
            if j != i:
                keep[j] = False
    return C[keep], T[keep], G[keep], keep

def revive_dead_cells_after_fit(result, grid=(96,96,96), min_vox_frac=1e-5, max_revivals=3, seed=123):
    """
    모델 라벨링 결과에서 0-voxels 셀이 많을 때 일부 시드를 미세하게 흔들고(w jitter),
    필요하면 centers를 아주 소량(훈련박스 대각선의 0.1%) 랜덤 이동하여
    degenerate equality를 깨뜨린 뒤 w를 소폭 재조정합니다.
    """
    rng = np.random.default_rng(seed)
    centers = np.asarray(result["centers"], float).copy()
    w = np.asarray(result["weights"], float).copy()
    mins_t, maxs_t = map(np.asarray, result.get("train_box", result["box"]))
    span_t = np.maximum(maxs_t - mins_t, 1e-12)
    diag = float(np.linalg.norm(span_t))
    eps_c = 1e-3 * diag  # 아주 작은 위치 미동
    eps_w = 1e-3         # 아주 작은 weight 미동

    def label_counts(centers_, w_):
        tmp = dict(result)
        tmp["centers"] = centers_
        tmp["weights"] = w_
        labels, *_ = label_power_grid_3d(tmp, grid=grid)
        M = centers_.shape[0]
        cnt = np.bincount(labels.reshape(-1), minlength=M).astype(np.int64)
        return cnt, labels

    cnt, labels = label_counts(centers, w)
    total = labels.size
    dead = np.where(cnt == 0)[0]
    if dead.size == 0:
        return result  # 이미 양호

    revivals = 0
    while dead.size > 0 and revivals < int(max_revivals):
        # (1) 죽은 시드만 아주 소량 이동 + w 흔들기
        jitter_c = (rng.random((dead.size, 3)) - 0.5) * 2.0 * eps_c
        centers[dead] += jitter_c
        w[dead] += (rng.random(dead.size) - 0.5) * 2.0 * eps_w
        w -= w.mean()

        # (2) 라벨 다시 계산
        cnt, labels = label_counts(centers, w)
        dead = np.where(cnt == 0)[0]
        revivals += 1

    # 갱신
    new = dict(result)
    new["centers"] = centers
    new["weights"] = w
    return new

# =========================
# Driver: full 3D fit
# =========================
def run_power3d(
    npy_path,
    min_points=30, min_layers=2,
    target_mode="count",    # or "hull_volume"
    center_method="medoid", # "medoid" | "median" | "mean"
    dedup_eps_frac=0.0,     # 0=off; else fraction of training box diagonal
    grid=(64,64,64), iters=800, eta0=1.0, tol_rel=0.03, clamp=6.0,
    verbose=True
):
    xyz, gid = load_xyz_gid(npy_path)
    grains = summarize_grains_3d(
        xyz, gid,
        min_points=min_points, min_layers=min_layers,
        center_method=center_method
    )
    if len(grains) < 2:
        raise RuntimeError("Not enough valid grains after filtering.")

    centers = np.vstack([g["center"] for g in grains])
    if target_mode == "hull_volume":
        vols = np.array([g["hull_vol"] if g["hull_vol"] is not None else g["count"] for g in grains], float)
    else:
        vols = np.array([g["count"] for g in grains], float)
    gids = np.array([g["gid"] for g in grains], int)

    # training fit
    fit = fit_weights_3d_multires( 
            centers, vols,
            grids=((32,32,32),(64,64,64),(96,96,96)),
            iters=(160,220,300),
            eta0=1.0, clamp=6.0, verbose=verbose
        )


    # attach ids; and keep both boxes distinct
    fit["grain_ids"] = gids
    fit["train_box"] = fit["box"]  # box used for normalization (don't overwrite!)
    # a convenient display box built from filtered points (optional)
    pts_all = np.vstack([g["pts"] for g in grains])
    fit["display_box"] = (pts_all.min(axis=0), pts_all.max(axis=0))
    fit["target_mode"] = str(target_mode)
    fit["n_grains"] = int(len(grains))

    # optional: dedup after fit? (usually unnecessary; default off)
    if dedup_eps_frac and dedup_eps_frac > 0:
        mins_t, maxs_t = fit["train_box"]
        diag = float(np.linalg.norm(np.asarray(maxs_t) - np.asarray(mins_t)))
        eps_abs = float(dedup_eps_frac) * (diag if diag > 0 else 1.0)
        C, T, G, keep = dedup_centers_keep_largest(centers, vols, gids, eps_abs)
        if len(C) < len(centers):
            if verbose:
                print(f"[dedup] kept {len(C)}/{len(centers)} centers (eps_abs={eps_abs:.3e})")
            # re-fit with reduced seeds
            fit = fit_weights_3d(C, T, grid=grid, iters=iters, eta0=eta0,
                                 tol_rel=tol_rel, clamp=clamp, verbose=verbose)
            fit["grain_ids"] = G
            fit["train_box"] = fit["box"]
            fit["display_box"] = (pts_all.min(axis=0), pts_all.max(axis=0))
            fit["target_mode"] = str(target_mode)
            fit["n_grains"] = int(len(G))
    # --- after fit: try to revive dead cells for stable 3D view
    fit = revive_dead_cells_after_fit(fit, grid=(96,96,96), min_vox_frac=1e-5, max_revivals=3, seed=123)

    return fit

# =========================
# Slice visualization (check only)
# =========================
def plot_raw_slice(npy_path, z0_hint=None, layer_index=None, s=7.0):
    """
    Show actual data scatter at a single layer. No centers.
    """
    xyz, gid = load_xyz_gid(npy_path)
    step = infer_z_step(xyz[:,2])
    idx, base, layer_z = index_layers_by_step(xyz[:,2], step, z0=z0_hint)

    if layer_index is None:
        if z0_hint is not None:
            li = min(layer_z.keys(), key=lambda k: abs(layer_z[k] - z0_hint))
        else:
            counts = [(k, int(np.sum(idx==k))) for k in np.unique(idx)]
            li = max(counts, key=lambda t: t[1])[0]
    else:
        li = int(layer_index)
        if li not in layer_z:
            raise ValueError(f"Layer idx {li} not found.")

    z_sel = layer_z[li]
    m = (idx == li)
    xy = xyz[m, :2]; gid_layer = gid[m]
    gids_unique = np.unique(gid_layer)

    rng = np.random.default_rng()
    cmap = ListedColormap(rng.random((len(gids_unique),3))*0.5 + 0.25)
    gid2i = {g:i for i,g in enumerate(gids_unique)}
    cidx = np.vectorize(gid2i.get)(gid_layer)

    fig, ax = plt.subplots(figsize=(8.6, 8), constrained_layout=True)
    ax.scatter(xy[:,0], xy[:,1], c=cidx, cmap=cmap, s=s, edgecolors='none', alpha=0.99, rasterized=True)
    ax.set_aspect('equal', 'box')
    ax.set_title(f"[Actual] layer idx={li}, z≈{z_sel:.6f} (step≈{step:.6f})")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    plt.show()
    return dict(layer_idx=li, z_sel=z_sel, step=step)

def render_generated_slice_polygons(result, z_phys=None, z_frac=None, face_alpha=0.85, edge_lw=0.9):
    """
    Render exact 2D Laguerre polygons of the generated 3D Power diagram at z=const.
    No centers overlay. Uses train_box consistently.
    """
    centers_phys = np.asarray(result["centers"], float)
    w3d = np.asarray(result["weights"], float)
    mins_t, maxs_t = map(np.asarray, result.get("train_box", result["box"]))
    span_t = np.maximum(maxs_t - mins_t, 1e-12)
    seeds_n3 = (centers_phys - mins_t)/span_t

    if z_phys is not None:
        z_n = float((z_phys - mins_t[2]) / span_t[2])
    else:
        z_n = 0.5 if z_frac is None else float(z_frac)
    z_n = float(np.clip(z_n, 0.0, 1.0))

    seeds_2d = seeds_n3[:, :2].copy()
    w2d = w3d - (z_n - seeds_n3[:, 2])**2

    polys_n = power_diagram(seeds_2d, w2d, ((0.0,1.0),(0.0,1.0)))

    def inv2(p):
        if len(p) == 0: return p
        return np.column_stack([p[:,0]*span_t[0] + mins_t[0], p[:,1]*span_t[1] + mins_t[1]])
    polys = [inv2(p) for p in polys_n]

    rng = np.random.default_rng()
    cols = rng.random((len(polys), 3))*0.55 + 0.35

    # display limits: prefer display_box if present
    mins_disp, maxs_disp = map(np.asarray, result.get("display_box", (mins_t, maxs_t)))

    fig, ax = plt.subplots(figsize=(8.6, 8), constrained_layout=True)
    for i, p in enumerate(polys):
        if len(p) >= 3:
            ax.fill(p[:,0], p[:,1], color=cols[i], alpha=face_alpha, edgecolor='k', linewidth=edge_lw)
    ax.set_aspect('equal', 'box')
    ax.set_xlim(mins_disp[0], maxs_disp[0]); ax.set_ylim(mins_disp[1], maxs_disp[1])
    z_abs = mins_t[2] + z_n*span_t[2]
    ax.set_title(f"[Generated] exact power slice @ z≈{z_abs:.6f} (norm z={z_n:.3f})")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    plt.show()
    return dict(z_abs=z_abs)

# =========================
# 3D generated preview (voxel-labeled)
# =========================
def label_power_grid_3d(result, grid=(96,96,96), chunk=8, seed_block_mb=256):
    """
    3D Power diagram labels on [0,1]^3 grid. Uses train_box for normalization.
    Returns: (labels[nz,ny,nx], xs, ys, zs)  — xs,ys,zs are physical 1D axes.
    """
    centers_phys = np.asarray(result["centers"], float)
    w = np.asarray(result["weights"], float)

    # 정규화는 반드시 학습 박스(train_box) 기준
    mins_t, maxs_t = map(np.asarray, result.get("train_box", result["box"]))
    span_t = np.maximum(maxs_t - mins_t, 1e-12)
    seeds = (centers_phys - mins_t)/span_t
    M = len(seeds)

    nx, ny, nz = map(int, grid)
    xs_n = np.linspace(0.0, 1.0, nx, endpoint=False) + 0.5/nx
    ys_n = np.linspace(0.0, 1.0, ny, endpoint=False) + 0.5/ny
    zs_n = np.linspace(0.0, 1.0, nz, endpoint=False) + 0.5/nz

    # 물리 축(표시용): display_box가 있으면 그걸로, 없으면 train_box
    mins_disp, maxs_disp = map(np.asarray, result.get("display_box", (mins_t, maxs_t)))
    xs = xs_n*(maxs_disp[0]-mins_disp[0]) + mins_disp[0]
    ys = ys_n*(maxs_disp[1]-mins_disp[1]) + mins_disp[1]
    zs = zs_n*(maxs_disp[2]-mins_disp[2]) + mins_disp[2]

    labels = np.empty((nz, ny, nx), dtype=np.int32)

    sx, sy, sz = seeds[:,0], seeds[:,1], seeds[:,2]
    sw = w
    bytes_budget = int(seed_block_mb * 1024**2)  # ~256MB

    for k0 in range(0, nz, chunk):
        k1 = min(k0+chunk, nz); K = k1-k0
        Z = zs_n[k0:k1][:,None,None]
        Y = ys_n[None,:,None]
        X = xs_n[None,None,:]

        best_val = np.full((K, ny, nx), np.inf, dtype=float)
        best_idx = np.zeros((K, ny, nx), dtype=np.int32)

        Mb = max(1, min(M, int(bytes_budget // (8 * K * ny * nx))))
        m0 = 0
        while m0 < M:
            m1 = min(m0+Mb, M)
            DX = X - sx[m0:m1][:,None,None,None]
            DY = Y - sy[m0:m1][:,None,None,None]
            DZ = Z - sz[m0:m1][:,None,None,None]
            D2 = DX*DX + DY*DY + DZ*DZ - sw[m0:m1][:,None,None,None]
            D2 = np.moveaxis(D2, 0, -1)  # (K,ny,nx,Mb)

            cur_min = np.min(D2, axis=-1)
            cur_arg = np.argmin(D2, axis=-1).astype(np.int32)
            cur_winner = (cur_arg + m0).astype(np.int32)

            mask = cur_min < best_val
            best_val[mask] = cur_min[mask]
            best_idx[mask] = cur_winner[mask]
            m0 = m1

        labels[k0:k1] = best_idx

    return labels, xs, ys, zs


def show_generated_power3d(result, grid=(96,96,96), k=6, pick='auto',
                           subsample=0.25, max_points=200000, seed=42):
    """
    Generated 3D Power diagram preview as point cloud (voxel-labeled).
    - pick='auto': 실제 라벨에 나타난 셀 중에서 선택 (모델 부피 상위 k, 보조로 등간격 표본)
    - pick=list/ndarray of grain_ids: 해당 grain_id만 시각화 (없으면 자동 대체)
    """
    labels, xs, ys, zs = label_power_grid_3d(result, grid=grid)
    rng = np.random.default_rng(seed)

    ids_all = np.asarray(result.get("grain_ids",
                                    np.arange(len(result["centers"]), dtype=int)))
    M = ids_all.size

    # 실제 라벨로 나타난 승자 인덱스들(0..M-1)
    present_idx = np.unique(labels.reshape(-1))
    present_idx = present_idx[(present_idx >= 0) & (present_idx < M)]
    if present_idx.size == 0:
        # 완전 빈건 거의 없지만, 방어적으로 빈 플롯 출력
        from mpl_toolkits.mplot3d import Axes3D  # noqa
        fig = plt.figure(figsize=(8.4, 7.2))
        ax = fig.add_subplot(111, projection='3d')
        mins_disp, maxs_disp = map(np.asarray, result.get("display_box", result.get("train_box", result["box"])))
        ax.set_xlim(mins_disp[0], maxs_disp[0]); ax.set_ylim(mins_disp[1], maxs_disp[1]); ax.set_zlim(mins_disp[2], maxs_disp[2])
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_title(f"Generated 3D Power diagram (grid={grid}, grains=0)")
        plt.tight_layout(); plt.show()
        return

    # grain_id ↔ index 매핑
    id2idx = {int(g): i for i, g in enumerate(ids_all)}

    # 선택 집합 만들기
    if isinstance(pick, (list, tuple, np.ndarray)):
        pick_ids = np.asarray(pick, int)
        idx_sel = np.array([id2idx[g] for g in pick_ids if int(g) in id2idx], dtype=int)
        # 실제로 존재하는 셀만 남김
        idx_sel = np.intersect1d(idx_sel, present_idx, assume_unique=False)
        if idx_sel.size == 0:
            pick = 'auto'  # 전부 사망 → auto로 대체
    if pick == 'auto':
        # 모델 부피 상위 k 우선, 부족하면 present_idx에서 등간격 보충
        A = np.asarray(result.get("last_model_vols",
                                  np.zeros(M, float)))
        order = np.argsort(-A)
        order = order[np.isin(order, present_idx, assume_unique=False)]
        idx_sel = order[:k]
        if idx_sel.size < k:
            rest = present_idx[~np.isin(present_idx, idx_sel, assume_unique=False)]
            if rest.size > 0:
                step = max(1, rest.size // max(1, k - idx_sel.size))
                add = rest[::step][:max(0, k - idx_sel.size)]
                idx_sel = np.concatenate([idx_sel, add])
        if idx_sel.size == 0:
            idx_sel = present_idx[:min(k, present_idx.size)]

    # 최종 마스크
    keep = np.isin(labels, idx_sel)
    kz, ky, kx = np.where(keep)
    if kz.size == 0:
        # 방어적: present_idx에서 하나만 선택해서라도 찍기
        keep = (labels == present_idx[0])
        kz, ky, kx = np.where(keep)
        if kz.size == 0:
            print("⚠️ No voxels after selection. Try different grid or filters.")
            from mpl_toolkits.mplot3d import Axes3D  # noqa
            fig = plt.figure(figsize=(8.4, 7.2))
            ax = fig.add_subplot(111, projection='3d')
            mins_disp, maxs_disp = map(np.asarray, result.get("display_box", result.get("train_box", result["box"])))
            ax.set_xlim(mins_disp[0], maxs_disp[0]); ax.set_ylim(mins_disp[1], maxs_disp[1]); ax.set_zlim(mins_disp[2], maxs_disp[2])
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            ax.set_title(f"Generated 3D Power diagram (grid={grid}, grains=0)")
            plt.tight_layout(); plt.show()
            return

    # 서브샘플링
    if subsample < 1.0:
        take = max(1, int(kz.size * float(subsample)))
        sel = rng.choice(kz.size, size=take, replace=False)
        kz, ky, kx = kz[sel], ky[sel], kx[sel]

    x = xs[kx]; y = ys[ky]; z = zs[kz]
    l = labels[kz, ky, kx]

    if x.size > max_points:
        sel = rng.choice(x.size, size=max_points, replace=False)
        x, y, z, l = x[sel], y[sel], z[sel], l[sel]

    # 색상 부여
    cols = rng.random((idx_sel.size, 3))*0.6 + 0.2
    lab2col = {int(idx_sel[i]): cols[i] for i in range(idx_sel.size)}
    C = np.array([lab2col.get(int(li), [0.5,0.5,0.5]) for li in l], float)

    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(8.4, 7.2))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, s=1.5, c=C, depthshade=False, alpha=0.8)

    mins_disp, maxs_disp = map(np.asarray, result.get("display_box", result.get("train_box", result["box"])))
    ax.set_xlim(mins_disp[0], maxs_disp[0])
    ax.set_ylim(mins_disp[1], maxs_disp[1])
    ax.set_zlim(mins_disp[2], maxs_disp[2])
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.set_title(f"Generated 3D Power diagram (grid={grid}, shown={idx_sel.size})")
    plt.tight_layout(); plt.show()


# =========================
# Run example
# =========================
if __name__ == "__main__":
    from tkinter import Tk, filedialog
    Tk().withdraw()
    npy_path = filedialog.askopenfilename(
        title="Select (x,y,z,grain_id).npy",
        filetypes=[("NumPy files","*.npy"), ("All files","*.*")]
    )

    # ---- 1) Full 3D fit
    result = run_power3d(
        npy_path,
        min_points=30, min_layers=2,
        target_mode="count",           # or "hull_volume"
        center_method="medoid",        # "medoid" | "median" | "mean"
        dedup_eps_frac=0.0,            # keep 0.0 (off) unless you confirm near-identical centers
        grid=(64,64,64),
        iters=800, eta0=1.0, tol_rel=0.03, clamp=6.0,
        verbose=True
    )

    print("\n✅ Done.")
    print(f"- grains used: {result['n_grains']}")
    print(f"- last max_rel: {result['last_rel_err']*100:.2f}%")
    print("- weights (first 10):", np.round(result['weights'][:10], 4))

    # ---- 2) Check: actual vs generated slice at the same z (no centers)
    info = plot_raw_slice(npy_path, z0_hint=None, layer_index=None, s=7.0)  # densest layer
    render_generated_slice_polygons(result, z_phys=info['z_sel'])

    # ---- 3) 3D generated preview
    show_generated_power3d(result, grid=(96,96,96), k=6, subsample=0.25, max_points=150000, seed=42)


# ---- volume diagnostics ----
import numpy as np
import matplotlib.pyplot as plt

fit = result  # run_power3d(...) 반환 객체가 result라면 이 라인 유지

T = np.asarray(fit["target_vols"], float)      # sum ≈ 1
A = np.asarray(fit["last_model_vols"], float)  # sum ≈ 1 (마지막 그리드에서 추정)

with np.errstate(invalid='ignore'):
    corr = np.corrcoef(T, A)[0, 1]
print(f"[diag] corr(target, model) = {corr:.4f}")
print(f"[diag] min/med/max target: {T.min():.3e} / {np.median(T):.3e} / {T.max():.3e}")
print(f"[diag] min/med/max model : {A.min():.3e} / {np.median(A):.3e} / {A.max():.3e}")

# 상대오차 랭킹 (상위 10개)
rel_err = np.abs(T - A) / (T + 1e-15)
top = np.argsort(-rel_err)[:10]
print("\n[diag] worst 10 by relative error (gid, T, A, rel_err):")
gids = fit.get("grain_ids", np.arange(len(T)))
for i in top:
    print(int(gids[i]), f"{T[i]:.3e}", f"{A[i]:.3e}", f"{rel_err[i]*100:.2f}%")

# 로그-로그 산점도 (작은/큰 그레인 모두 보기 좋게)
mx = float(max(T.max(), A.max()))
plt.figure(figsize=(5.2, 5))
plt.scatter(T, A, s=6, alpha=0.6)
plt.plot([1e-6, mx], [1e-6, mx], 'k--', lw=1)  # y=x 기준선
plt.xscale('log'); plt.yscale('log')
plt.xlabel("target volume fraction (log)"); plt.ylabel("model volume fraction (log)")
plt.title(f"T vs A (corr={corr:.3f})")
plt.tight_layout(); plt.show()

# 마지막 레벨 그리드의 분해능 적정성(최소 목표가 차지할 예상 보셀 수)
final_grid = (96,96,96)  # 당신이 마지막에 쓴 그리드로 맞추세요
Nvox = int(np.prod(final_grid))
print(f"[diag] expected voxels for min target ≈ {Nvox * T.min():.1f}")
