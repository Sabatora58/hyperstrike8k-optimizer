# -*- coding: utf-8 -*-
"""
DualShock 4 (CUH-ZCT2) 背面シェル — 3Dスキャンを計測基準にした外面・合わせ目の再構築

入力: 背面シェル単体の3Dスキャン STL（実寸 mm、内外面を含むもの）
処理:
  1. 主軸で姿勢を揃える（X=左右, Y=上端が0, Z=背面が負）
  2. 背面側の多方向からの可視判定で「外面」の計測点だけを抽出
     （内部のボス・リブ・ツメは除外。外面の端 = 合わせ目の立体曲線）
  3. 外面点を肉厚の半分だけ内側へ寄せた中立面をつくり、左右対称に平均化
  4. 中立面から一定距離の等値面 = 均一肉厚のシェルとしてメッシュ化
出力: 外面と合わせ目だけを持つ均一肉厚シェル（内部形状は未作成）

スキャンデータ自体はこのリポジトリに含めません。各自で入手して --scan に渡してください。

  python rebuild_from_scan.py --scan BackShell.stl --out output_scan
"""
import argparse
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
import trimesh


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def align(v, n):
    """主軸合わせ。X=左右, Y=上（グリップが -Y）, Z=背面が負。"""
    c = v.mean(0)
    _, _, vt = np.linalg.svd(v[::20] - c, full_matrices=False)
    R = vt.copy()
    p = (v - c) @ R.T
    if ((p[::20, 1] - np.median(p[::20, 1])) ** 3).mean() > 0:      # グリップ側の裾が長い → -Y へ
        R[1] *= -1
    p = (v - c) @ R.T
    if np.median(p[::20, 2]) > (p[:, 2].min() + p[:, 2].max()) / 2:  # 点が密な背面壁を -Z 側へ
        R[2] *= -1
    if np.linalg.det(R) < 0:
        R[0] *= -1
    p = (v - c) @ R.T
    q = n @ R.T
    p[:, 0] -= (p[:, 0].min() + p[:, 0].max()) / 2
    p[:, 1] -= p[:, 1].max()
    return p, q


def view_dirs(max_tilt_deg=60.0, rings=(20.0, 40.0, 60.0), n_az=16):
    """背面側（-Z）から見る方向群。戻り値は「視点へ向かう単位ベクトル」。"""
    d = [np.array([0.0, 0.0, -1.0])]
    for tilt in rings:
        if tilt > max_tilt_deg + 1e-6:
            continue
        t = np.radians(tilt)
        for k in range(n_az):
            a = 2 * np.pi * (k + 0.5 * (tilt // 20 % 2)) / n_az
            d.append(np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)]))
    return np.array(d)


def classify_outer(p, n, dirs, px=0.35, tol=0.45):
    """Zバッファ法の可視判定。背面側のどれかの方向から見える点を外面とする。"""
    vis = np.zeros(len(p), bool)
    for v in dirs:
        # 視線直交基底
        a = np.cross(v, [0.0, 1.0, 0.0])
        if np.linalg.norm(a) < 1e-3:
            a = np.array([1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(v, a)
        u, w, depth = p @ a, p @ b, -(p @ v)          # depth 小さいほど視点に近い
        iu = ((u - u.min()) / px).astype(np.int32) + 2
        iw = ((w - w.min()) / px).astype(np.int32) + 2
        buf = np.full((iu.max() + 3, iw.max() + 3), np.inf, np.float32)
        np.minimum.at(buf, (iu, iw), depth.astype(np.float32))
        buf = ndimage.minimum_filter(buf, size=3)
        facing = (n @ v) > 0.25
        vis |= facing & (depth <= buf[iu, iw] + tol)
    return vis


def measure_wall(p, n, outer, sample=30000, seed=0):
    """外面点から法線の逆向きに、最寄りの内面までの距離（肉厚）の分布を測る。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.nonzero(outer)[0], size=min(sample, int(outer.sum())), replace=False)
    inner = np.nonzero(~outer)[0]
    tree = cKDTree(p[inner])
    th = []
    for i, nb in zip(idx, tree.query_ball_point(p[idx] - n[idx] * 1.8, r=2.2)):
        if not nb:
            continue
        q = p[inner[nb]] - p[i]
        along = -(q @ n[i])
        lat = np.linalg.norm(q + np.outer(along, n[i]), axis=1)
        ok = (lat < 0.35) & (along > 0.5) & ((n[inner[nb]] @ n[i]) < -0.6)
        if ok.any():
            th.append(along[ok].min())
    return np.array(th)


def keep_main_cluster(p, vox=0.8):
    """外面点のうち、最大連結成分に属するものだけ残す（穴越しに見えた内部点の除去）。"""
    lo = p.min(0)
    ijk = ((p - lo) / vox).astype(np.int32) + 1
    g = np.zeros(ijk.max(0) + 2, bool)
    g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    lab, k = ndimage.label(g, structure=np.ones((3, 3, 3)))
    sizes = ndimage.sum(g, lab, range(1, k + 1))
    return lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]] == (1 + int(np.argmax(sizes)))


def open_point_set(p, r=1.8, keep_frac=0.72, grow=0.8, ref=400000, seed=0):
    """点群のオープニング（細い突起の除去）。幅 ~r 未満のポスト/ツメ片を落とし、縁の位置は保つ。"""
    rng = np.random.default_rng(seed)
    sub = p[rng.choice(len(p), size=min(ref, len(p)), replace=False)]
    cnt = cKDTree(sub).query_ball_point(p, r, workers=-1, return_length=True)
    full = np.percentile(cnt, 60)                       # 面の内側での標準的な近傍数
    core = cnt >= keep_frac * full
    d, _ = cKDTree(p[core]).query(p, workers=-1, distance_upper_bound=grow)
    return np.isfinite(d)


def build_shell(mid, wall, res, smooth_mm=0.35):
    """中立面の点群 mid から一定距離 wall/2 の等値面をメッシュ化（左右対称に平均）。"""
    half = wall / 2
    band = half + 3 * res + 2 * smooth_mm
    lo = mid.min(0) - band - 2 * res
    lo[0] = -(np.abs(mid[:, 0]).max() + band + 2 * res)             # X は原点対称のグリッドに
    hi = mid.max(0) + band + 2 * res
    hi[0] = -lo[0]
    shape = np.ceil((hi - lo) / res).astype(int) + 1
    shape[0] += (shape[0] + 1) % 2                                   # X を奇数にして中心を格子点に
    lo[0] = -(shape[0] - 1) / 2 * res
    log(f"grid {tuple(shape)} = {np.prod(shape) / 1e6:.1f}M voxels @ {res} mm")

    occ = np.zeros(shape, bool)
    ijk = np.rint((mid - lo) / res).astype(np.int32)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    occ |= occ[::-1]
    near = ndimage.distance_transform_edt(~occ) * res <= band
    D = np.full(shape, band, np.float32)
    bi = np.nonzero(near)
    pts = lo + np.stack(bi, 1) * res
    tree = cKDTree(mid)
    d1, _ = tree.query(pts, workers=-1, distance_upper_bound=band * 1.5)
    pts[:, 0] *= -1
    d2, _ = tree.query(pts, workers=-1, distance_upper_bound=band * 1.5)
    D[bi] = np.minimum(0.5 * (np.minimum(d1, band) + np.minimum(d2, band)), band)
    del pts, d1, d2, near, occ
    D = ndimage.gaussian_filter(D, smooth_mm / res)
    log("distance field done")
    v, f, _, _ = measure.marching_cubes(D, level=half, spacing=(res, res, res))
    m = trimesh.Trimesh(v + lo, f, process=True)
    if m.volume < 0:
        m.invert()
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="背面シェルのスキャン STL")
    ap.add_argument("--out", default="output_scan")
    ap.add_argument("--res", type=float, default=0.3)
    ap.add_argument("--wall", type=float, default=0.0, help="肉厚 mm（0 = スキャンから計測した中央値）")
    ap.add_argument("--samples", type=int, default=6000000, help="スキャン表面の計測点数")
    ap.add_argument("--max-tilt", type=float, default=60.0, help="可視判定に使う視線の最大傾き（度）")
    ap.add_argument("--simplify-tol", type=float, default=0.02, help="メッシュ間引きの許容誤差 mm")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    m = trimesh.load(args.scan, force="mesh", process=False)
    m.merge_vertices()
    log(f"scan: {len(m.faces):,} tris, {len(m.vertices):,} verts, extents {m.extents.round(2)}")
    el = m.edges_unique_length
    log(f"edge length median {np.median(el):.2f}  p99 {np.percentile(el, 99):.2f}  max {el.max():.2f} mm")
    # 頂点は平坦部で疎なので、面積に比例した一様サンプル点を計測点にする
    pts, fid = trimesh.sample.sample_surface(m, args.samples, seed=0)
    p, n = align(np.asarray(pts, float), np.asarray(m.face_normals[fid], float))
    log(f"aligned bounds {p.min(0).round(2)} .. {p.max(0).round(2)}")

    outer = classify_outer(p, n, view_dirs(args.max_tilt))
    log(f"outer candidates {outer.sum():,} / {len(p):,}")
    th = measure_wall(p, n, outer)
    wall = args.wall or float(np.median(th))
    log(f"wall thickness: n={len(th)} median {np.median(th):.2f}  p10 {np.percentile(th, 10):.2f}  "
        f"p90 {np.percentile(th, 90):.2f} mm -> using {wall:.2f}")

    po, no = p[outer], n[outer]
    keep = keep_main_cluster(po)
    po, no = po[keep], no[keep]
    keep = open_point_set(po)
    po, no = po[keep], no[keep]
    keep = keep_main_cluster(po)
    po, no = po[keep], no[keep]
    log(f"outer points after cluster/opening filter {len(po):,}")
    mid = po - no * (wall / 2)

    shell = build_shell(mid, wall, args.res)
    parts = shell.split(only_watertight=False)
    if len(parts) > 1:
        parts = sorted(parts, key=lambda q: len(q.faces), reverse=True)
        log(f"dropping {len(parts) - 1} small fragments")
        shell = parts[0]
    import manifold3d as m3d
    man = m3d.Manifold(m3d.Mesh(vert_properties=np.ascontiguousarray(shell.vertices, np.float32),
                                tri_verts=np.ascontiguousarray(shell.faces, np.uint32)))
    if man.status() != m3d.Error.NoError:
        raise RuntimeError(f"manifold: {man.status()}")
    man = man.simplify(args.simplify_tol)                 # 多様体性を保ったまま間引き
    mm = man.to_mesh()
    shell = trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=True)
    log(f"shell: {len(shell.faces):,} tris watertight={shell.is_watertight} "
        f"extents {shell.extents.round(2)} volume {shell.volume / 1000:.1f} cm^3")
    out = os.path.join(args.out, "ds4_cuh-zct2_back_shell_scanfit.stl")
    shell.export(out)
    log(f"wrote {out}")

    # 検証: 再構築した外面とスキャン外面の距離
    rng = np.random.default_rng(1)
    s = po[rng.choice(len(po), 60000, replace=False)]
    _, d, _ = trimesh.proximity.closest_point(shell, s[:8000])
    log(f"scan-outer -> model surface distance: median {np.median(d):.3f}  p95 {np.percentile(d, 95):.3f}  "
        f"max {d.max():.3f} mm")


if __name__ == "__main__":
    main()
