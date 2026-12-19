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
  5. ネジ4か所: 位置を自動検出し、計測寸法（SCREW）で座・筒ボス・座ぐり・貫通穴を作成
出力: 外面・合わせ目・ネジボスを持つ均一肉厚シェル（ツメ・リブ等は未作成）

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


def find_small_holes(p, px=0.2, max_area=12.0, min_area=0.3):
    """Z 方向に貫通して見える小穴（ネジ穴）の中心 (x, y) を返す。"""
    x0, y0 = p[:, 0].min() - 2, p[:, 1].min() - 2
    H = np.zeros((int((p[:, 0].max() - x0) / px) + 9, int((p[:, 1].max() - y0) / px) + 9), bool)
    H[((p[:, 0] - x0) / px).astype(int), ((p[:, 1] - y0) / px).astype(int)] = True
    H = ndimage.binary_closing(H)
    lab, k = ndimage.label(ndimage.binary_fill_holes(H) & ~H)
    out = []
    for i in range(1, k + 1):
        area = (lab == i).sum() * px * px
        if min_area <= area <= max_area:
            cx, cy = ndimage.center_of_mass(lab == i)
            out.append((x0 + cx * px, y0 + cy * px))
    return out


def fit_boss_axis(p, n, c, iters=6):
    """穴中心 c=(x, y) 付近の筒ボスに円筒軸をフィット。戻り値: 単位軸ベクトル（+Z 向き）or None。

    円筒側面の法線は軸に直交するので、法線共分散の最小固有ベクトルが軸。
    軸と中心を交互に更新し、側面点の選別を現在の軸基準でやり直す。"""
    sel = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < 6.5
    q, nn = p[sel], n[sel]
    ax = np.array([0.0, 0.0, 1.0])
    c3 = np.array([c[0], c[1], 0.0])
    for _ in range(iters):
        rel = q - c3
        rad = rel - np.outer(rel @ ax, ax)
        r = np.linalg.norm(rad, axis=1)
        side = (np.abs(nn @ ax) < 0.25) & (r < 4.5) & (r > 0.6)
        if side.sum() < 1500:
            return None
        _, v = np.linalg.eigh(nn[side].T @ nn[side])
        ax = v[:, 0] * np.sign(v[2, 0])
        rel = q - c3
        rad = rel - np.outer(rel @ ax, ax)
        r = np.linalg.norm(rad, axis=1)
        bore = side & ((nn * rad).sum(1) < -0.5 * r) & (r < 2.2)       # 貫通穴・座ぐりの内向き面
        if bore.sum() > 50:
            est = q[bore] + nn[bore] * np.median(r[bore]) - c3
            c3 = c3 + (est - np.outer(est @ ax, ax)).mean(0)
    return ax, int(side.sum())


def screw_axis_tilt(p, n):
    """筒ボスの軸が Z と平行になる、X 軸まわりの傾き角 [rad]（左右対称を仮定し X 成分は無視）。"""
    fits = [f for f in (fit_boss_axis(p, n, c) for c in find_small_holes(p, max_area=4.5)) if f is not None]
    fits = sorted((f for f in fits if np.degrees(np.arccos(f[0][2])) < 30), key=lambda f: -f[1])[:2]
    if fits:                                    # 側面点が最も多い2か所 = 筒を持つ上側のボス
        for ax, cnt in fits:
            log(f"boss axis fit: tilt {np.degrees(np.arctan2(ax[1], ax[2])):.2f} deg, x-lean "
                f"{np.degrees(np.arcsin(ax[0])):+.2f} deg, {cnt} side points")
        return float(np.mean([np.arctan2(ax[1], ax[2]) for ax, _ in fits]))
    log("WARNING: screw axis not found; Z stays on the principal axis")
    return 0.0


# ネジ部の寸法（スキャンの円筒フィットによる計測値, mm）。*_from_outer は外面の座面からの高さ。
SCREW = {
    "recess_d": 4.4,            # ネジ頭の座ぐり径
    "bore_d": 2.1,              # 貫通穴径
    "pad_r": 4.4,               # ネジ周りの平坦部の半径
    "upper": {"seat_from_outer": 1.8, "floor_from_outer": 3.2,
              "tube_id": 5.2, "tube_od": 7.0, "tube_top_from_outer": 16.8},
    "lower": {"seat_from_outer": 1.3, "floor_from_outer": 2.5},   # 下側2本は筒なし（座のみ）
}


def screw_sites(p, n, outer):
    """ネジ穴の位置を検出して左右対称化。戻り値: [(x, y, 外面座面の z, 'upper'|'lower'), ...]"""
    holes = find_small_holes(p, max_area=4.5)        # ネジ穴のみ（USB 開口などを除外）
    sites = []
    for kind, ysel in (("upper", max), ("lower", min)):
        ypick = ysel(h[1] for h in holes)
        pair = [h for h in holes if abs(h[1] - ypick) < 3.0]
        ax = float(np.mean([abs(h[0]) for h in pair]))
        ay = float(np.mean([h[1] for h in pair]))
        zs = []
        for sx in (-ax, ax):
            r = np.hypot(p[:, 0] - sx, p[:, 1] - ay)
            # ネジ周りの平坦な座面（背面向きの面）の高さ
            zs.append(np.median(p[outer & (r > 2.6) & (r < 4.2) & (n[:, 2] < -0.9), 2]))
        zo = float(np.mean(zs))
        sites += [(-ax, ay, zo, kind), (ax, ay, zo, kind)]
    return sites


def add_screw_features(man, sites):
    """シェル（Manifold）にネジ座・筒ボスを足し、座ぐりと貫通穴を開け直す。"""
    import manifold3d as m3d

    def cyl(d, z0, z1, x, y, seg=72):
        return m3d.Manifold.cylinder(z1 - z0, d / 2, -1.0, seg).translate([x, y, z0])

    adds, cuts = [], []
    for x, y, zo, kind in sites:
        k = SCREW[kind]
        floor = zo + k["floor_from_outer"]
        adds.append(cyl(2 * SCREW["pad_r"], zo + 0.4, floor, x, y))
        if kind == "upper":
            top = zo + k["tube_top_from_outer"]
            adds.append(cyl(k["tube_od"], floor - 0.2, top, x, y))
            cuts.append(cyl(k["tube_id"], floor, top + 1.0, x, y))
        cuts.append(cyl(SCREW["recess_d"], zo - 4.0, zo + k["seat_from_outer"], x, y))
        cuts.append(cyl(SCREW["bore_d"], zo - 4.0, floor + 0.5, x, y, seg=48))
    man = man + m3d.Manifold.batch_boolean(adds, m3d.OpType.Add)
    return man - m3d.Manifold.batch_boolean(cuts, m3d.OpType.Add)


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
    ap.add_argument("--no-bosses", action="store_true", help="ネジ座・筒ボスを付けない")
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
    tilt = screw_axis_tilt(p, n)                           # Z をネジ軸（組立方向）に合わせる
    c, sn = np.cos(tilt), np.sin(tilt)
    Rx = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
    p, n = p @ Rx.T, n @ Rx.T
    p[:, 1] -= p[:, 1].max()
    log(f"screw-axis tilt {np.degrees(tilt):.1f} deg; aligned bounds {p.min(0).round(2)} .. {p.max(0).round(2)}")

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
    sites = screw_sites(p, n, outer)
    for x, y, zo, kind in sites:
        log(f"screw {kind}: x {x:+.2f}  y {y:.2f}  outer z {zo:.2f}")
    if not args.no_bosses:
        man = add_screw_features(man, sites)
        parts = sorted(man.decompose(), key=lambda q: q.volume(), reverse=True)
        man = parts[0]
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
    for x, y, zo, kind in sites:
        if kind != "upper" or args.no_bosses:
            continue
        dx, dy = p[:, 0] - x, p[:, 1] - y
        r = np.hypot(dx, dy)
        k = (r > 2.2) & (r < 3.1) & (np.abs(n[:, 2]) < 0.3) & (p[:, 2] > zo + 4) & ((n[:, 0] * dx + n[:, 1] * dy) < -0.7 * r)
        if k.sum() < 200:
            log(f"tube check x {x:+.1f}: not enough scan points")
            continue
        z, rm = p[k, 2], np.median(r[k])
        nxy = n[k, :2] / np.linalg.norm(n[k, :2], axis=1, keepdims=True)
        cen = p[k, :2] + nxy * rm                               # 各点から見た円筒中心の推定
        lo, hi = z < np.percentile(z, 30), z > np.percentile(z, 70)
        off = cen.mean(0) - np.array([x, y])
        log(f"tube check x {x:+.1f}: scan bore dia {2 * rm:.2f} (model {SCREW['upper']['tube_id']})  "
            f"scan top z {np.percentile(z, 98):.2f} (model {zo + SCREW['upper']['tube_top_from_outer']:.2f})  "
            f"centre offset {np.hypot(*off):.2f} mm  axis drift bottom->top "
            f"{np.linalg.norm(cen[hi].mean(0) - cen[lo].mean(0)):.2f} mm")
    _, d, _ = trimesh.proximity.closest_point(shell, s[:8000])
    log(f"scan-outer -> model surface distance: median {np.median(d):.3f}  p95 {np.percentile(d, 95):.3f}  "
        f"max {d.max():.3f} mm")


if __name__ == "__main__":
    main()
