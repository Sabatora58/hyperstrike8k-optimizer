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
  5. 合わせ目の縁: 外側リップと内側の段の高さを縁に沿って計測し、2段の嵌合形状にする
  6. ネジ4か所: 位置を自動検出し、計測寸法（SCREW）で座・筒ボス・座ぐり・貫通穴を作成
  7. ツメ4か所: 計測寸法（CLIPS）を箱形状に単純化して作成
出力: 外面・段付きの合わせ目・ネジボス・ツメを持つ均一肉厚シェル（リブ・基板取付部は未作成）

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


# ツメ（スナップフィット）の寸法。スキャン断面からの計測値を箱形状に単純化したもの（mm）。
# 座標は +X 側のもの（-X 側は鏡像）。z は上側ネジの座面（外面）を 0 とした高さ。
CLIPS = {
    # トリガー外側の縦長のツメ: 薄い板 + 外向きのフック + 内向きの補強棚
    # 根元は傾いた壁の肉の中に埋める（z_base = y の両端での根元高さ。外面には出さない）
    "side_tab":   {"x": [59.0, 59.9], "y": [-16.6, -10.0], "z_base": [4.4, 6.6], "z_top": 25.3},
    "side_hook":  {"x_out": 1.0, "y": [-15.6, -11.0], "z_catch": 18.1, "z_top": 22.3},
    "side_shelf": {"x": [56.5, 59.0], "y": [-16.6, -12.3], "z": [15.6, 17.2]},
    # 下端中央の受け壁: 縁の内側に立つ壁 + 一段高い部分 + 端の柱
    "bottom_wall":  {"x": [15.2, 27.6], "y": [-52.6, -51.5], "z": [2.7, 11.8]},
    "bottom_raise": {"x": [22.3, 27.6], "y": [-52.6, -51.5], "z": [11.0, 12.8]},
    "bottom_post":  {"x": [15.0, 16.2], "y": [-52.8, -51.3], "z": [2.7, 14.3]},
}


def clip_solids(z_datum):
    """CLIPS から左右のツメ形状（Manifold のリスト）を作る。"""
    import manifold3d as m3d

    def box(c):
        (x0, x1), (y0, y1), (z0, z1) = c["x"], c["y"], c["z"]
        return m3d.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0 + z_datum])

    parts = [box(CLIPS[k]) for k in ("side_shelf", "bottom_wall", "bottom_raise", "bottom_post")]
    hk, tab = CLIPS["side_hook"], CLIPS["side_tab"]
    tp = [[x, y, z + z_datum] for x in tab["x"] for y, zb in zip(tab["y"], tab["z_base"]) for z in (zb, tab["z_top"])]
    parts.append(m3d.Manifold.hull_points(np.array(tp, float)))  # 根元が壁の傾きに沿う板
    x1 = tab["x"][1]
    pts = [[x1 - 0.2, y, z] for y in hk["y"] for z in (hk["z_catch"], hk["z_top"])]
    pts += [[x1 + hk["x_out"], y, z] for y in hk["y"] for z in (hk["z_catch"], hk["z_catch"] + 0.5)]
    pts = np.array(pts, float)
    pts[:, 2] += z_datum
    parts.append(m3d.Manifold.hull_points(pts))               # 受け面が平らで上が斜めのフック
    solid = m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)
    return solid + solid.mirror([1, 0, 0])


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


def on_convex_hull(p_all, x, nrm, tol=1.0, min_dot=0.7):
    """点 x が部品全体の凸包の表面上にあり、法線が凸包の面と同じ向きかを判定する。

    グリップ先端のように前側へ回り込む外面は凸包上にある。内部のリブやボスは凸包の内側か、
    前面の開口をふさぐ面の近くにあっても法線の向きが合わないので除外される。"""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(0)
    hull = ConvexHull(p_all[rng.choice(len(p_all), min(100000, len(p_all)), replace=False)])
    eq = np.unique(np.round(hull.equations, 6), axis=0)
    A, b = eq[:, :3], eq[:, 3]
    ok = np.zeros(len(x), bool)
    chunk = max(1000, int(2e7 / len(A)))                    # メモリ使用量を抑える
    for i in range(0, len(x), chunk):
        dist = x[i:i + chunk] @ A.T + b                       # 凸包内部で負
        j = dist.argmax(1)
        near = dist[np.arange(len(j)), j] > -tol
        # 前面の開口をふさぐ面（法線がほぼ +Z）に乗る点は、縁の頂部などなので除外
        ok[i:i + chunk] = near & ((nrm[i:i + chunk] * A[j]).sum(1) > min_dot) & (A[j, 2] < 0.85)
    return ok


def is_thin_wall(tree, n_all, x, nrm, max_wall=2.9, step=0.2, tol=0.3):
    """法線の逆向きへ max_wall 以内に、逆向きの面（壁の裏面）があるかを点群で判定する。

    縁の頂部や段の面は、逆向きに進むと壁の中を壁沿いに進むだけなので偽になる。"""
    res = np.zeros(len(x), bool)
    act = np.arange(len(x))
    t = 0.7
    while t <= max_wall and len(act):
        d, j = tree.query(x[act] - nrm[act] * t, distance_upper_bound=tol, workers=-1)
        hit = np.isfinite(d)
        opp = np.zeros(len(act), bool)
        opp[hit] = (n_all[j[hit]] * nrm[act[hit]]).sum(1) < -0.5
        res[act[opp]] = True
        act = act[~opp]
        t += step
    return res


def grow_skin(p, n, skin, cand, step=0.7, min_dot=0.85, max_iter=60):
    """外面を連続性で広げる。前側へ回り込む面（グリップ先端など）を拾うための処理。

    cand: 側方〜やや前方からも見える点。既存の外面点のすぐ隣にあり、法線の向きが
    ほぼ同じ候補だけを順に取り込む（壁の裏側は法線が逆なので取り込まれない）。"""
    skin = skin.copy()
    todo = np.nonzero(cand & ~skin)[0]
    front = np.nonzero(skin)[0]
    rng = np.random.default_rng(0)
    for _ in range(max_iter):
        if len(todo) == 0 or len(front) == 0:
            break
        if len(front) > 400000:
            front = rng.choice(front, 400000, replace=False)
        d, j = cKDTree(p[front]).query(p[todo], distance_upper_bound=step, workers=-1)
        ok = np.isfinite(d)
        ok[ok] = (n[todo[ok]] * n[front[j[ok]]]).sum(1) > min_dot
        if not ok.any():
            break
        new = todo[ok]
        skin[new] = True
        front, todo = new, todo[~ok]
    return skin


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


def knn_smooth_normals(q, nrm, k=40):
    """近傍 k 点で法線を平均（スキャン表面のシボ・ノイズを均す）。"""
    _, idx = cKDTree(q).query(q, k=k, workers=-1)
    m = nrm[idx].mean(1)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def skin_edge_points(q, k=48, thresh=0.25):
    """外面点群の端（= 合わせ目や開口の縁）にある点を返す。近傍重心が片側に寄る点が端。"""
    d, idx = cKDTree(q).query(q, k=k, workers=-1)
    off = np.linalg.norm(q - q[idx].mean(1), axis=1) / d[:, -1]
    return off > thresh


class RimModel:
    """縁の断面を (u, h) 座標で扱う。

    u: 外面からの深さ（壁の厚み方向）, h: 外面の端を 0 とした壁沿いの高さ（端より先が正）。
    スキャンの縁を同じ座標で測り、場所ごとに「外側リップの高さ h_o」と
    「内側の段の高さ h_i」を求めて、再構築時の切り取り高さとして使う。"""

    def __init__(self, skin_p, skin_n, wall, max_pts=1500000, seed=0):
        rng = np.random.default_rng(seed)
        if len(skin_p) > max_pts:
            sel = rng.choice(len(skin_p), max_pts, replace=False)
            skin_p, skin_n = skin_p[sel], skin_n[sel]
        self.q = skin_p
        self.nq = knn_smooth_normals(skin_p, skin_n)
        self.tree = cKDTree(self.q)
        self.wall = wall
        edge = skin_edge_points(self.q)
        self.edge_p = self.q[edge]
        self.edge_tree = cKDTree(self.edge_p)
        self.b, _ = self.edge_tree.query(self.q, workers=-1)      # 各外面点から端までの距離
        log(f"skin points {len(self.q):,}, edge points {edge.sum():,}")
        # 縁に沿った計測ステーション（端点を 1.5 mm 格子でまとめる）
        key = np.floor(self.edge_p / 1.5).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        self.edge_station = inv.ravel()
        self.n_st = int(self.edge_station.max()) + 1
        cnt = np.bincount(self.edge_station, minlength=self.n_st)[:, None]
        self.st_c = np.stack([np.bincount(self.edge_station, self.edge_p[:, i], self.n_st) for i in range(3)], 1) / cnt
        self.h_o = np.zeros(self.n_st)
        self.h_i = np.zeros(self.n_st)
        self.u_split = wall / 2

    def coords(self, x, return_index=False):
        """点 x の (u, h, ステーション番号)。"""
        _, i = self.tree.query(x, workers=-1)
        d = x - self.q[i]
        u = -(d * self.nq[i]).sum(1)
        e = np.linalg.norm(d + u[:, None] * self.nq[i], axis=1)
        _, j = self.edge_tree.query(x, workers=-1)
        if return_index:
            return u, e - self.b[i], self.edge_station[j], i
        return u, e - self.b[i], self.edge_station[j]

    def measure(self, scan_p, scan_n, reach=3.5):
        """スキャン全点のうち縁付近の点から、ステーションごとの h_o / h_i と段の位置 u_split を測る。"""
        d, _ = self.edge_tree.query(scan_p, workers=-1, distance_upper_bound=reach)
        near = np.isfinite(d)
        x = scan_p[near]
        u, h, st, qi = self.coords(x, return_index=True)
        # 壁の厚み方向を向いた面（内壁・外壁）を除き、壁沿い方向を向いた面（頂部・段の面）だけ使う
        top_face = np.abs((scan_n[near] * self.nq[qi]).sum(1)) < 0.5
        w = self.wall
        h_o = np.full(self.n_st, np.nan)
        h_i = np.full(self.n_st, np.nan)
        order = np.argsort(st, kind="stable")
        u, h, st, top_face = u[order], h[order], st[order], top_face[order]
        bounds = np.searchsorted(st, np.arange(self.n_st + 1))
        for k in range(self.n_st):
            sl = slice(bounds[k], bounds[k + 1])
            uu, hh, tf = u[sl], h[sl], top_face[sl]
            o = hh[tf & (uu > -0.2) & (uu < 0.4 * w)]                    # 外側リップの頂部
            i = hh[tf & (uu > 0.65 * w) & (uu < 0.92 * w) & (hh > -1.5)]  # 内側の段の面
            if len(o) >= 15:
                h_o[k] = np.percentile(o, 92)
            if len(i) >= 15:
                h_i[k] = np.median(i)
        # 欠測は近傍から補い、縁に沿って中央値で平滑化（ツメ・リブなど局所的な突出を除く）
        st_tree = cKDTree(self.st_c)
        nb = st_tree.query_ball_point(self.st_c, 6.0)
        for arr in (h_o, h_i):
            sm = np.array([np.nanmedian(arr[j]) if np.isfinite(arr[j]).any() else 0.0 for j in nb])
            arr[:] = sm
        h_o = np.clip(h_o, 0.0, 1.2)
        step = h_o - np.minimum(np.clip(h_i, -1.2, 1.2), h_o)
        has = step > 0.3
        # 段のある区間は段差を妥当な範囲に収め、ない区間は平らな縁にする（局所的な凹凸を作らない）
        step = np.where(has, np.clip(step, 0.4, 1.0), 0.0)
        step = np.array([np.median(step[j]) for j in nb])
        has = step > 0.2
        h_i = h_o - step
        # 段の位置: 段の立ち面にある点の u の中央値
        ms = has[st] & (h > h_i[st] + 0.15) & (h < h_o[st] - 0.15) & (u > 0.25 * w) & (u < 0.8 * w)
        if ms.sum() > 500:
            self.u_split = float(np.median(u[ms]))
        self.h_o, self.h_i = h_o, h_i
        log(f"rim stations {self.n_st}: step present at {has.mean() * 100:.0f}% of the edge; "
            f"where present: lip top h_o median {np.median(h_o[has]):.2f}, step height median {np.median(step[has]):.2f} "
            f"(p10 {np.percentile(step[has], 10):.2f}, p90 {np.percentile(step[has], 90):.2f}), "
            f"lip width u_split {self.u_split:.2f} mm")
        return has

    def field(self, x):
        """陰関数 F(x) < 0 が実体。外面・内面・縁の2段形状を表す。"""
        u, h, st = self.coords(x)
        H = np.where(u < self.u_split, self.h_o[st], self.h_i[st])
        return np.maximum(np.maximum(-u, u - self.wall), h - H)


def build_shell(rim, res, smooth_mm=0.3):
    """RimModel の陰関数を格子評価し、左右対称に平均してメッシュ化。"""
    band = rim.wall + 1.5
    lo = rim.q.min(0) - band - 2 * res
    hi = rim.q.max(0) + band + 2 * res
    hi[0] = max(-lo[0], hi[0])
    shape = np.ceil((hi - lo) / res).astype(int) + 1
    shape[0] = 2 * int(np.ceil(hi[0] / res)) + 3                    # X は原点対称・奇数
    lo[0] = -(shape[0] - 1) / 2 * res
    log(f"grid {tuple(int(v) for v in shape)} = {np.prod(shape) / 1e6:.1f}M voxels @ {res} mm")
    occ = np.zeros(shape, bool)
    ijk = np.rint((rim.q - lo) / res).astype(np.int32)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    occ |= occ[::-1]
    near = ndimage.distance_transform_edt(~occ) * res <= band
    del occ
    F = np.full(shape, 1.0, np.float32)
    bi = np.nonzero(near)
    pts = lo + np.stack(bi, 1) * res
    f1 = rim.field(pts)
    pts[:, 0] *= -1
    f2 = rim.field(pts)
    F[bi] = np.clip(0.5 * (f1 + f2), -1.0, 1.0)
    del pts, f1, f2, near, bi
    F = ndimage.gaussian_filter(F, smooth_mm / res)
    log("implicit field done")
    v, f, _, _ = measure.marching_cubes(F, level=0.0, spacing=(res, res, res))
    m = trimesh.Trimesh(v + lo, f, process=True)
    if m.volume < 0:
        m.invert()
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="背面シェルのスキャン STL")
    ap.add_argument("--out", default="output_scan")
    ap.add_argument("--res", type=float, default=0.25)
    ap.add_argument("--wall", type=float, default=0.0, help="肉厚 mm（0 = スキャンから計測した中央値）")
    ap.add_argument("--samples", type=int, default=6000000, help="スキャン表面の計測点数")
    ap.add_argument("--max-tilt", type=float, default=60.0, help="可視判定に使う視線の最大傾き（度）")
    ap.add_argument("--no-clips", action="store_true", help="ツメを付けない")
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
    n0 = int(outer.sum())
    # 前側へ回り込む外面（グリップ先端など）: 側方〜やや前方から見え、凸包の表面上にある点を
    # 既存の外面から連続性でたどって追加する
    wide = classify_outer(p, n, view_dirs(135.0, rings=(75.0, 90.0, 105.0, 120.0, 135.0))) & ~outer
    cand_idx = np.nonzero(wide)[0]
    ok = on_convex_hull(p, p[cand_idx], n[cand_idx], tol=3.0, min_dot=0.3)
    cand_idx = cand_idx[ok]
    n_hull = len(cand_idx)
    cand_idx = cand_idx[is_thin_wall(cKDTree(p), n, p[cand_idx], n[cand_idx])]
    cand = np.zeros(len(p), bool)
    cand[cand_idx] = True
    log(f"wrap-around candidates {int(wide.sum()):,} -> {n_hull:,} on the convex hull -> {len(cand_idx):,} thin-wall")
    outer = grow_skin(p, n, outer, cand)
    log(f"outer candidates {n0:,} / {len(p):,}; +{int(outer.sum()) - n0:,} by continuity growth")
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
    rim = RimModel(po, no, wall)
    rim.measure(p, n)
    shell = build_shell(rim, args.res)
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
    if not args.no_clips:
        z_datum = next(zo for _, _, zo, kind in sites if kind == "upper")
        clips = clip_solids(z_datum)
        cm = clips.to_mesh()
        cv = trimesh.Trimesh(np.asarray(cm.vert_properties)[:, :3], np.asarray(cm.tri_verts), process=False)
        cu, ch, _ = rim.coords(trimesh.sample.sample_surface(cv, 40000, seed=0)[0])
        cu = cu[ch < 0]                                    # 縁より下（壁に埋まる部分）だけを見る
        ov = min((man ^ c).volume() for c in clips.decompose())
        log(f"clips: volume {clips.volume():.0f} mm^3; depth below outer surface min {cu.min():.2f} mm "
            f"({'OK' if cu.min() > 0.0 else 'WARNING: pokes through the outer surface'}); "
            f"smallest root overlap with the wall {ov:.1f} mm^3 ({'OK' if ov > 3 else 'WARNING: weak root'})")
        man = man + clips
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
