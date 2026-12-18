# -*- coding: utf-8 -*-
"""
DualShock 4 (CUH-ZCT2J / CUH-ZCT2 系) 背面シェル — パラメトリック生成スクリプト

平面輪郭は CUH-ZCT2 の背面写真からトレースした実形状（outline_cuh-zct2.json）、
奥行きは深さ場で与え、肉厚は距離場で均一にオフセット。ネジボス・トリガー切欠き・ライトバー窓などの機械的形状は
manifold3d のブーリアン演算でシャープに加工する。

座標系（単位 mm, 組み立て状態）:
  X: 右（ボタン面から見て右。L1/L2 側が -X）
  Y: 上（ライトバー側の上端が Y=0、グリップ先端が約 -97）
  Z: 手前（ボタン面側が +Z）。合わせ面（パーティングライン）が Z=0、
     背面シェルは Z<0 側。

使い方:
  pip install numpy scipy scikit-image trimesh manifold3d fast-simplification
  python generate_back_shell.py                # 既定パラメータで出力
  python generate_back_shell.py --res 0.25     # 高精細（時間・メモリ増）
  python generate_back_shell.py --params my.json   # パラメータ上書き

注意: 平面輪郭・ネジ/リセット穴/ライトバー位置は写真トレース（±1mm 程度）、
奥行き・肉厚・合わせ目・内部形状は推定です。純正フロントシェルとの嵌合には
PARAMS の「要実測」項目をノギスで測って調整してください。
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
import trimesh
import manifold3d as m3d

# ---------------------------------------------------------------------------
# パラメータ（すべて mm）。「要実測」は実機に合わせて調整すべき推定値。
# ---------------------------------------------------------------------------
PARAMS = {
    # --- 外形 ---
    # 平面輪郭は outline_cuh-zct2.json（CUH-ZCT2 の背面写真からトレースし左右対称化、
    # 最大幅 162mm にスケール）。奥行き方向 (Z) は写真から測れないため推定値。
    "outline_file": "outline_cuh-zct2.json",
    "depth_center": 15.0,     # 中央部の合わせ面からの深さ（要実測）
    "depth_grip": 24.0,       # グリップ部の深さ（要実測）
    "grip_x": [30.0, 54.0],   # |X| がこの範囲でグリップ深さへ遷移
    "grip_y": [-18.0, -50.0], # Y がこの範囲でグリップ深さへ遷移
    "edge_round": 0.95,       # 縁の丸み半径 = 深さ × この係数

    # --- シェル ---
    "wall": 1.8,              # 肉厚（要実測: 純正は約1.5〜2.0）
    "seam_z": 0.0,            # 合わせ面の高さ（実機の合わせ目は立体曲線。ここでは平面近似）
    "seam_style": "lip",      # "lip"=内側に差し込みリブ / "flat"=平面
    "lip_width": 0.9,
    "lip_height": 1.5,

    # --- 背面ネジ（4本, #00 プラス 約6mm）--- 写真トレース値（±1mm 程度）
    "screws": [[-36.1, -11.5], [36.1, -11.5], [-67.5, -67.7], [67.5, -67.7]],
    "screw_boss_od": 6.5,
    "screw_boss_top_from_outer": 6.5,
    "screw_hole_d": 2.3,
    "screw_cbore_d": 4.8,
    "screw_cbore_depth": 3.0,

    # --- リセット穴（L2 側ネジの内側）--- 写真トレース値
    "reset_xy": [-30.6, -12.7],
    "reset_d": 1.6,
    "reset_tube_od": 4.0,
    "reset_tube_h": 3.0,

    # --- L2/R2 トリガー切欠き（X は左右対称）--- 写真トレース値
    "trigger_x": [36.2, 53.5],
    "trigger_y_bottom": -5.6,
    "trigger_corner_r": 4.0,

    # --- 上端の斜面: ライトバー窓 + micro-USB 開口（平面視の範囲）---
    "lightbar_x": 24.5,            # 半幅
    "lightbar_y": [-5.9, -3.7],
    "usb_x": 5.8,                  # 半幅
    "usb_y": [-8.9, -6.7],

    # --- 銘板ラベルの凹み ---
    "label_x": 34.0,               # 半幅
    "label_y": [-42.5, -31.0],
    "label_depth": 0.3,

    # --- 下端中央: 3.5mm ヘッドセット端子 + 拡張端子（合わせ面に開いた切欠き, 推定）---
    "bottom_y": -55.3,
    "jack_x": 7.0,
    "jack_z": -2.0,
    "jack_d": 6.6,
    "ext_x": -8.0,
    "ext_z": -1.5,
    "ext_w": 11.0,
    "ext_h": 3.6,
    "ext_r": 0.8,
}

_HERE = os.path.dirname(os.path.abspath(__file__))


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Body:
    """平面輪郭 + 深さ場による背面側外形。field(x,y,z) < 0 が内側（近似距離）。"""

    def __init__(self, P, res=0.2):
        from skimage.draw import polygon as draw_polygon
        with open(os.path.join(_HERE, P["outline_file"]), encoding="utf-8") as f:
            poly = np.array(json.load(f)["outline_xy"], float)
        self.res = res
        self.x0, self.y0 = -90.0, -104.0
        nx, ny = int(180 / res) + 1, int(112 / res) + 1
        mask = np.zeros((nx, ny), bool)
        rr, cc = draw_polygon((poly[:, 0] - self.x0) / res, (poly[:, 1] - self.y0) / res, mask.shape)
        mask[rr, cc] = True
        d_in = ndimage.distance_transform_edt(mask) * res
        d_out = ndimage.distance_transform_edt(~mask) * res
        xs = self.x0 + np.arange(nx) * res
        ys = self.y0 + np.arange(ny) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        gx0, gx1 = P["grip_x"]
        gy0, gy1 = P["grip_y"]
        g = smoothstep((np.abs(X) - gx0) / (gx1 - gx0)) * smoothstep((Y - gy0) / (gy1 - gy0))
        hmax = P["depth_center"] + (P["depth_grip"] - P["depth_center"]) * g
        R = hmax * P["edge_round"]
        t = np.clip(d_in / R, 0.0, 1.0)
        h = hmax * np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0))
        h = ndimage.gaussian_filter(h, 1.0 / res)          # 1mm 平滑化（輪郭由来の筋を除去）
        self.h = np.where(mask, np.maximum(h, 0.0), -d_out).astype(np.float32)

    def depth(self, x, y):
        """(x, y) での深さ h（外側は負）。配列可。"""
        x = np.asarray(x, float)
        ix = (np.atleast_1d(x) - self.x0) / self.res
        iy = (np.atleast_1d(np.asarray(y, float)) - self.y0) / self.res
        out = ndimage.map_coordinates(self.h, [ix, iy], order=1, mode="nearest")
        return out.reshape(x.shape) if x.ndim else out[0]

    def field(self, x, y, z):
        return -(z + self.depth(x, y))


# ---------------------------------------------------------------------------
# メッシュ補助
# ---------------------------------------------------------------------------
def to_manifold(verts, faces):
    mesh = m3d.Mesh(vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
                    tri_verts=np.ascontiguousarray(faces, dtype=np.uint32))
    man = m3d.Manifold(mesh)
    st = man.status()
    if st != m3d.Error.NoError:
        raise RuntimeError(f"manifold 変換失敗: {st}")
    return man


def mc_solid(field, level, origin, h, decimate):
    """field の level 等値面で閉じたソリッドを作る（内側 = field < level）。"""
    verts, faces, _, _ = measure.marching_cubes(field, level=level, spacing=(h, h, h),
                                                allow_degenerate=False)
    verts = verts + np.asarray(origin)
    tm = trimesh.Trimesh(verts, faces, process=True)
    if tm.volume < 0:
        tm.invert()
    if decimate and decimate < 1.0:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(tm.vertices.astype(np.float32),
                                              tm.faces.astype(np.int64), target_reduction=1.0 - decimate)
        tm = trimesh.Trimesh(v2, f2, process=True)
        if tm.volume < 0:
            tm.invert()
    return to_manifold(tm.vertices, tm.faces)


def rounded_rect_cs(w, h, r):
    """中心原点の角丸長方形（2D CrossSection）。"""
    r = max(0.0, min(r, w / 2 - 1e-3, h / 2 - 1e-3))
    sq = m3d.CrossSection.square([w - 2 * r, h - 2 * r], True)
    if r <= 0:
        return m3d.CrossSection.square([w, h], True)
    return sq.offset(r, m3d.JoinType.Round, quality=48)


def prism_xy(cs, z0, z1):
    """XY 平面の断面を Z 方向 [z0, z1] に押し出し。"""
    return m3d.Manifold.extrude(cs, z1 - z0).translate([0, 0, z0])


def prism_xz(cs, y0, y1):
    """XZ 平面の断面（cs の x→X, y→Z）を Y 方向 [y0, y1] に押し出し。"""
    m = m3d.Manifold.extrude(cs, y1 - y0)          # z ∈ [0, L]
    m = m.rotate([90.0, 0.0, 0.0])                 # (x, y, z) -> (x, -z, y)
    return m.translate([0, y1, 0])


def cylinder_z(d, z0, z1, x, y, seg=64):
    return m3d.Manifold.cylinder(z1 - z0, d / 2, -1.0, seg).translate([x, y, z0])


def cylinder_y(d, y0, y1, x, z, seg=64):
    c = m3d.Manifold.cylinder(y1 - y0, d / 2, -1.0, seg)   # z ∈ [0, L]
    return c.rotate([90.0, 0.0, 0.0]).translate([x, y1, z])


def surface_z(body, x, y):
    """(x, y) での背面外表面の Z。"""
    h = float(body.depth(x, y))
    if h <= 0:
        raise ValueError(f"({x},{y}) は本体の外です")
    return -h


# ---------------------------------------------------------------------------
# 生成本体
# ---------------------------------------------------------------------------
def build(P, res=0.3, decimate=0.5, log=print):
    t0 = time.time()
    seam = P["seam_z"]
    lip_h = P["lip_height"] if P["seam_style"] == "lip" else 0.0
    z_cap = seam + lip_h + 2.5            # MC 用のふた（ここより上は一旦捨てる）

    # グリッド（背面側 + 少し余白）。範囲外は「外側」として閉じたメッシュにする
    pad = 3 * res
    x0, x1 = -90.0, 90.0
    y0, y1 = -104.0, 8.0
    z0, z1 = -36.0, z_cap + pad + 1.0
    xs = np.arange(x0, x1 + res, res, dtype=np.float32)
    ys = np.arange(y0, y1 + res, res, dtype=np.float32)
    zs = np.arange(z0, z1 + res, res, dtype=np.float32)
    log(f"grid {len(xs)}x{len(ys)}x{len(zs)} = {len(xs)*len(ys)*len(zs)/1e6:.1f}M voxels @ {res} mm")

    body = Body(P)
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    hmap = body.depth(Xg, Yg).astype(np.float32)
    G = -(zs[None, None, :] + hmap[:, :, None])
    log(f"  SDF 評価 {time.time()-t0:.1f}s")

    # 正確な距離場に再計算（壁厚を均一にするため）
    # 1) ユークリッド距離変換で概算  2) 壁厚帯だけ外表面サンプル点への最近傍距離で精密化
    inside = G < 0
    d_in = ndimage.distance_transform_edt(inside).astype(np.float32) * res
    d_out = ndimage.distance_transform_edt(~inside).astype(np.float32) * res
    D = np.where(inside, -(d_in - 0.5 * res), d_out - 0.5 * res)
    del d_in, d_out
    sv, sf, _, _ = measure.marching_cubes(G, level=0.0, spacing=(res, res, res))
    sv = sv + np.array([x0, y0, z0], dtype=np.float32)
    samples = np.vstack([sv, sv[sf].mean(axis=1)])          # 頂点 + 面重心で密にサンプル
    tree = cKDTree(samples)
    band = inside & (D > -(P["wall"] + 1.5))
    bi = np.nonzero(band)
    pts = np.stack([xs[bi[0]], ys[bi[1]], zs[bi[2]]], axis=1)
    dist, _ = tree.query(pts, workers=-1)
    D[bi] = -dist.astype(np.float32)
    near = np.abs(G) < 0.75 * res
    D[near] = G[near]                       # 表面直近は解析値
    del inside, near, band, bi, pts, dist, tree, samples, sv, sf
    log(f"  距離場 {time.time()-t0:.1f}s")

    # 上側のふた: z > z_cap は外側
    Zg = zs[None, None, :]
    cap = Zg - z_cap
    Gc = np.maximum(G, cap)
    Dc = np.maximum(D, cap)
    # 外周の 1 層は必ず外側（閉じたメッシュ保証）
    for arr in (Gc, Dc):
        arr[0, :, :] = arr[-1, :, :] = 1.0
        arr[:, 0, :] = arr[:, -1, :] = 1.0
        arr[:, :, 0] = arr[:, :, -1] = 1.0
    origin = (x0, y0, z0)

    outer = mc_solid(Gc, 0.0, origin, res, decimate)
    inner = mc_solid(Dc, -P["wall"], origin, res, decimate)
    log(f"  外形/内形メッシュ {time.time()-t0:.1f}s (outer {outer.num_tri()} tri, inner {inner.num_tri()} tri)")

    # --- シェル本体: 外形 − 内形 を合わせ面で切る ---
    shell = (outer - inner).trim_by_plane([0, 0, -1], -seam)

    # --- 合わせ面リブ（壁の内側半分を lip_height だけ立ち上げ）---
    if P["seam_style"] == "lip":
        mid = mc_solid(Dc, -(P["wall"] - P["lip_width"]), origin, res, decimate)
        lip = (mid - inner).trim_by_plane([0, 0, 1], seam - 0.3).trim_by_plane([0, 0, -1], -(seam + lip_h))
        shell = shell + lip
    log(f"  シェル {time.time()-t0:.1f}s")

    # --- ネジボス + リセット穴ガイド（外形でクリップしてはみ出し防止）---
    adds = []
    cuts = []
    for (sx, sy) in P["screws"]:
        zb = surface_z(body, sx, sy)
        top = zb + P["screw_boss_top_from_outer"]
        adds.append(cylinder_z(P["screw_boss_od"], zb - 1.0, top, sx, sy))
        cuts.append(cylinder_z(P["screw_cbore_d"], zb - 5.0, zb + P["screw_cbore_depth"], sx, sy))
        cuts.append(cylinder_z(P["screw_hole_d"], zb - 5.0, top + 0.5, sx, sy, seg=32))
        log(f"  ネジ ({sx:+.0f},{sy:+.0f}) 外表面 z={zb:.2f}  ボス上端 z={top:.2f}")
    rx, ry = P["reset_xy"]
    zr = surface_z(body, rx, ry)
    adds.append(cylinder_z(P["reset_tube_od"], zr - 1.0, zr + P["wall"] + P["reset_tube_h"], rx, ry, seg=32))
    cuts.append(cylinder_z(P["reset_d"], zr - 5.0, zr + P["wall"] + P["reset_tube_h"] + 1.0, rx, ry, seg=24))

    boss = m3d.Manifold.batch_boolean(adds, m3d.OpType.Add) ^ outer
    boss = boss.trim_by_plane([0, 0, -1], -seam)
    shell = shell + boss

    # --- L2/R2 トリガー切欠き（U 字, 合わせ面側へ開放）---
    tx0, tx1 = P["trigger_x"]
    tyb = P["trigger_y_bottom"]
    tw = tx1 - tx0
    th = 40.0
    cs = rounded_rect_cs(tw, th, P["trigger_corner_r"])
    for s in (-1.0, 1.0):
        cx = s * (tx0 + tx1) / 2
        cuts.append(prism_xy(cs.translate([cx, tyb + th / 2]), -45.0, seam + lip_h + 1.0))

    # --- 上端の斜面: ライトバー窓 + USB（背面側から Z 方向に抜く。合わせ面の縁は残す）---
    def plan_rect(hx, yr, r):
        return rounded_rect_cs(2 * hx, yr[1] - yr[0], r).translate([0, (yr[0] + yr[1]) / 2])
    cuts.append(prism_xy(plan_rect(P["lightbar_x"], P["lightbar_y"], 0.9), -45.0, seam - 1.2))
    cuts.append(prism_xy(plan_rect(P["usb_x"], P["usb_y"], 0.8), -45.0, seam - 1.2))

    # --- 銘板ラベルの浅い凹み ---
    ly = P["label_y"]
    zl = surface_z(body, 0.0, (ly[0] + ly[1]) / 2)
    cuts.append(prism_xy(plan_rect(P["label_x"], ly, 1.0), zl - 5.0, zl + P["label_depth"]))

    # --- 下端: ヘッドセット端子 + 拡張端子 ---
    yb = P["bottom_y"]                                 # 下端中央の外面 Y
    cuts.append(cylinder_y(P["jack_d"], yb - 6.0, yb + P["wall"] + 6.0, P["jack_x"], P["jack_z"]))
    ext = rounded_rect_cs(P["ext_w"], P["ext_h"], P["ext_r"]).translate([P["ext_x"], P["ext_z"]])
    cuts.append(prism_xz(ext, yb - 6.0, yb + P["wall"] + 6.0))

    shell = shell - m3d.Manifold.batch_boolean(cuts, m3d.OpType.Add)
    log(f"  穴あけ/切欠き {time.time()-t0:.1f}s")

    # 微小な浮島（切欠きで生じた破片）を除去
    parts = shell.decompose()
    if len(parts) > 1:
        parts.sort(key=lambda m: m.volume(), reverse=True)
        dropped = [round(p.volume(), 3) for p in parts[1:]]
        log(f"  分離片を除去: {dropped} mm^3")
        shell = parts[0]
    return shell, outer


def manifold_to_trimesh(man):
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    f = np.asarray(mesh.tri_verts)
    return trimesh.Trimesh(v, f, process=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=float, default=0.3, help="ボクセル解像度 mm（小さいほど精細）")
    ap.add_argument("--decimate", type=float, default=0.5, help="曲面メッシュの残存率 (0-1, 1=間引きなし)")
    ap.add_argument("--params", help="上書きするパラメータの JSON ファイル")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    ap.add_argument("--print-orient", action="store_true", help="合わせ面を下にした印刷向き STL も出力")
    ap.add_argument("--glb", action="store_true", help="Web ビューア用の GLB（+前側ゴースト）も出力")
    args = ap.parse_args()

    P = dict(PARAMS)
    if args.params:
        with open(args.params, encoding="utf-8") as f:
            P.update(json.load(f))
    os.makedirs(args.out, exist_ok=True)

    shell, outer = build(P, res=args.res, decimate=args.decimate)
    tm = manifold_to_trimesh(shell)
    ext = tm.bounds[1] - tm.bounds[0]
    print(f"三角形 {len(tm.faces):,} / watertight={tm.is_watertight} / 体積 {tm.volume/1000:.1f} cm^3")
    print(f"外寸 X {ext[0]:.1f} × Y {ext[1]:.1f} × Z {ext[2]:.1f} mm")
    print(f"PLA換算重量 約 {tm.volume/1000*1.24:.0f} g")

    stl = os.path.join(args.out, "ds4_cuh-zct2_back_shell.stl")
    tm.export(stl)
    print("出力:", stl)

    if args.print_orient:
        _export_print_orient(tm, args.out)

    with open(os.path.join(args.out, "params_used.json"), "w", encoding="utf-8") as f:
        json.dump(P, f, ensure_ascii=False, indent=2)

    if args.glb:
        _export_viewer(tm, P, args.out)


def _export_print_orient(tm, out):
    """合わせ面を下に向けた印刷向き（リブ先端がベッド面 Z=0）。"""
    pr = tm.copy()
    pr.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    pr.apply_translation([0, 0, -pr.bounds[0][2]])
    stl_p = os.path.join(out, "ds4_cuh-zct2_back_shell_print_orient.stl")
    pr.export(stl_p)
    print("出力:", stl_p)


def _export_viewer(tm, P, out):
    """Web ビューア用の軽量 GLB と、前側（フロントシェル相当）外形のゴースト。"""
    if True:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(tm.vertices.astype(np.float32), tm.faces.astype(np.int64),
                                              target_reduction=max(0.0, 1.0 - 220000 / len(tm.faces)))
        lite = trimesh.Trimesh(v2, f2, process=True)
        lite.export(os.path.join(out, "back_shell_viewer.glb"))
        print("GLB 三角形", len(lite.faces))
        # 参考用: 前側（フロントシェル相当）の外形ゴースト（低解像度・中身なし）
        gr = 0.8
        gx = np.arange(-90, 90 + gr, gr, dtype=np.float32)
        gy = np.arange(-104, 8 + gr, gr, dtype=np.float32)
        gz = np.arange(P["seam_z"] - 2 * gr, 20 + gr, gr, dtype=np.float32)
        GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
        F = np.maximum(-(Body(P).depth(GX, GY) - (GZ - P["seam_z"]) * 0.9), P["seam_z"] - GZ)
        F[:, :, 0] = 1.0
        v, f, _, _ = measure.marching_cubes(F, 0.0, spacing=(gr, gr, gr))
        ghost = trimesh.Trimesh(v + np.array([gx[0], gy[0], gz[0]]), f, process=True)
        ghost.export(os.path.join(out, "front_ghost_viewer.glb"))
        print("ghost 三角形", len(ghost.faces))


if __name__ == "__main__":
    sys.exit(main())
