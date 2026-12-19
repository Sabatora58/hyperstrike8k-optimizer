# DualShock 4 (CUH-ZCT2J) 背面シェル 3Dモデル

後期型 DualShock 4（CUH-ZCT2 系。CUH-ZCT2J は国内版）の背面シェルの近似モデルと、
その生成スクリプトです。

| ファイル | 内容 |
|---|---|
| `output/ds4_cuh-zct2_back_shell.stl` | 生成済みモデル（mm、水密メッシュ） |
| `generate_back_shell.py` | パラメトリック生成スクリプト（`PARAMS` を編集して再生成） |
| `outline_cuh-zct2.json` | 平面輪郭（mm） |
| `preview/` | レンダリング画像 |

![背面](preview/back_shell_back.png)

## 寸法の根拠と精度

| 項目 | 根拠 | 信頼度 |
|---|---|---|
| 平面輪郭（グリップの開き・くびれ） | CUH-ZCT2U の背面写真からトレースし左右対称化、公称最大幅 162 mm にスケール | 写真由来（±1 mm 程度。遠近による歪みを含む） |
| 背面ネジ4本・リセット穴・ライトバー窓・USB開口・銘板凹みの位置 | 同じ写真からトレース | 同上 |
| 奥行き（中央 15 mm / グリップ 24 mm）と断面の丸み | 側面写真からの目測 | **推定** |
| 肉厚 1.8 mm、ネジボス、合わせ面のリブ | 一般的な値 | **推定** |
| 合わせ目 | 実機は立体的な曲線だが、ここでは平面 (Z=0) で近似 | **実機と異なる** |
| ツメ、L2/R2 周りの枠、ライトバー/充電基板の取付部、内部リブ | 未モデル化 | — |

このため **現状では純正フロントシェルにそのまま嵌合しません。** 外形と穴位置の確認用・
設計のたたき台として使い、嵌合させるには実機をノギスか3Dスキャンで測って
`PARAMS` と輪郭を合わせ込む必要があります。

## スキャン基準の再構築（外面と合わせ目）

`rebuild_from_scan.py` は、背面シェル単体の3Dスキャン STL を計測基準にして、
外面と立体的な合わせ目を持つ均一肉厚のシェルを再構築します。

```
pip install numpy scipy scikit-image trimesh manifold3d rtree
python rebuild_from_scan.py --scan BackShell.stl --out output_scan
```

- 背面側の多方向からの可視判定で外面の計測点だけを抽出（内部のボス・リブ・ツメは除外）
- 肉厚はスキャンから実測した中央値（約 2.1 mm）で均一化、左右対称に平均
- Z 軸は筒ボスの円筒フィットで求めたネジ軸（組立方向）に合わせる
- ネジ4か所は位置を自動検出し、スキャンから測った寸法で作成
  （座ぐり径 4.4 / 貫通穴径 2.1、上側2本は内径 5.2・外径 7.0・高さ約 13.6 mm の筒ボス、
  下側2本は筒なしの座のみ）。寸法はスクリプト冒頭の `SCREW` で変更可
- ツメ・リブ・基板取付部は未作成。合わせ目の縁は丸め処理で、嵌合用の段差はありません

**スキャンデータと、そこから再構築した STL はこのリポジトリに含めていません。**
検証に使った公開スキャンは「reference only（参考用のみ）」として提供されており、
派生データの再配布・商用利用には作者の許可が必要と考えられるためです。

## 再生成

```
pip install numpy scipy scikit-image trimesh manifold3d fast-simplification
python generate_back_shell.py                  # output/ に STL
python generate_back_shell.py --res 0.25 --print-orient
python generate_back_shell.py --params my.json # PARAMS の一部を上書き
```

座標系: X=右（ボタン面から見て）、Y=上（上端が 0）、Z=ボタン面側が +。合わせ面が Z=0。

## 販売を検討する場合の注意

DualShock 4 の形状・名称は Sony Interactive Entertainment の意匠権・商標等の対象に
なり得ます。純正形状を再現したシェルを販売する前に、権利関係を専門家（弁理士等）に
確認してください。本モデルにはロゴや銘板表記は含めていません。本データは非公式で、
Sony とは無関係です。
