# 文類似度評価ベンチマーク

論文はここのリンクに公開している：https://pub.confit.atlas.jp/ja/event/deim2026/presentation/2A-02

## 概要
文の意味類似度を幾何・分布・構造・トポロジーの観点から評価する研究用ベンチマーク。

対応データセット：
- STS-B
- PAWS-X

---

## 実行
STS-B:
python stsb.py

PAWS-X:
python paws-x.py

---

## 指標
- SVD
- Spectral
- MMD
- Wasserstein
- GW
- Chamfer
- Persistent Homology

---

## 入力
token embedding
(num_tokens, hidden_dim)

---

## 追加指標
similarity_metrics.py に関数追加で拡張可能。
