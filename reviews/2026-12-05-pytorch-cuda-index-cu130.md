---
status: applied          # pending | approved | applied | rejected
applied_in: 931e2f51       # commit SHA, filled when status becomes applied
date: 2026-12-05
target: [docs/dependency_management.md]
risk: low
reversibility: trivial
---

# `docs/dependency_management.md` の PyTorch CUDA index を cu130 に合わせる

## Trigger

2026-12-05，`pyproject.toml` の uv index `pytorch-cuda` を
`https://download.pytorch.org/whl/cu128` から `.../whl/cu130` に変えた
(PR `fix(deps): torch の上限を 2.14 系まで広げる`)．Colab の GPU ランタイムの
同梱 torch が `2.14.1+cu130` になり，`maou[cuda]` の上限を `<2.15` に
広げたが，cu128 の index には torch 2.14 系の配布が無く，uv の `cuda` extra
だけが 2.11.0+cu128 に残るため．user の判断で CUDA 13 版へ移した．

`docs/dependency_management.md` § "PyTorchのCUDA版の特殊な設定" は
設定の写しと説明で cu128 / CUDA 12.8 と書いており，現行の `pyproject.toml`
とずれる (drift correction — 訂正後の本文は現行の設定から一意に決まる)．

## 変更

```diff
 [[tool.uv.index]]
 name = "pytorch-cuda"
-url = "https://download.pytorch.org/whl/cu128"
+url = "https://download.pytorch.org/whl/cu130"
 explicit = true
```

```diff
-この設定により，`cuda` extraを指定してインストールする際に，PyTorch公式のリポジトリからCUDA 12.8対応のバージョンがインストールされます．
+この設定により，`cuda` extraを指定してインストールする際に，PyTorch公式のリポジトリからCUDA 13.0対応のバージョンがインストールされます．CUDA 13 の実行には NVIDIA ドライバ 580 以上が必要です．
```

ドライバ要件の 1 文は新しい記述なので，drift correction の範囲を超える
(承認で判断する)．

## 対象外

`docs/uv-cuda-cpu-extra-investigation.md` の `torch 2.7.0+cu128` は
当時 (torch 2.7) の調査記録なので直さない．
