---
status: applied          # pending | approved | applied | rejected
applied_in: a41efa5e       # commit SHA, filled when status becomes applied
date: 2026-12-06
target: [docs/dependency_management.md, docs/design/position-search/benchmarking.md, docs/colab-cli-notes.md, docs/testing-guide.md]
risk: low
reversibility: trivial
---

# ort rc.15 (onnxruntime 1.31 / CUDA 13) への移行に docs を合わせる

## Trigger

2026-12-06，`rust/maou_search` の `ort` を `=2.0.0-rc.10` から `=2.0.0-rc.15` に
上げた (branch `feat/ort-rc15-cuda13`)．これに合わせて GPU 推論 extra も変えた:

| | 旧 | 新 |
|---|---|---|
| 静的リンクされる onnxruntime | 1.22.0 (cu12) | 1.31.0 (cuda13) |
| `onnx-gpu-infer` / `tensorrt-infer` の onnxruntime-gpu | `==1.22.*` | `==1.31.*` |
| TensorRT pip | `tensorrt{,-lean,-dispatch}-cu12==10.*` | `tensorrt{,-lean,-dispatch}-cu13==10.*` |
| `third_party/ort-sys` (cargo 1.100 対策の差し替え) | あり | 削除 (上流 rc.15 で直っている) |

ort は rc.13 から CUDA 13 のバイナリしか配っておらず，torch の uv index が
cu130 になった (`931e2f51`) ことで初めて揃えられるようになった．
docs は旧版の組み合わせを書いており，現行の `pyproject.toml` /
`rust/maou_search/Cargo.toml` とずれる (drift correction: 訂正後の本文は
現行の設定から一意に決まる)．

確認した事実 (いずれも 2026-12-06):

- ort-sys rc.15 の `build/download/dist.tsv` は `ms@1.31.0` を指す．
  linux x86_64 の GPU 版は `cuda13,tensorrt,nvrtx` だけ
- onnxruntime-gpu 1.31.1 の provider の NEEDED (`readelf -d`):
  cuda = `libcudart.so.13` `libcublas(Lt).so.13` `libcurand.so.10` `libcuda.so.1`，
  tensorrt = `libnvinfer.so.10` `libnvonnxparser.so.10` `libcudnn.so.9` + CUDA 13 系．
  Colab (A100) に入った 1.32.0 の TensorRT provider も `libnvinfer.so.10` を要求する
- `tensorrt-cu13-libs` 10.16.1.11 の wheel は cu12 版と同じく `tensorrt_libs/` に
  `libnvinfer.so.10` / `libnvonnxparser.so.10` を置く (sm80 / sm89 / sm90 / sm100 / sm120 の
  builder resource を同梱)．このため `ldconfig` の glob はそのまま使える
- onnxruntime 1.31 が読めるのは opset 26 / IR 13 まで (27 以上は拒否．実測)．
  TensorRT 10.16 の ONNX パーサは opset 9-24 (onnx-tensorrt `10.16-GA` の README)．
  出力 opset は TorchScript エクスポーターの上限 20 で決まり，変わらない
- Colab A100 ランタイム: driver 580.82.07，CUDA 13.0 (nvcc 13.0.88)，
  Ubuntu 24.04，Python 3.13，同梱 torch 2.14.1+cu130

## 変更

### docs/dependency_management.md § "2. 推論専用のextra"

```diff
-- **onnx-gpu-infer**: GPU推論用 (onnxruntime-gpu==1.22.*)
-- **tensorrt-infer**: TensorRT推論用 (onnxruntime-gpu==1.22.*, tensorrt-cu12==10.* ほか)
+- **onnx-gpu-infer**: GPU推論用 (onnxruntime-gpu==1.31.*)
+- **tensorrt-infer**: TensorRT推論用 (onnxruntime-gpu==1.31.*, tensorrt-cu13==10.* ほか)
```

```diff
 | ort | onnxruntime | TensorRT |
 |---|---|---|
-| `=2.0.0-rc.10` (現在) | 1.22 | 10系 |
-| `=2.0.0-rc.13` | 1.28 | 11系 |
+| `=2.0.0-rc.10` | 1.22 (CUDA 12) | 10系 |
+| `=2.0.0-rc.15` (現在) | 1.31 (CUDA 13 のみ) | 10系 |
```

表の後に追加:

```markdown
ort は rc.13 から CUDA 13 のバイナリしか配っていない．provider は CUDA
ライブラリを soname (`libcudart.so.13` など) で探し，Colab では torch 同梱の
nvidia ライブラリで解決するので，**ort の CUDA 版は torch の CUDA 版
(uv index `pytorch-cuda`) に合わせる**．
```

```diff
-`ort` が `=` で厳密固定されているのはこのためです．**`ort` を上げるときは `pyproject.toml` の
-`onnxruntime-gpu` / `tensorrt-cu12` と `uv.lock` の解決版も必ず同時に合わせる必要があります**．
+`ort` が `=` で厳密固定されているのはこのためです．**`ort` を上げるときは `pyproject.toml` の
+`onnxruntime-gpu` / `tensorrt-cu13` と `uv.lock` の解決版も必ず同時に合わせる必要があります**．
```

```diff
-   uv lock --upgrade-package onnxruntime-gpu --upgrade-package tensorrt-cu12
+   uv lock --upgrade-package onnxruntime-gpu --upgrade-package tensorrt-cu13
```

(2026-08-04 の経緯の段落は記録なのでそのまま残す)

### docs/design/position-search/benchmarking.md

- :60 / :120 の「1.22」→「1.31」
- :70-71 `onnxruntime-gpu==1.22.*` → `==1.31.*`，`tensorrt-cu12==10.*` → `tensorrt-cu13==10.*`
- :122 `tensorrt-cu12 系` → `tensorrt-cu13 系`
- :194-195 `!pip install "tensorrt-cu12==10.*"` → `"tensorrt-cu13==10.*"`
  (コメントの「2026-07 検証済み」は「cu13 は 2026-12 確認」に替える)
- :249-251 の troubleshooting の `tensorrt-cu12` → `tensorrt-cu13`
- :241 付近に追記: 「provider は CUDA 13 (`libcudart.so.13` / `libcublas.so.13`)
  を要求する．torch が cu12 版の環境では解決しない」

### docs/colab-cli-notes.md § 6

```diff
-- `maou[cuda]` は `torch>=2.6.0,<=2.11.0` を要求する．Colab 同梱の torch が範囲外だと
+- `maou[cuda]` は `torch>=2.6.0,<2.15` を要求する (Colab 同梱は 2.14.1+cu130 で範囲内．
+  2026-12-06 確認)．Colab 同梱の torch が範囲外だと
```

(`pyproject.toml` では既に `<2.15` になっており，`<=2.11.0` は以前からの drift)

### docs/testing-guide.md :229

```diff
-  例: `tensorrt-cu12-libs` の sdist ビルドは `nvidia-smi` を要求するため
+  例: `tensorrt-cu13-libs` (旧 `tensorrt-cu12-libs`) の sdist ビルドは `nvidia-smi` を要求するため
```

## 対象外

- `docs/uv-cuda-cpu-extra-investigation.md` は調査記録なので残す (cu130 の提案と同じ扱い)
- `docs/design/usi-engine/verification.md:1132` (TRT teardown の再確認指示) は
  「ort / onnxruntime-gpu を上げたら再確認」という指示そのもので，今回が
  その再確認の契機になる．結果が出るまで本文は変えない
