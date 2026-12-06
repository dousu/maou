---
name: colab-gpu-stack-update
description: Colab の NVIDIA ドライバ / CUDA / 同梱 torch が変わったときに，maou の GPU 依存 (torch の uv index，ort crate，onnxruntime-gpu，TensorRT，ONNX opset) を版が結合したまま揃え直す一連の手順．Colab ランタイムの環境調査 (読み取り専用) → 上流の対応状況の確認 → 結合の解決と編集 → 手元検証 → docs 提案 → GPU 実機確認．「Colab のドライバが上がった」「CUDA 13/14 に移る」「onnxruntime / ort / TensorRT / torch を最新に揃えたい」「dependabot が ort や onnxruntime-gpu を上げてきた」で使う．
---

# Colab GPU スタック更新 (driver / CUDA 追随)

Colab のイメージ更新 (NVIDIA ドライバ，CUDA toolkit，同梱 torch) に maou の
GPU 依存を追随させる手順．2026-12-06 に ort rc.10 (onnxruntime 1.22 / CUDA 12)
から rc.15 (1.31 / CUDA 13) へ移ったときの作業 (commit `c979726b`) を一般化したもの．

Colab の操作は `colab-operator` スキルと `docs/colab-cli-notes.md` に従う
(その規約が優先)．docs の変更は `reviews/` 提案と承認が要る (CLAUDE.md)．

## 0. まず結合を理解する (ここを外すと必ず壊れる)

GPU 依存は一本の鎖でつながっている．**どこか 1 か所だけ上げることはできない．**

```
Colab イメージ (driver / CUDA major / 同梱 torch)
  └─ torch の uv index (pyproject [[tool.uv.index]] pytorch-cuda = whl/cuXXX)
       └─ torch 同梱の nvidia ライブラリ (libcudart.so.N, libcublas.so.N, libcudnn.so.9)
            └─ provider .so が soname で要求する CUDA major ── 一致必須
                 ├─ pip onnxruntime-gpu (capi/libonnxruntime_providers_*.so)
                 │    └─ Rust 静的コア (ort crate が同梱する onnxruntime) ── 同一 minor 必須 (ABI)
                 │         └─ rust/maou_search/Cargo.toml の ort = "=<ver>"
                 └─ TensorRT (libnvinfer.so.N) ── provider の NEEDED と同じ major 必須
                      └─ pip tensorrt{,-lean,-dispatch}-cuXX==N.*
ONNX opset 上限 = min(静的コアの onnxruntime が読める上限, TensorRT パーサの上限)
出力 opset    = min(上の上限, torch の TorchScript エクスポーター上限)
```

- maou の wheel は onnxruntime の**コアを静的リンク**し，GPU provider だけを
  pip の `onnxruntime-gpu` から dlopen する．コアと provider の minor がずれると
  ロード時に ABI 不一致で落ちる．
- 版を決めるのは **ort crate**．ort が同梱する onnxruntime の版と CUDA バリアントは
  ort-sys の `build/download/dist.tsv` (古い版は `dist.txt`) に書かれている．
  pip 側はそれに合わせる．pip の最新版には合わせない．
- 2026-08 の失敗例: dependabot が ort だけを rc.13 (onnxruntime 1.28 / CUDA 13 専用)
  に上げ，pip 側は 1.22 / CUDA 12 のまま lock された → revert (`c5dee3b0`)．
  **ort / onnxruntime-gpu / tensorrt-* の dependabot PR は単独でマージしない**．
  このスキルで一括して揃え，PR は superseded として閉じる．

## 1. Colab ランタイムの調査 (読み取り専用)

1. 対象: 本番学習は **G4**，推論系は **L4**．ユーザがブラウザで確保したランタイムを
   `scripts/colab_adopt_session.py` で登録して使う (`docs/colab-cli-notes.md` §10)．
   **登録したセッションは `colab stop` しない**．
2. **学習ジョブが走っている VM では読み取りだけにする．** pip install，GPU を使う処理，
   `restart-kernel` はしない．`nvidia-smi` の GPU プロセス欄でジョブを確認する．
3. 調査スクリプトを流す (CUDA コンテキストを作らない作りになっている):

   ```bash
   colab exec -s <name> --timeout 240 --env PROBE_PIP_INDEX=1 \
     -f scripts/colab_gpu_stack_probe.py
   ```

4. 読み取る項目:
   - driver の版と，それが対応する CUDA (`CUDA Version:`)，`nvcc`，OS，glibc，Python
   - **IMAGE / AFTER_BOOT の区別**．AFTER_BOOT は maou の導入で上書きされたもの
     なので，Colab の素の状態を表していない．Colab の素の torch / CUDA は IMAGE 側で判断する
   - 同梱 torch の `+cuXXX` と `torch.version.cuda`，`arch_list` (G4 = sm_120 が含まれるか)
   - onnxruntime provider の NEEDED と `unresolved` (TensorRT 未導入なら
     `libnvinfer` が unresolved になるのは正常)
5. G4 が確保できないときは，A100 / L4 の結果で代用してよい (イメージは共通)．
   ただし sm_120 対応だけは G4 か `arch_list` で確かめる．

## 2. 上流の対応状況を調べる (開発マシン)

```bash
uv run python scripts/gpu_stack_upstream_check.py \
  --python 313 --cuda-index cu130 --cuda-index cu132 --trt-cuda 13
# 既存の ort の版を見るとき: --ort-version 2.0.0-rc.10 --trt-cuda 12
uv tree --outdated --depth 1          # 直接依存の遅れ
gh pr list --state open               # dependabot / pre-commit autoupdate
```

判断材料:

| 項目 | どこを見るか | 判断 |
|---|---|---|
| torch | 各 `cuXXX` index の torch 版 | **Colab 同梱 torch の `+cuXXX` index を既定とする**．新しい torch が別の index にしかない場合は，Colab で毎回数 GB を入れ直すことになり，driver の minor version compatibility にも依存する → ユーザに判断を仰ぐ (2026-12 は 2.14.1+cu130 を維持) |
| ort crate | 最新版の静的 onnxruntime 版と linux バリアント | バリアントに Colab の CUDA major (`cuda13` 等) が無ければ上げられない |
| onnxruntime-gpu | ort と同じ minor の最新 patch，`requires_dist` の CUDA major | ort の minor に固定する (`==1.31.*`)．pip の最新 (例: 1.32) には合わせない |
| TensorRT | provider の NEEDED にある `libnvinfer.so.N` | `tensorrt-cuXX==N.*` に固定する (pip の最新は次の major であることが多い) |
| opset | `scripts/onnxruntime_max_opset.py` と TRT パーサの opset 範囲 | 下記 §3 |

provider の NEEDED は wheel を落として確かめる (推測しない):

```bash
D=$(mktemp -d -p /tmp/claude-1000/s/<session>/scratchpad); cd $D
pip download -q --no-deps --only-binary=:all: --python-version 3.12 \
  --platform manylinux_2_28_x86_64 onnxruntime-gpu==<ver> -d .
unzip -q -o *.whl 'onnxruntime/capi/libonnxruntime_providers_*'
readelf -d onnxruntime/capi/libonnxruntime_providers_{cuda,tensorrt}.so | grep NEEDED
```

`tensorrt-cuXX-libs` の配置 (`tensorrt_libs/` かどうか) は，NVIDIA index の wheel を
range request で一覧して確かめる (3.5 GB あるので全体は落とさない)．
`scripts/colab_search_values_job.py` の `link_gpu_providers()` と
`docs/design/position-search/benchmarking.md` の ldconfig glob はこの配置を前提にしている．

## 3. 編集

feature ブランチを切る (`main` 直コミット禁止)．

| ファイル | 内容 |
|---|---|
| `pyproject.toml` `[[tool.uv.index]] pytorch-cuda` | torch の CUDA index (`whl/cuXXX`) |
| `pyproject.toml` extras `cpu` / `cuda` / `mpu` | torch の上限 (`<2.NN`) |
| `pyproject.toml` extras `onnx-gpu-infer` / `tensorrt-infer` + 直前のコメント | `onnxruntime-gpu==<ort の minor>.*`，`tensorrt{,-lean,-dispatch}-cuXX==N.*` |
| `rust/maou_search/Cargo.toml` | `ort = { version = "=<ver>" }` |
| `rust/maou_search/src/onnx.rs` | ort の API 変更への追随 (ort を使うのはこのファイルだけ) |
| `Cargo.toml` `[patch.crates-io]` | 差し替え (`third_party/`) があれば，上流で直っているか確かめて外す |
| `src/maou/app/learning/model_io.py` `_ONNX_RUNTIME_MAX_OPSET` | min(静的コアの onnxruntime の実測上限, TRT パーサ上限) |
| `tests/maou/app/learning/test_model_io.py` 冒頭コメント | 版の記述 |
| `.github/workflows/build-wheel.yml` release notes | GPU 実行時要件 (onnxruntime-gpu / tensorrt / CUDA / driver) |
| 版数 | `pyproject.toml` (src を触ったら) と，触った crate の `Cargo.toml` |

ort の API 変更の調べ方: リリースノート (`gh api repos/pykeio/ort/releases/tags/<tag> --jq .body`)
の Breaking changes を読み，cargo registry に展開されたソース
(`/usr/local/cargo/registry/src/*/ort-<ver>/src/`) で新しい名前を確かめる．
rc.10 → rc.15 での例: `ort::execution_providers::*ExecutionProvider` →
`ort::ep::{CUDA, TensorRT}`，`Session::builder()` → `Session::builder(&Environment)`
(1 プロセスに 1 つだけ作れるので `Mutex<Option<Environment>>` で共有する)．

lock は範囲を変えるだけでは上がらない (uv は最小変更で再解決する)．明示的に上げる:

```bash
uv lock --upgrade-package onnxruntime-gpu --upgrade-package onnxruntime \
  --upgrade-package onnx --upgrade-package onnxslim \
  --upgrade-package tensorrt-cuXX --upgrade-package torch
grep -A1 -E '^name = "(onnxruntime-gpu|tensorrt-cuXX|torch|onnx)"$' uv.lock
```

**opset の考え方**: torch の TorchScript エクスポーター (`dynamo=False`) は opset 20 で
止まっている (`torch.onnx._constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET`)．このため
runtime の上限を上げても，出力される opset は通常変わらない．上限は「エンジンで読めない
モデルを出荷しない」ための天井なので，実測値と TRT パーサの範囲の小さい方にする．
opset を本当に上げたい場合は dynamo エクスポーター (onnxscript が要る) への移行が必要で，
これは別の作業になる．

```bash
uv run --no-project --with onnxruntime==<静的コアの版> --with onnx \
  python -I scripts/onnxruntime_max_opset.py      # MAX_OPSET / MAX_IR
uv run --no-sync python -c "from maou.app.learning.model_io import _export_opset; print(_export_opset())"
```

## 4. 手元検証 (GPU なしで通せる範囲)

```bash
cargo check -p maou_search --features onnx-cuda,onnx-tensorrt --examples --tests
cargo test  -p maou_search --features onnx           # ONNX CPU 推論を含む
cargo clippy -p maou_search -p maou_rust -p maou_usi \
  --features maou_rust/onnx-cuda,maou_rust/onnx-tensorrt --all-targets -- -D warnings
uv sync --extra cpu --extra visualize && uv run maturin develop --release
readelf -d src/maou/_rust*.so | grep NEEDED          # CUDA 系が無いこと (静的コアは CPU のみ)
strings src/maou/_rust*.so | grep -oE '\b1\.[0-9]+\.0\b' | sort | uniq -c   # 静的コアの版
uv run pytest -q
```

- ort のバイナリは `~/.cache/ort.pyke.io/dfbin/<target>/<hash>/` に落ちる．hash は
  dist.tsv の値と突き合わせられ，同梱の provider の NEEDED もここで見られる．
- 成否は真の exit code で判断する (`cmd | tail` の status ではない)．
- `maturin develop` は polars のビルドで 10 分以上かかる．background で回す．

## 5. docs は提案にする

`docs/` を直接編集しない．`reviews/YYYY-MM-DD-<slug>.md` (`status: pending`) に差分を書き，
ユーザの承認後に適用する．毎回確認する箇所 (2026-12 の版は
`reviews/2026-12-06-ort-rc15-cuda13-docs.md`):

- `docs/dependency_management.md` § "2. 推論専用のextra" (extra の版，ort ↔ onnxruntime の表)
- `docs/design/position-search/benchmarking.md` (Colab セル，`tensorrt-cuXX`，troubleshooting)
- `docs/colab-cli-notes.md` §6 (`maou[cuda]` の torch 範囲)
- `docs/testing-guide.md` (`tensorrt-cuXX-libs` の sdist)
- 調査記録 (`docs/uv-cuda-cpu-extra-investigation.md` など) は書き換えない

## 6. GPU 実機確認 (main にマージ後)

wheel は `main` への push で Build Wheel が Release `latest` に出す．マージして
ビルドが終わってから VM を確保する (`docs/colab-cli-notes.md` §6，§8 の計画を先に書く)．

1. 推論 (L4，続いて G4): `maou[tensorrt-infer] @ <wheel>` を導入し，ldconfig の手順は
   `benchmarking.md` § "Colab (GPU)" に従う．`colab_gpu_stack_probe.py` を再実行して
   provider の `unresolved` が無いことを確かめる．続けて `maou search` (または
   `utility search-values` の小規模実行) を `--cuda` と `--tensorrt` で走らせ，
   EP が実際に使われていることを確認する．
2. TRT の終了時 teardown クラッシュ (`src/maou/infra/console/common.py` の
   `exit_skipping_teardown`) は ort / onnxruntime-gpu を上げたら再確認する
   (`docs/design/usi-engine/verification.md`)．
3. 学習: `maou[cuda]` で少 epoch の `learn-model` を流し，ONNX 出力と
   `_assert_onnx_loadable` が通ることを確認する．
4. 結果 (wheel 版数，commit SHA，GPU 種別，コマンド，所要時間) を worklog に残す．

## 7. 同時に片付けるもの

- dependabot の ort / onnxruntime-gpu / tensorrt-* の PR は，この作業の PR で
  superseded として閉じる (理由をコメントに残す)．
- cargo の dependabot PR が `arrow` を上げるときは `arrow-pyarrow` の版と，それが要求する
  `pyo3` / `numpy` crate の版を揃える (dependabot はここも片側だけ上げてくる)．
- pre-commit autoupdate の `uv-pre-commit` の版を上げるときは
  `uv tool run --from 'uv==<新版>' uv lock --check` で既存の lock が通るか確かめる．
