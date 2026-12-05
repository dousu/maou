# ort-sys 2.0.0-rc.10 (maou による差し替え)

crates.io の `ort-sys 2.0.0-rc.10` をそのまま置き，`build.rs` の
`copy_libraries` だけを直したもの．ルートの `Cargo.toml` の
`[patch.crates-io]` で差し替えている．

## なぜ

cargo 1.100 で build-dir が新しいレイアウトになり，build script の
`OUT_DIR` が `<profile>/build/<pkg>-<hash>/out` から
`<profile>/build/<pkg>/<hash>/out` へ 1 階層深くなった．

元の `copy_libraries` は `OUT_DIR.ancestors().nth(3)` を target の
profile ディレクトリとみなし，そこと `examples/` / `deps/` へ
onnxruntime の `.so` を symlink する．新レイアウトではこれが
`<profile>/build` を指し，存在しない `<profile>/build/examples` への
symlink が `NotFound` で panic する (`build.rs:129`)．
Build Wheel (run 47469580646，rustc 1.100.1) と手元 (rustc 1.100.1) で再現．

`ort` は onnxruntime 1.22 の provider `.so` と ABI を揃えるため
`=2.0.0-rc.10` に固定しているので，`ort` を上げて直すことはできない．

## 変更点

- `profile_dir()`: `OUT_DIR` から上へたどって最初の `build` という名前の
  ディレクトリの親を返す (旧・新どちらのレイアウトでも profile ディレクトリ)．
  見つからなければ元の `ancestors().nth(3)` に戻る
- `copy_libraries`: 置き場所 (`examples/` / `deps/`) が無ければ飛ばす

それ以外 (`Cargo.toml` / `src/` / `dist.txt` / ライセンス) は crates.io の
配布物のまま．`ort` の版を上げるときはこの差し替えを外して上流の挙動を確かめる．
