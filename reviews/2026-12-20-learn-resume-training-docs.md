---
status: approved         # pending | approved | applied | rejected
applied_in:              # commit SHA, filled when status becomes applied
date: 2026-12-20
target: [docs/commands/learn_model.md]
risk: low
reversibility: trivial
---

# `learn-model --resume-training-from` (epoch の区切りから再開) を docs に載せる

## Trigger

2026-12-20，Stage 3 の学習を epoch の区切りから再開できるようにした
(branch `feat/learn-resume-training`，maou 0.106.0)．

- `learn-model` は epoch の終わりごとに `model_dir/training_state.pt` を上書きする．
  中身はモデル / optimizer / LR スケジューラ / early stopping の状態，次の epoch，
  run id，乱数状態，学習設定．
- `--resume-training-from PATH` を付けると次の epoch から続ける．
  - `--stage 3` のときだけ指定できる．adaptive batch とは併用できない．
  - 学習設定が保存時と違えば拒否する．比べるのは model / architecture_config /
    epoch / batch / 1 epoch のバッチ数 / lr / optimizer / scheduler / loss ratio /
    policy target / 勾配蓄積 / early stopping / trainable_layers．

CLAUDE.md の「CLI のオプションを変えたら `docs/commands/` を更新する (MUST)」に当たる．
新しいオプションの説明なので drift correction ではなく，承認を待つ．

きっかけ: 2026-12-06 の学習 C が ep12 の途中でコンピューティングユニット切れで
止まり，optimizer の状態が無いため ep1-11 を捨ててやり直すことになった．

## 変更

### docs/commands/learn_model.md § "Logging, checkpoints, and uploads"

表の `--resume-backbone-from` の行の下に追加:

```markdown
| `--resume-training-from PATH` | optional | Stage 3 の学習状態ファイル (`--model-dir` の `training_state.pt`．epoch の終わりごとに上書きされる) から，次の epoch へ続ける．モデル / optimizer / LR スケジューラ / early stopping の状態と run id (モデル名・TensorBoard の出力先) を引き継ぐ．`--stage 3` のみ．学習設定が保存時と違えば `ValueError`．`--adaptive-batch` とは併用不可． |
```

表の後に段落を追加:

```markdown
`--model-dir` には epoch の終わりごとに `training_state.pt` (約 240 MB，
vit-19.8m + AdamW の場合) が上書きされる．再開した run は重み・optimizer・
LR・early stopping の経過を通しの run と同じ状態から続けるが，persistent
worker の streaming DataLoader では worker の seed がプロセス起動時に決まる
ため，データの並びは通しの run と一致しない．状態ファイルが置かれていても
自動では再開しない (同じ `--model-dir` を使い回したときに古い run へ
繋がらないように，再開は明示する)．
```

### docs/commands/learn_model.md § "変更履歴"

末尾に追加:

```markdown
- **2026-12-20**: `--resume-training-from` を追加
  - epoch の終わりごとに `model_dir/training_state.pt` を書き，そこから次の epoch へ再開する
  - 2026-02-23 に削除した `--resume-from` (重みだけを読むレガシーオプション) とは別物．optimizer / LR スケジューラ / early stopping の状態も戻す
```

## 対象外

- `docs/colab-cli-notes.md`: 再開の手順は `scripts/colab_learn_job.py` の
  docstring に書いてあり (同じ TAG で流し直す)，ノートには learn driver 固有の
  記述が無いので変えない
- streaming の `set_epoch()` が persistent worker に届かず毎 epoch 同じ並びになる
  件 (2026-12-20 発見) はコードの不具合で，学習の挙動を変える修正になるため
  user の判断待ち．docs の対象ではない
