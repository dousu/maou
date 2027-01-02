---
status: pending          # pending | approved | applied | rejected
applied_in:              # commit SHA, filled when status becomes applied
date: 2027-01-02
target: [CLAUDE.md, docs/rust-backend.md, docs/design/tsume-solver/index.md, docs/design/tsume-solver/search-architecture.md, docs/design/tsume-solver/threshold-control.md, docs/design/tsume-solver/proof-disproof-numbers.md, docs/design/tsume-solver/initial-heuristics.md, docs/design/tsume-solver/transposition-table.md, docs/design/tsume-solver/loop-ghi.md, docs/design/tsume-solver/move-ordering-and-pv.md, docs/design/tsume-solver/aigoma-optimization.md]
risk: low
reversibility: trivial
---

# 詰将棋ソルバーの文書に残る古い名前と説明を，今のコードに合わせる

## Trigger

`chore/license-bsd-2-clause` (c98642dd, e922df0b) で `rust/maou_shogi/src/dfpn/` の中核を
書き直し，関数・型・ファイルの名前が変わった．文書は変えていないので，古い名前が残っている．
仕組みまで変わった所は，名前だけ置き換えると誤りになるため，説明も直す．

調べ方: 書き直しの前 (fd647b61) にあって後 (e922df0b) に無い識別子を機械的に抜き出し，
`docs/`・`CLAUDE.md`・`README.md`・`.claude/`・`scripts/` から探した．当たった箇所は
新しいコードと読み比べた．行番号はどれも fd647b61 のもの (書き直しで文書は動いていない)．

## Proposed change

**A** は今回の書き直しで古くなったもの，**B** はその前から現行コードに無かったもの．
別々に承認できる．

### A-0. 名前の対応

| 古い名前 | 新しい名前 | 場所 |
|---|---|---|
| `LocalExpansion` | `ExpandedNode` | `search/expansion.rs` |
| `LocalExpansion.chain_sqs` | `ExpandedNode.free_interpositions` | 同上 |
| `current_result` | `ExpandedNode::result` | 同上 |
| `recalc_delta` | `ExpandedNode::tally_rest` | 同上 |
| `sum_delta_except_best` / `max_delta_except_best` | `rest_sum` / `rest_max` | 同上 |
| `front_pn_dn_thresholds` / `new_thdelta_for_best_move` | `front_thresholds` (1 つに統合) | 同上 |
| `update_best_child` | `record_front` / `admit_waiting_after` | 同上 |
| `does_have_old_child` | `has_stale_child` | 同上 |
| `front_sum_mask` | `front_result().sum_mask()` | 同上 |
| `search_impl_root` | `run_search_at_len` のループ (専用の関数は無い) | `search/mod.rs` |
| `search_impl` | `search_node` | 同上 |
| `emplace` | `open_node` | 同上 |
| `step_best_child` | `read_front_child` | 同上 |
| `inc_flag` | `widening` | 同上 |
| `extend_search_threshold` | `SearchResult::widen_to_enter` | `search_result.rs` |
| `compare_results` | `SearchResult::preference` | 同上 |
| `eliminate_double_count` | `correct_double_count` | `search/double_count.rs` (新) |
| `look_up_parent` | `known_parent` | `tt/mod.rs` |
| `apply_delta_hand` | `shift_hand` | 同上 |
| `collect_garbage` (主 TT) | `thin_out` | 同上 |
| `ProofHandSet` / `DisproofHandSet` | `proof_hand` / `refutation_hand` (関数) | `proof_hand.rs` |
| `DelayedMoveList` / `delayed_move_list.rs` | `assign_chains`・`OpenChains` / `deferral.rs` | `movegen/` |
| `has_unresolved_prev` | `OpenChains::is_waiting` | `movegen/deferral.rs` |
| `DEPTH_MAX` | `MateLen::UNLIMITED` | `mate_len.rs` |
| `MateLen::add` / `sub` | `longer_by` / `shorter_by` | 同上 |

`set_repetition` (`loop-ghi.md`) は `TranspositionTable::store` の千日手の分岐に当たる．

### A-1. `CLAUDE.md`

| 行 | 今 | 直した後 |
|---|---|---|
| 238 | `17,593,615 nodes` | `17,352,230 nodes` |

### A-2. `docs/rust-backend.md`

| 行 | 今 | 直した後 |
|---|---|---|
| 386 | `(mod.rs, expansion.rs, pv.rs)` | `(mod.rs, expansion.rs, double_count.rs, pv.rs)` |
| 388 | `check_cache.rs, delayed_move_list.rs` | `check_cache.rs, deferral.rs` |

### A-3. `index.md`

| 行 | 直した後 |
|---|---|
| 8 | `1+ε 子閾値，TCA (閾値の拡張)，PN_UNIT スケーリング，閾値成長` |
| 11 | `… cross-hand の親参照 (known_parent)，amount GC` |
| 15 | `中合いの再帰構造，似た手の後回し (deferral)，chain 対称性` |
| 52 | `探索コア (solve_impl / run_search_at_len / search_node / open_node / read_front_child) + 反復深化 + TCA + 常設診断 (env-gated)` |
| 53 | `ExpandedNode (φ/δ 集約・子閾値・sum_mask・並び順)` |
| 53 の次 | 行を足す: `search/double_count.rs` / `合流による二重計上の補正 (correct_double_count)` |
| 57 | `movegen/deferral.rs` / `似た手の後回し (assign_chains / OpenChains)` |
| 59 | `転置表 (look_up / store / known_parent / 間引き)，千日手の表` |
| 62 | `証明駒・反証駒 (hand_gte, proof_hand / refutation_hand)` |
| 75 | `TCA (閾値の拡張)` |
| 78 | `合流の二重計上の補正 (DAG)`，出典 `Nagai 2002; KomoringHeights 参考` |
| 79 | `cross-hand 親参照 (known_parent)` |
| 91 | `似た手の後回し (deferral)`，出典 `KomoringHeights v0.5.0 参考` |

### A-4. `search-architecture.md`

| 行 | 直した後 |
|---|---|
| 3 | 実体を `search/mod.rs` の `run_search_at_len` / `search_node` にする |
| 68 | `current_result` → `ExpandedNode::result` |
| 80, 87, 129 | `search_impl_root` → `search_node` (深さ 0 から呼ぶ) |
| 94 | `emplace` → `open_node` |
| 101, 149 | `search_impl` → `search_node` |
| 106-118 | 下の文に差し替える |
| 125 | `emplace root` → `open_node で root` |

106-118 行の差し替え:

```markdown
- **`open_node`**: ノードを 1 回展開する (`nodes` カウンタ +1)．`build_expansion` で手生成・
  子の初期値・sum_mask を用意し，`expansion_stack` へ積む．終局 (王手なし=不詰 / 受けなし=
  詰み)・budget 切れ・深さ上限は `Err` で結果を返す．4096 ノードごとに TT の間引きを点検する．
- **`search_node`**: 経路の末尾のノードを，pn か dn が閾値に達するまで `read_front_child` で読む．
  - 入口で **合流の二重計上の補正** (`correct_double_count`) を行う
    ([proof-numbers §4.2](proof-disproof-numbers.md))．
  - **TCA**: 今より浅いところで書かれた記録を使った子があれば (`has_stale_child`)，`widening`
    を増やし，その間は `widen_to_enter` で閾値を広げる ([threshold §3.2](threshold-control.md))．
- **`read_front_child`**: 先頭の子を `do_move` → `open_node` → 初めての局面なら子を並べただけの
  結果で閾値を判定 → 届いていなければ `search_node` を再帰 → `undo_move` → `record_front` で
  ノードへ反映し，TT へ `store` する．

子へ渡す閾値は 1+ε トリック (`front_thresholds`) で計算する
([threshold §3.1](threshold-control.md))．
```

今の 115 行にある「`do_move` 数が `nodes_searched` 指標になる」は落とす．`nodes` は `open_node` の
回数であり，`do_move` の数ではない．

### A-5. `threshold-control.md`

15-40 行 (1+ε の実装) は，関数が 1 つになったので次に差し替える．24-29 行の ε の測定値と
「健全性に影響しない」の説明は残す．

````markdown
**実装:** `ExpandedNode::front_thresholds` (`search/expansion.rs`)．φ/δ 統一で次を計算する:

```
(thφ, thδ) = (thpn, thdn) if OR else (thdn, thpn)

child_thφ = min(thφ, second_φ + second_φ/8 + 1)   // 1+ε 子 φ 閾値 (ε=1/8)

others    = rest_sum + deferred_delta              // 先頭以外の δ の和 + 待たせている手の分
if 先頭の子が sum_mask 対象: others += rest_max    // 最大値の側の分も必ず上乗せされる
child_thδ = max(0, thδ - others)
```

- `deferred_delta` は，待たせている手 8 手につき 1 (1 手でもあれば最低 1)．
- `rest_sum` / `rest_max` は §[4.1](proof-disproof-numbers.md) の δ 集約を，先頭の子を除いて
  とったもの．
````

54-75 行 (TCA の実装) は，会計の仕方が変わったので次に差し替える．

````markdown
**実装:** `search_node` / `read_front_child` (`search/mod.rs`) と `SearchResult::widen_to_enter`
(`search_result.rs`)．`widening` は，閾値を広げて読んでいる段数を表す:

```
// search_node の入口
widening_on_entry = widening
if has_stale_child: widening += 1     // 今より浅いところで書かれた記録を使った子がある

// 各反復
if widening > 0: (thpn, thdn) を (pn + 1, dn + 1) 以上へ広げる   // 積み上がらない
read_front_child(...)                 // 初めての局面に着いたら widening -= 1
if widening_on_entry > 0 && widening == 0: 戻る

// 出口
widening = min(widening_on_entry, widening)
```

- `widening` を減らすのは，子が初めての局面だったとき．終局や budget 切れで積まれなかった子でも
  減らす．減らし忘れると閾値を広げすぎ，探索量が膨らむ．
- 古い値を使った子かどうか (`has_stale_child`) は，置換表の記録が今より浅いところで書かれた
  ものかで決まる (`Bounds::stale`)．
````

| 行 | 直した後 |
|---|---|
| 78 | `inc_flag のスコープ内でのみ` → `widening が残っている間だけ` |
| 96 | `search_impl_root` → `search_node` |

### A-6. `proof-disproof-numbers.md`

| 行 | 直した後 |
|---|---|
| 18 | `current_result` / `recalc_delta` → `ExpandedNode::result` / `tally_rest` |
| 24, 26 | `sum_delta_except_best` / `max_delta_except_best` → `rest_sum` / `rest_max` |
| 32 | `front_sum_mask` → 置換表から引いた子の `sum_mask` |
| 60-62 | `look_up_parent` → `known_parent`，`apply_delta_hand` → `shift_hand` |
| 64, 65 | `ProofHandSet` → `proof_hand`，`DisproofHandSet` → `refutation_hand` |

35-47 行 (4.2 節) は，手順と対象の子が変わったので次に差し替える．

```markdown
### 4.2 合流による二重計上の補正 (DAG)

**出典:** 置換表に親を覚えておき，分かれ目を探す方法は長井歩の df-pn の研究による．影響が
小さい所で打ち切る条件は KomoringHeights を参考にした．

**実装:** `correct_double_count` (`search/double_count.rs`)．`search_node` の入口で毎回行う
(`no_dag()` env でのみ無効化; 既定で有効)．

1. 先頭の子の局面へ以前どこから来たかを，置換表の親の記録 (`known_parent`) で 1 手ずつ
   さかのぼる．
2. さかのぼった先が**現在の探索パス上の先祖**に当たれば，そこを 2 つの経路の分かれ目とみなす．
3. 分かれ目のノードで，今の経路へ進む子と，もう一方の経路へ進む子の両方の `sum_mask` を落とす
   → δ を和でなく最大値でまとめる．
4. 途中で pn/dn が大きく増えるとき (1 手で 6 を超える) は，増えた分はほかの手から来ており
   影響が小さいので補正しない．
```

### A-7. `initial-heuristics.md`

関数名は変わっていない．消えた変数名 `drop_bonus` と，表の書き方だけを直す．

| 行 | 直した後 |
|---|---|
| 22 | 条件 `攻め支援 (駒打ちは +1) > 受け支援`，調整 `dn += U` |
| 23 | 条件 `上に当たらず，金/銀を取る王手`，調整 `dn += U` |
| 24, 25 | 1 行にまとめる: 条件 `どちらにも当たらない王手`，調整 `pn += U` |
| 33 | `良い逃げ (攻め支援 < 受け支援，合駒は受け支援 +1)` |

表の下に足す: `金/銀を取る王手の判定は，今は後手が攻めるときしか当たらない (#565)．`

### A-8. `transposition-table.md`

| 行 | 直した後 |
|---|---|
| 57-66 | `look_up_parent` → `known_parent`，`apply_delta_hand(parent_hand, entry_hand, child_hand)` → `shift_hand(parent_hand, 記録の hand, 引く hand)`．戻り値は `KnownParent { key_hand, pn, dn }` |
| 76 | `collect_garbage` → `thin_out` |
| 78 | `hashfull ≥ 0.5` → `半分以上埋まったとき (is_crowded)`，`emplace` → `open_node`，`4096 build` → `4096 ノード` |
| 79, 80 | `約 20,000 エントリを stride サンプリング` → `約 16,000 (1<<14) エントリを等間隔に集め`，`下位 50%` → `中央値以下` |

84-103 行 (6.7 節) は方式が変わった (generation GC をやめた) ので，次に差し替える．

```markdown
### 6.7 千日手テーブルの 2 面交代 (長手数対応)

**出典:** 局面の表と，経路を鍵にした千日手の表を分ける構成は KomoringHeights を参考にした．

千日手 (循環) 由来の**経路依存**結果は，主 TT (局面キー) でなく **経路ハッシュ (`path_key`)
をキーとする専用テーブル** `RepetitionTable` (`tt/mod.rs`) に記録する
([loop-ghi.md §7.1](loop-ghi.md))．**大きさの決まった表**を半分ずつ「新しい方」と「古い方」に
分けて使い，メモリを bound する:

- 書き込みは必ず新しい方へ行う．新しい方が半分埋まったら，古い方を空にして役割を入れ替える．
  どの記録も少なくとも 1 回の入れ替えを生き延び，件ごとの世代や詰め直しは要らない．
  (初期の実装は無制限 `FxHashMap` で，ミクロコスモス級 1525 手の探索で OOM した)
- **健全性**: 記録が失われても**再探索**が増えるだけで，誤った不詰は生じない (千日手の正しさは
  `path_depths` の on-path 検出が独立に担保する; [loop-ghi §7.1](loop-ghi.md))．
- **サイズ**: 既定は主 TT と同数 (1 エントリ 16 byte)．`REPSIZE` env で調整可．
```

節の名前が変わるので，`index.md` 33 行の `generation GC で bound される` を
`大きさの決まった表で bound される` に，`loop-ghi.md` 27-29 行の `固定サイズの open-addressing +
generation ベース GC` を `大きさの決まった表 (2 面交代)` に合わせる．

### A-9. `loop-ghi.md`

| 行 | 直した後 |
|---|---|
| 22 | `循環子の検出 (does_have_old_child) は TCA の inc_flag も駆動する` → `今より浅いところで書かれた記録を使った子 (has_stale_child) は TCA の閾値の拡張を起こす` |
| 29, 30 | `make_unknown にフォールスルーして` → `局面の記録だけで答え，` |
| 73 | `set_repetition が` → `TranspositionTable::store が` |

### A-10. `move-ordering-and-pv.md`

| 行 | 直した後 |
|---|---|
| 10 | `compare_results` → `SearchResult::preference` |
| 14, 15 | 1 項にまとめる: `結論が出た子どうし — 詰みは手数，不詰は千日手で戻る先の深さ (ふつうの不詰は最も深い扱い) で測り，OR は小さい方，AND は大きい方を優先` |
| 17 | `LocalExpansion 側` → `ExpandedNode 側` |
| 89, 104 | `DEPTH_MAX` → `MateLen::UNLIMITED` |
| 100 | `MateLen::sub は下限 0 で saturate する` → `MateLen::shorter_by は 0 の 1 つ下 (BELOW_ZERO) で止まる` |
| 109 | `39te 17,545,528 nodes` → `39te 17,352,230 nodes` |

87 行の `KH SearchMainLoop 相当` は KomoringHeights 側の名前なので残す．

### A-11. `aigoma-optimization.md`

| 行 | 直した後 |
|---|---|
| 8 | 節の名前を `似た手の後回し (deferral)` にする |
| 10 | `KomoringHeights v0.5.0 (合駒の遅延展開) を参考にした` |
| 15 | `assign_chains` / `OpenChains` (`movegen/deferral.rs`) |
| 20 | `成/不成ペア (歩・角・飛と，成らずに残る利きが 1 マスの段へ進む香)`．玉方の移動も対象 |
| 21-25 | 下の文に差し替える |
| 34 (図) | `DelayedMoveList へ chain 化` → `列にまとめる` |
| 36, 38 | 図の `chain head から 1 手ずつ` → `列の先頭から 1 手ずつ`，`prev 未解決?` → `列に結論の出ていない手がある?` |
| 94, 95, 98 | `len.add(1)` → `len.longer_by(1)`，`len.sub(1)` → `len.shorter_by(1)`，`r.len().sub(2)` → `r.len().shorter_by(2)` |
| 96 | `step_best_child` → `front_len` (先頭の子へ渡す残り手数) |
| 97 | `current_result` → `ExpandedNode::result` |
| 100 | `LocalExpansion.chain_sqs` → `ExpandedNode.free_interpositions` |
| 101, 102 | `DEPTH_MAX` → `MateLen::UNLIMITED` |

21-25 行の差し替え:

```markdown
- **列**: 似た手に同じ列の番号を付ける (`assign_chains`)．
  - 同じマスへの合駒どうし．
  - 攻め方がただで取れて，逆王手にもならない合駒どうし (マスが違ってもよい; **中合い対称性**)．
- **待たせ方** (`OpenChains::is_waiting`): 同じ列の前の手に結論が出ていなければ，その手を候補に
  入れない．前の手に結論が出たら，`record_front` が列の続きを候補に入れる
  (`admit_waiting_after`)．
```

### B. 書き直しの前から現行コードに無かったもの

`hand_gte_forward_chain` の定義は 9de76342 (2026-06-23) で消えた．優越の判定はどこも，駒種ごとの
枚数を比べる `hand_gte` だけである．`look_up_pn_dn` と `REMAINING_INFINITE` も無い．

| 文書 | 行 | 直した後 |
|---|---|---|
| `index.md` | 84 | #14 `forward-chain 持ち駒代替` の行を消し，以降の番号を詰める |
| `proof-disproof-numbers.md` | 58 | `hand_gte / hand_gte_forward_chain` → `hand_gte` |
| `transposition-table.md` | 28-36 | 6.2 節の中身を `前方利きの駒 (歩・香・飛) の代替を認める拡張は，現行コードには無い (記録は git 履歴)．` の 1 文にする (節番号は残す) |
| `transposition-table.md` | 64 | `hand_gte_forward_chain` → `hand_gte` |
| `loop-ghi.md` | 54 | `hand_gte_forward_chain(ancestor_hand, child_hand)` → `hand_gte(ancestor_hand, child_hand)` |
| `loop-ghi.md` | 36-44, 66-69 | 下の文に差し替える |
| `aigoma-optimization.md` | 69 | `持ち駒優越と forward-chain 代替` → `持ち駒優越`，参照を `§6.1` だけにする |

`loop-ghi.md` 36-44 行の差し替え:

```markdown
手数の予算が尽きて打ち切った不詰を，手数によらない不詰として TT に書くと，より長く読めば
詰む局面を「不詰」と固定してしまう．

- 不詰は「**何手以内では詰まないか**」(`disproven_len`) を付けて記録する．引くときは，
  求める手数が `disproven_len` 以下のときだけ不詰として使う．それより長い手数を求められたら
  読み直す．
- 深さの上限 (`UNLIMITED_PLIES`) に達したときは，root へ戻る千日手とみなして打ち切り，局面の
  不詰としては記録しない．
```

66-69 行の差し替え: `旧版は深さ制限由来の不詰の深さを nm_remaining で個別に伝えていた．今は TT
エントリの proven_len / disproven_len ([TT §6.3](transposition-table.md)) が同じ役割を持つ．`

## 直さないもの

- **コード側の説明**: `search/mod.rs:477-478` の `generation GC` と `24 byte/entry`，
  `tt/entry.rs:40` の `apply_delta_hand`，`tests.rs:83` の `hand_gte_forward_chain` も古い．
  `rust/` の変更なので `reviews/` の対象外．別の変更で直す (crate の版上げが要る)．
- **確かめていない数値**: `aigoma-optimization.md` 103 行の `29te 9,288 / 39te 4,272,957 node`
  (最短を求めない設定のノード数) は，今の版で測り直していないので触れない．
- 日時の付いた測定値 (採用時の削減率など) は当時の記録なので残す．

## Risk

文書だけの変更で，動作は変わらない．誤りがあると，読んだ人が無い関数を探すことになる．
適用したあとに，A-0 の古い名前が `docs/` と `CLAUDE.md` に残っていないことを検索で確かめる．
