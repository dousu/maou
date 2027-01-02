# ループ・GHI 対策

詰将棋の探索木は転置 (DAG) と千日手 (循環) を含むため，同一局面が異なる経路で異なる結果を
持ちうる (GHI 問題)．本節は循環検出・経路依存反証の健全な扱い・dominance 枝刈りを扱う．

### 7.1 GHI と千日手 (Kishimoto & Müller 2004/2005)

**出典:** Kishimoto & Müller, "A solution to the GHI problem for depth-first proof-number search"
(Information Sciences 175.4, 2005)

GHI (Graph History Interaction): 千日手のような繰り返し判定は**経路に依存する**ため，ある経路で
得た反証が別の経路では無効になりうる．これを無視して反証を局面キーで TT に書くと，別経路で
過剰適用して偽の不詰 (false NoMate) を生む．

**実装:** 探索パス上の局面検出と `repetition` 結果の伝播 (`search/expansion.rs`,
`search_result.rs`)．

- 探索パス上の局面深さは `path_depths` で保持し，子が path 上の先祖を指す場合に循環と判定する．
- 循環を含む結果は `SearchResult::make_repetition(.., repetition_start)` で表現し，
  `repetition_start < depth` のとき (= 自分より浅い循環) のみ親へ伝播する (GHI soundness)．
- 千日手由来の結果は局面キーの通常エントリとして確定させず，循環の起点情報を保つ．
- 今より浅いところで書かれた記録を使った子 (`has_stale_child`) は TCA の閾値の拡張を起こす
  ([threshold-control.md §3.2](threshold-control.md))．

**千日手テーブル (`RepetitionTable`, `tt/mod.rs`)**: 千日手由来の経路依存結果は，局面キー
(board_key) の通常 TT でなく **経路ハッシュ (`path_key`) をキーとする専用テーブル**へ記録する
(経路非依存な proven/disproven Final へは昇格させない — §7.5)．このテーブルは **大きさの決まった表
(2 面交代)** で管理する ([transposition-table.md §6.7](transposition-table.md))．
記録が失われても健全性は保たれる: rep 表を引けなかった場合 `look_up` は
局面の記録だけで答え，**再探索**するだけで (千日手の正しさは上記 `path_depths` の
on-path 検出が独立に担保する)，誤った不詰は生じない．超長手数詰将棋 (ミクロコスモス級 1525 手)
では経路数が膨大なため，大きさを決めておかなければテーブルが青天井に膨張して OOM する．

### 7.2 経路依存反証の scope 化 (horizon disproof)

手数の予算が尽きて打ち切った不詰を，手数によらない不詰として TT に書くと，より長く読めば
詰む局面を「不詰」と固定してしまう．

- 不詰は「**何手以内では詰まないか**」(`disproven_len`) を付けて記録する．引くときは，
  求める手数が `disproven_len` 以下のときだけ不詰として使う．それより長い手数を求められたら
  読み直す．
- 深さの上限 (`UNLIMITED_PLIES`) に達したときは，root へ戻る千日手とみなして打ち切り，局面の
  不詰としては記録しない．

旧版の depth-limited disproof 格納閾値や refutable disproof エントリは，この scope 化に統合・
代替された (記録は git 履歴)．

### 7.3 visit-history dominance (maou 独自)

**実装:** `dom_path` (`path_stack.rs`)．常時有効．

子展開時に `(child_pos_key, child_hand)` が現在の探索パス上の先祖に**持ち駒支配されている**
場合 (同一 `board_key` で `hand_gte(ancestor_hand, child_hand)` 成立) を，
循環と同様の**経路依存不詰**として枝刈りする．

- **健全性の根拠:** 攻め方が同じ盤面を「より少ない (または等価以下の) 持ち駒」で再訪している
  なら，過去のより有利な状態でも詰められなかった事実から，現在も詰められないと健全に推論できる．
- chain 合駒で持ち駒の多様性が指数爆発する局面の枝刈りに効く
  ([aigoma-optimization.md](aigoma-optimization.md))．
- 経路依存反証として扱われるため永続 TT エントリを汚染しない (§7.2 と整合)．発火回数は
  診断カウンタ `dom_fires` で計測する．

### 7.4 len-aware による不詰深さの扱い

旧版は深さ制限由来の不詰の深さを `nm_remaining` で個別に伝えていた．今は TT
エントリの `proven_len` / `disproven_len` ([TT §6.3](transposition-table.md)) が同じ役割を持つ．

### 7.5 verify 内 GHI (経路依存 None の memo 禁止) と STRICT verify の権威化

**前提 (探索側の不変条件)**: 千日手由来の結論は `TranspositionTable::store` が rep flag + path_key 別
テーブルへ隔離し，proven/disproven Final に昇格しない (§7.1)．この設計により「**TT の Final
= 経路非依存な真の結論**」が不変条件として成立し，TT lookup の proven 無条件返却は健全である
(KH と同構造)．過去に「proven エントリの cross-branch 再利用が偽証明を生む」と疑われた事例も，
子局面の個別 solve により探索側は健全と確認された — 実バグは以下の verify 側にあった．

**verify 内 GHI**: `verify_proof` は path 上の祖先と一致した子を千日手 (受け方脱出) として
`None` で拒否する．この None は**その経路でのみ有効**な経路依存結果であり，これを経路非依存の
`memo` に書き込むと汚染になる: 証明候補が祖先へ戻る**循環近傍** (例: 王 3h↔2i・飛 3g↔2g の
4-ply 循環) を先に訪れた文脈で書かれた None が残り，以後**本物の証明線**の verify が
memo=None を引いて root まで連鎖 → **偽 Unknown** (偽証明ではなく検証の偽陰性)．探索順序
(閾値等) で「どの文脈が先に verify するか」が変わるため order-dependent に露出する．

- **対策 (dep 伝播; §7.1 の `repetition_start < depth` ゲートと同型)**: 各再帰が「結果が依存
  した最浅の path index」を `dep_out` で親へ返す．None は依存が自 subtree 内で閉じた場合のみ
  memo し，祖先依存の None (と budget 枯渇 None) は memo せず別文脈で再検証させる．**Some は
  常に memo 可** — Some の導出木には循環拒否が入り込めない (AND は任意の None で None 化し，
  OR の None 候補は Some を支えない) ため構成的に経路非依存である．
- **STRICT verify の権威化 (多層防御)**: `solve_impl` は `verify_proof`
  ([move-ordering-and-pv.md §9-b.1](move-ordering-and-pv.md)) を**最終権威**とし，**STRICT
  VERIFY が `Some(d)` を返したときのみ `Checkmate` を返す**．`None` (万一の偽証明 / verify
  budget 不完全) は偽の詰みを返さず `Unknown` を返す (**soundness > completeness**)．これに
  より閾値チューニングは健全性に影響しない (効率のみ; [threshold §3.1](threshold-control.md))．
  verify の実行コストは 2-tier 化で削減されている ([move-ordering-and-pv.md §9-b.1](move-ordering-and-pv.md))．

### 7.6 探索パスの在否フィルタ (長手数対応)

**実装:** `PresenceFilter` (`path_stack.rs`)．常時有効．

§7.1 の千日手検出 (`path_depths`) と §7.3 の dominance (`dom_path`) は，子局面を作るたびに
探索パス上の先祖を照合する．パスは連続配列で持ち，逆順の線形走査で調べる．数十手の問題では
これで十分速いが，走査の長さは手数に比例して伸び，照合の大半は「パス上に無い」ことを端まで
読んで確かめるだけである．ミクロコスモス (1525 手) では探索時間の約 3 割を占めた．

そこで両スタックに，キーをスロットごとに数える計数フィルタ (計数 Bloom filter のハッシュ関数を
1 個にした形; Fan et al. 2000) を持たせる．「パス上に無い」は 1 回の読み出しで答え，
「あり得る」ときだけ従来の走査で確かめる．

- **結果が変わらない根拠:** push で +1，pop で −1 するため，パス上にあるキーのスロットは必ず
  1 以上になる (偽陰性は無い)．別のキーとの衝突 (偽陽性) は走査が 1 回増えるだけである．
  したがって判定・手順・ノード数は変わらず，健全性にも影響しない．
- **大きさ:** `u16` × 16,384 スロットで 1 枚 32 KB，ソルバー 1 個あたり 2 枚で 64 KB．
  キーは Zobrist hash なので下位 bit をそのままスロット番号に使う．パス長 1,500 でも偽陽性は
  1 割弱に収まる．

設計で選んだこと:

| 選んだ形 | 採らなかった形と理由 |
|---|---|
| `clear` は残った先祖の分だけを戻す | フィルタ全体を毎回消すと，小さい solve を何度も呼ぶ leaf-mate (50 ノード/局面) が約 6% 遅い |
| スタックごとに 1 枚ずつ持つ | `position_key` の 1 枚で両方を省く形は，速さの差がばらつきの範囲内 (86.7s と 86.3s)．`path_stack.rs` の中に閉じる形を優先した |
| 16,384 スロット | 4,096 では 97.0s，8,192 では 89.6s，16,384 では 86.3s (ミクロコスモス) |

効果 (1 スレッド，Xeon 2.3GHz):

| 対象 | 変更前 | 変更後 |
|---|---|---|
| ミクロコスモスの詰み発見 (3 回平均) | 154.3s | 87.5s |
| 39 手詰 (3 回平均) | 65.5s | 65.3s (差なし) |
| leaf-mate 相当 8,256 局面 (5 回の中央値) | 27.2us/局面 | 27.1us/局面 (差なし) |

効果の表は maou_shogi 5.14.4 と，フィルタを入れたコードの比較である．「設計で選んだこと」の
数値は，形を決めたときの 5.14.3 での計測．どちらも外部クレート 3 つ (`rustc-hash` /
`arrayvec` / `thiserror`) を同じ働きの簡易版に置き換えたビルドで測った．
