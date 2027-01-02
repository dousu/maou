# 探索アーキテクチャ

統一探索本体 `mid` (実体は `search/mod.rs` の `run_search_at_len` / `search_node`) は，
df-pn を φ/δ に統一した深さ優先探索を，root で閾値を段階的に拡大しながら実行する単一エンジンである．

### 2.1 Df-Pn (Nagai 2002)

**出典:** Nagai & Imai, "df-pn Algorithm Application to Tsume-Shogi" (IPSJ Journal 43(6), 2002);
Nagai, "Df-pn Algorithm for Searching AND/OR Trees" (Ph.D. Dissertation, UTokyo, 2002)

AND/OR 木を証明数 (pn)・反証数 (dn) に基づいて深さ優先で探索する．各ノードに pn/dn の閾値を
設定し，閾値を超えた時点で親へ復帰する (= 深さ優先で最有望部分木に資源を集中する)．

- **OR ノード** (攻め方手番): `pn = min(child_pn)`, `dn = sum(child_dn)`
- **AND ノード** (守備方手番): `pn = sum(child_pn)`, `dn = min(child_dn)`

```
    OR node (attacker)              AND node (defender)
    pn=1, dn=5                      pn=5, dn=1
   /    |    \                     /    |    \
 AND   AND   AND                 OR    OR    OR
 pn=3  pn=1  pn=2              pn=2  pn=1  pn=2
 dn=2  dn=1  dn=2              dn=1  dn=3  dn=2

 pn = min(3,1,2) = 1            pn = sum(2,1,2) = 5
 dn = sum(2,1,2) = 5            dn = min(1,3,2) = 1
```

OR ノードでは pn 最小の子を選択 (最も証明しやすい王手を優先)，AND ノードでは dn 最小の子を選択
(最も反証しやすい応手 = 最善の受けを優先) して再帰する．`pn=0` で詰み証明，`dn=0` で不詰確定．

#### root の向き (攻め方の指定)

OR / AND の判定は全て `board.turn == self.attacker` の**相対判定**であり，
`depth % 2` のような絶対位置依存は無い．したがって攻め方をどちらに置くかは
`solve_report_impl` の 1 行 (`self.attacker = ...`) だけで決まる．

- **既定 (攻め方向)**: 攻め方 = root の手番．root は **OR ノード**で，
  「手番側が詰ませられるか」を解く．詰み手数は**奇数**．
- **`set_defensive(true)` (受け方向)**: 攻め方 = root の手番の相手．root は
  **AND ノード**で，「**手番側が詰まされるか**」を解く．詰み手数は**偶数**で，
  PV の初手は受け方 (root 手番側) の最長抵抗手になる．
  公開 API は `solve_tsume_defense`．用途は MCTS の被詰み検出
  ([position-search §8.5](../position-search/index.md))．

受け方向 root で注意が要る箇所は 3 つ — いずれも「AND ノード = 王手されている」
という暗黙の前提に由来する (**受け方向 root は王手中とは限らない**):

1. **無駄合いフィルタ** (`search/pv.rs`) は「王手中の AND ノードゆえ駒打ちは
   合駒」を前提にする．非王手 root で適用すると全防御が無駄合い扱いされ
   「受けなし = 詰み」の**偽証明**になり得るため，`is_in_check` で条件付ける．
2. **`find_shortest` の最短下限**は攻め方向 1 / 受け方向 2 (手数の偶奇)．
3. **TT を solve 間で再利用する場合**，TT の `hand` は「攻め方持駒」の意味を
   持つので **attacker 色をキーに含めない限り unsound** になる
   (現状は solve ごとに TT を再確保するので未発生)．

### 2.2 φ/δ 統一表現

実装は OR/AND を場合分けせず **φ (phi) / δ (delta)** に統一して扱う．この φ/δ 統一表現と
それに伴う集約 (§4) は KomoringHeights で実装されている形式に基づく．手番側から見て:

| ノード | φ (= 0 で手番側の勝ち) | δ (= 0 で手番側の負け) |
|--------|----------------------|----------------------|
| OR (攻め方) | pn | dn |
| AND (守備方) | dn | pn |

集約は **φ(n) = min 子 δ**，**δ(n) = Σ 子 φ** に統一される (§2.1 の OR/AND 公式と等価)．
- `ExpandedNode::result` (`search/expansion.rs`): φ==0 → 手番 win (OR=詰み proven / AND=逃れ disproven)，
  δ==0 → 手番 lose (OR=不詰 disproven / AND=詰み proven)，いずれでもなければ unknown．
- δ の総和は **二重計数除去 (`sum_mask`)** の対象となり，DAG 合流する子は sum でなく max で
  集約される (詳細 [proof-disproof-numbers.md §4](proof-disproof-numbers.md))．

`SearchResult` は φ/δ に加えて **mate length** (proven_len / disproven_len) を保持する
**len-aware** 表現であり，最短手順保証・cross-hand 集約の健全性に用いる
([transposition-table.md §6.3](transposition-table.md))．

### 2.3 反復深化: root 閾値成長

df-pn の反復深化は **深さ制限の増加ではなく閾値 (threshold) の増加**で行う (Nagai 2002)．
root の探索 (`search_node` を深さ 0 から呼ぶ) を `thpn = thdn = 0` から呼び，未解決なら閾値を引き上げて
再呼び出しするループ (`search/mod.rs`):

```
thpn = thdn = 0;  cap = K_INFINITE_PN_DN - 1
loop:
    if nodes >= max_nodes || timed_out: break
    result = search_node(tt, board, thpn, thdn)
    if result.pn == 0 || result.dn == 0: break        // 詰み or 不詰 確定
    if result.pn >= INF || result.dn >= INF: break
    thpn = max(thpn, ⌊result.pn × 1.7⌋ + 1), clamp ≤ cap
    thdn = max(thdn, ⌊result.dn × 1.7⌋ + 1), clamp ≤ cap
```

- **root expansion 持続**: root のノード展開 (`open_node`) は反復間で `expansion_stack[0]` に
  **持続**させる．子の results / 選択 idx / sum_mask / 除外情報が反復跨ぎで累積し，
  再探索コストを抑える (root 持続反復深化)．
- **必ず増加**: 返り値は `pn ≥ 1` かつ `pn ≈ thpn` なので閾値は単調増加し，停滞しない
  (打ち切りは budget / timeout がループ冒頭で担う)．
- **乗率 1.7×**: 1 反復あたりの探索量を確保しつつ過剰深掘りを避ける係数 (1+ε 的拡大の root 版)．

### 2.4 1 ノードの探索 (`search_node`)

各ノードは「展開 (build) → φ/δ 集約 → 子閾値計算 → 最有望子へ再帰 → backup」を
閾値超過まで繰り返す．主要関数 (`search/mod.rs`):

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

### 2.5 全体フロー

```mermaid
flowchart TD
    A[solve_tsume] --> B[DfPnSolver 構築]
    B --> C[open_node で root: 一度だけ展開し expansion_stack0 に持続]
    C --> T0{root terminal?}
    T0 -->|王手なし=不詰 / 受けなし=詰み| R[即結果]
    T0 -->|no| L[反復深化 root loop]
    L --> S[search_node: thpn/thdn]
    S --> Q{pn==0 or dn==0?}
    Q -->|yes| TT[root 結果を TT 格納]
    Q -->|no| G{budget/timeout?}
    G -->|yes| TT
    G -->|no| U[thpn,thdn を 1.7x 拡大]
    U --> S
    TT --> PV{pn==0 詰み?}
    PV -->|yes| V[PV 復元: verify_proof + build_pv]
    PV -->|no| N[NoCheckmate / Unknown]
    V --> CM[Checkmate moves / CheckmateNoPv]
    R --> END[TsumeResult]
    CM --> END
    N --> END
```

### 2.6 旧アーキとの差異

| 旧 (二エンジン期，~v0.55) | 現行 (統一 mid) |
|---|---|
| Phase 1 Best-First PNS (arena) + Phase 2 IDS-dfpn | **単一 `mid` 再帰** (`search_node`) |
| 深さ制限 IDS (depth 2→4→8→…) | **閾値成長による反復深化** (root 1.7×) |
| Frontier Variant (PNS→局所 MID) | 廃止 (閾値飢餓は TCA + 子閾値設計で対処) |
| solve() レベル warmup | 廃止 (root 持続反復深化が proof を累積) |
| 二エンジン間の TT 転写 / 清掃 | 単一 TT を反復間で保持 |
