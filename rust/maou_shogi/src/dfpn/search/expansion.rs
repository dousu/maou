//! 展開したノード 1 つ分の状態 ([`ExpandedNode`])．
//!
//! 子の結果を良い順に並べておき，そこから次のものを求める．
//! - どの子を次に読むか (先頭の子)．
//! - このノードの pn/dn．手番側から見た値で扱うと攻め方と玉方で式が揃うので，攻め方の
//!   ノードでは φ=pn, δ=dn，玉方のノードでは φ=dn, δ=pn と読み替える (df-pn の標準的な
//!   書き方)．φ は先頭の子の値，δ は子の値をまとめたものになる．
//! - 先頭の子をどこまで読んだら戻るか (閾値)．
//!
//! δ のまとめ方は，基本は和である．ただし，互いに独立とみなせない子 (合流する子や，よく似た
//! 子) を和で数えると難しさを重ねて数えてしまうので，そうした子どうしは最大値でまとめる．
//! この和と最大値の使い分けと，まだ候補に入れていない手を δ に少しだけ上乗せする工夫は，
//! KomoringHeights を参考にした．
//!
//! 指し手の生成や置換表を引く処理は持たない (呼び出し側の [`super`] が行う)．

use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::dfpn::mate_len::MateLen;
use crate::dfpn::movegen::deferral::NO_CHAIN;
use crate::dfpn::proof_hand;
use crate::dfpn::search_result::{
    clamp_pn_dn, BitSet64, Depth, Hand, PnDn, SearchAmount, SearchResult, K_INFINITE_PN_DN,
};
use crate::dfpn::tt::TtContext;
use crate::moves::Move;

/// δ がこの値以上の子は，和ではなく最大値でまとめる．大きな値どうしを足して無限大へ
/// 届かせないため (1 局面の合法手は 593 手までなので，これ未満の和は届かない)．
pub(super) const TOO_LARGE_TO_SUM: PnDn = K_INFINITE_PN_DN / 1024;

/// `HAND` 計装: 指定 sfen prefix のノードの final hand (proof/disproof) を dump (診断専用)．
fn dump_hand(board: &Board, proven: bool, hand: &[u8; crate::types::HAND_KINDS]) {
    if let Some(prefix) = super::hand_prefix() {
        let sfen = board.sfen();
        if sfen.starts_with(prefix.as_str()) {
            let kind = if proven { "proof" } else { "disproof" };
            // hand 順: 歩 香 桂 銀 金 角 飛 (hand_index)．
            eprintln!(
                "HAND {} P{} L{} N{} S{} G{} B{} R{} sfen={}",
                kind, hand[0], hand[1], hand[2], hand[3], hand[4], hand[5], hand[6], sfen
            );
        }
    }
}

/// `HAND` 計装の子内訳版: 指定 sfen prefix のノードで集約前の各子 (move + 子 hand) を dump．
/// proof/disproof hand 再帰の駒種差 (R vs G) がどの子由来かを特定するため．
fn dump_hand_child(board: &Board, m: Move, hand: &[u8; crate::types::HAND_KINDS]) {
    if let Some(prefix) = super::hand_prefix() {
        if board.sfen().starts_with(prefix.as_str()) {
            eprintln!(
                "HAND   child {} P{} L{} N{} S{} G{} B{} R{}",
                m.to_usi(),
                hand[0],
                hand[1],
                hand[2],
                hand[3],
                hand[4],
                hand[5],
                hand[6]
            );
        }
    }
}

/// 1 ノードの子の一覧．どの列も，同じ添字が同じ子を指す (`order` を除く)．
#[derive(Default)]
pub(crate) struct Children {
    pub(super) moves: Vec<Move>,
    /// 指し手の見込み．探索の結果が同点の子を並べるのに使う．
    pub(super) evals: Vec<i32>,
    /// 子の局面の，置換表での引き方．
    pub(super) contexts: Vec<TtContext>,
    pub(super) results: Vec<SearchResult>,
    /// 後回しの列の番号 ([`crate::dfpn::movegen::deferral`])．
    pub(super) chains: Vec<u8>,
    /// 候補に入っている子の添字．[`ExpandedNode`] が良い順に保つ．
    pub(super) order: Vec<u32>,
}

impl Children {
    /// 確保した領域を残したまま空にする．
    pub(super) fn clear(&mut self) {
        self.moves.clear();
        self.evals.clear();
        self.contexts.clear();
        self.results.clear();
        self.chains.clear();
        self.order.clear();
    }

    /// 子を良い順に並べる鍵 (小さいほど先)．
    #[inline]
    fn rank(&self, child: u32, or_node: bool) -> ((PnDn, PnDn, i32, SearchAmount), i32) {
        let child = child as usize;
        (self.results[child].preference(or_node), self.evals[child])
    }
}

/// 展開したノード．
pub(crate) struct ExpandedNode {
    or_node: bool,
    /// このノードで使える残り手数．
    len: MateLen,
    /// 盤面の鍵と攻め方の持ち駒．
    key_hand: (u64, Hand),
    children: Children,
    /// δ を和でまとめる子 (それ以外は最大値でまとめる)．
    sum_mask: BitSet64,
    /// 先頭以外の候補のうち，和でまとめる子の δ の合計．
    rest_sum: PnDn,
    /// 先頭以外の候補のうち，最大値でまとめる子の δ の最大．
    rest_max: PnDn,
    /// 今より浅いところで書かれた記録を使った子があるか．
    has_stale_child: bool,
    /// 取り返されるだけで手数を稼ぐ合駒のマス (玉方のノードだけ)．
    free_interpositions: Bitboard,
}

impl ExpandedNode {
    /// 子の一覧からノードを作る．`children.order` は候補に入れる子 (順不同でよい)．
    pub(super) fn new(
        or_node: bool,
        len: MateLen,
        key_hand: (u64, Hand),
        mut children: Children,
        sum_mask: BitSet64,
        has_stale_child: bool,
        free_interpositions: Bitboard,
    ) -> Self {
        debug_assert!(!children.order.is_empty(), "候補の無いノードは作らない");
        // 鍵まで同じ子は，手の並び順を保つ．
        let mut order = std::mem::take(&mut children.order);
        order.sort_by_key(|&child| children.rank(child, or_node));
        children.order = order;
        let mut node = ExpandedNode {
            or_node,
            len,
            key_hand,
            children,
            sum_mask,
            rest_sum: 0,
            rest_max: 0,
            has_stale_child,
            free_interpositions,
        };
        node.tally_rest();
        node
    }

    /// 子の一覧を取り出す (領域を使い回すため)．
    pub(super) fn into_children(self) -> Children {
        self.children
    }

    pub(super) fn is_or_node(&self) -> bool {
        self.or_node
    }
    pub(super) fn key_hand(&self) -> (u64, Hand) {
        self.key_hand
    }
    pub(super) fn has_stale_child(&self) -> bool {
        self.has_stale_child
    }

    // ---- 先頭の子 (次に読む子) ----
    #[inline]
    fn front(&self) -> usize {
        self.children.order[0] as usize
    }
    #[inline]
    pub(super) fn front_move(&self) -> Move {
        self.children.moves[self.front()]
    }
    #[inline]
    pub(super) fn front_context(&self) -> TtContext {
        self.children.contexts[self.front()]
    }
    #[inline]
    pub(super) fn front_result(&self) -> SearchResult {
        self.children.results[self.front()]
    }

    /// 先頭の子へ渡す残り手数．
    #[inline]
    pub(super) fn front_len(&self) -> MateLen {
        super::child_len(&self.free_interpositions, self.front_move(), self.len)
    }

    // ---- φ と δ ----
    #[inline]
    fn phi(&self) -> PnDn {
        self.front_result().phi(self.or_node)
    }

    /// 後回しにしている手の分の δ．8 手につき 1，1 手でもあれば最低 1．
    ///
    /// まだ読んでいない手が残っていることを δ に表し，読んだ子がすべて片付いただけで
    /// 結論を出さないようにする．
    #[inline]
    fn deferred_delta(&self) -> PnDn {
        // 結論の出ている子は列の途中で候補へ二重に入ることがあるので，差は負になりうる．
        match self
            .children
            .moves
            .len()
            .saturating_sub(self.children.order.len())
        {
            0 => 0,
            waiting => (waiting as PnDn / 8).max(1),
        }
    }

    fn delta(&self) -> PnDn {
        let front = self.front();
        let front_delta = self.children.results[front].delta(self.or_node);
        let (sum, max) = if self.sum_mask.test(front) {
            (self.rest_sum.saturating_add(front_delta), self.rest_max)
        } else {
            (self.rest_sum, self.rest_max.max(front_delta))
        };
        clamp_pn_dn(
            sum.saturating_add(self.deferred_delta())
                .saturating_add(max),
        )
    }

    /// (φ, δ) を (pn, dn) へ，またはその逆へ読み替える．
    #[inline]
    fn swap_for_side(&self, (a, b): (PnDn, PnDn)) -> (PnDn, PnDn) {
        if self.or_node {
            (a, b)
        } else {
            (b, a)
        }
    }

    /// 先頭以外の候補の δ を数え直す．
    fn tally_rest(&mut self) {
        let (mut sum, mut max): (PnDn, PnDn) = (0, 0);
        for &child in &self.children.order[1..] {
            let child = child as usize;
            let delta = self.children.results[child].delta(self.or_node);
            if self.sum_mask.test(child) {
                sum = sum.saturating_add(delta);
            } else {
                max = max.max(delta);
            }
        }
        (self.rest_sum, self.rest_max) = (clamp_pn_dn(sum), max);
    }

    /// 先頭の子を読むときの閾値 `(pn, dn)`．どちらかに達したら戻ってくる．
    ///
    /// - φ は，2 番目の子より悪くなったら戻る．ちょうど追い越した時点で戻ると，似た値の
    ///   子の間を行き来して同じところを読み直すので，2 番目の値の 1/8 だけ余分に読ませる
    ///   (df-pn の 1+ε 法)．
    /// - δ は，このノードの δ が閾値に達したら戻る．他の子の分を引いた残りを渡す．
    ///
    /// 閾値は読む順を変えるだけで，結論の正しさには影響しない．
    pub(super) fn front_thresholds(&self, thresholds: (PnDn, PnDn)) -> (PnDn, PnDn) {
        let (th_phi, th_delta) = self.swap_for_side(thresholds);

        let runner_up = match self.children.order.get(1) {
            Some(&child) => self.children.results[child as usize].phi(self.or_node),
            None => K_INFINITE_PN_DN,
        };
        let overtaken = clamp_pn_dn(runner_up.saturating_add(runner_up / 8 + 1));

        // 先頭が和の側なら，最大値の側の分も必ず上乗せされる．最大値の側なら，その中で
        // 一番になるまでは δ を動かさない．
        let mut others = self.rest_sum.saturating_add(self.deferred_delta());
        if self.sum_mask.test(self.front()) {
            others = others.saturating_add(self.rest_max);
        }
        self.swap_for_side((
            th_phi.min(overtaken),
            clamp_pn_dn(th_delta.saturating_sub(others)),
        ))
    }

    // ---- 子の結果の反映 ----

    /// 先頭の子を読んだ結果を反映し，並びと集計を更新する．
    pub(super) fn record_front(&mut self, result: SearchResult) {
        let or_node = self.or_node;
        let front = self.children.order[0];
        self.children.results[front as usize] = result;
        if !result.is_final() && result.delta(or_node) >= TOO_LARGE_TO_SUM {
            self.sum_mask.reset(front as usize);
        }
        if result.phi(or_node) == 0 {
            return; // この子がこのノードの結論になるので，並べ直す必要が無い．
        }

        // 先頭を，新しい結果に見合う位置まで下げる．
        let place = self.position_for(front, 1);
        self.children.order.copy_within(1..place, 0);
        self.children.order[place - 1] = front;

        if result.is_final() {
            self.admit_waiting_after(front as usize);
        }
        self.tally_rest();
    }

    /// 並び `order[from..]` の中で `child` を入れるべき位置 (同点なら前)．
    fn position_for(&self, child: u32, from: usize) -> usize {
        let key = self.children.rank(child, self.or_node);
        let ahead = |&other: &u32| self.children.rank(other, self.or_node) < key;
        from + self.children.order[from..].partition_point(ahead)
    }

    /// 子 `settled` の結論が出たので，同じ列で待っている手を候補に入れる．
    ///
    /// 列の次の手にもすでに結論が出ていることがあるので，まだ読む必要のある手が 1 つ
    /// 入るまで続ける．
    fn admit_waiting_after(&mut self, settled: usize) {
        let chain = self.children.chains[settled];
        if chain == NO_CHAIN {
            return;
        }
        for child in settled + 1..self.children.moves.len() {
            if self.children.chains[child] != chain {
                continue;
            }
            let place = self.position_for(child as u32, 0);
            self.children.order.insert(place, child as u32);
            if self.children.results[child].delta(self.or_node) > 0 {
                break;
            }
        }
    }

    // ---- 合流の補正 ([`super::double_count`]) ----

    /// このノードで先頭の子と子 `other` が分かれた後，その先で合流すると分かったので，両方の
    /// δ を和から最大値の側へ移す．
    pub(super) fn merge_front_with(&mut self, other: (u64, Hand)) {
        self.sum_mask.reset(self.front());
        let merged = self.children.order[1..]
            .iter()
            .map(|&child| child as usize)
            .find(|&child| self.children.contexts[child].board_key_hand() == other);
        if let Some(merged) = merged {
            self.sum_mask.reset(merged);
            self.tally_rest();
        }
    }

    /// δ のうち，先頭の子以外から来ている分．
    pub(super) fn delta_besides_front(&self) -> PnDn {
        self.delta()
            .saturating_sub(self.front_result().delta(self.or_node))
    }

    // ---- このノードの結果 ----

    /// 子の結果をまとめた，このノードの結果．`board` はこのノードの局面，`depth` はその深さ．
    pub(super) fn result(&self, board: &Board, depth: Depth) -> SearchResult {
        let (phi, delta) = (self.phi(), self.delta());
        if phi != 0 && delta != 0 {
            let (pn, dn) = self.swap_for_side((phi, delta));
            let amount = self.amount_with(self.front_result().amount());
            return SearchResult::make_unknown(pn, dn, self.len, amount, self.sum_mask);
        }
        // 結論が出た．先頭の子が，自分より浅い局面へ戻る千日手なら，この結論もその経路に
        // 限ったものなので，千日手のまま親へ渡す．局面の結論として記録してしまうと，
        // 千日手にならない経路でも不詰と読むことになる．
        let front = self.front_result();
        if front.is_repetition() && front.repetition_start() < depth {
            let attacker_hand = self.key_hand.1;
            return SearchResult::make_repetition(
                attacker_hand,
                front.len().longer_by(1),
                self.amount_with(front.amount()),
                front.repetition_start(),
            );
        }
        if phi == 0 {
            self.result_by_best_child(board)
        } else {
            self.result_by_all_children(board)
        }
    }

    /// 子を読んだ量 `amount` に，ほかの子を調べた手間を足す．
    fn amount_with(&self, amount: SearchAmount) -> SearchAmount {
        amount.saturating_add(self.children.moves.len() as SearchAmount - 1)
    }

    /// 手番側に良い手が 1 つ見つかったときの結論 (攻め方なら詰み，玉方なら不詰)．
    fn result_by_best_child(&self, board: &Board) -> SearchResult {
        let (best, outcome) = (self.front_move(), self.front_result());
        let hand = if self.or_node {
            proof_hand::hand_before(board, best, outcome.hand())
        } else {
            proof_hand::refutation_hand_by_escape(board, best, outcome.hand())
        };
        dump_hand(board, self.or_node, &hand);
        SearchResult::make_final(
            self.or_node,
            hand,
            outcome.len().longer_by(1),
            self.amount_with(outcome.amount()),
        )
    }

    /// 手番側のどの手もうまくいかないときの結論 (攻め方なら不詰，玉方なら詰み)．
    fn result_by_all_children(&self, board: &Board) -> SearchResult {
        let candidates = || {
            self.children.order.iter().map(|&child| {
                let child = child as usize;
                (self.children.moves[child], self.children.results[child])
            })
        };
        let amount = candidates().map(|(_, r)| r.amount()).max().unwrap_or(1);
        let (len, hand) = if self.or_node {
            // 不詰と言えるのは，どの王手についても不詰と分かっている手数まで．このノードに
            // 与えられた手数を超えては言えない．
            let len = candidates().map(|(_, r)| r.len()).fold(self.len, Ord::min);
            let hands = candidates().map(|(m, r)| proof_hand::hand_before(board, m, r.hand()));
            (len, proof_hand::refutation_hand(board, hands))
        } else {
            // 玉方は最も長引く手を選ぶ．取り返されるだけの合駒は，打つ手と取り返す手の 2 手を
            // 手数に数えない．
            let len = candidates()
                .map(|(m, r)| {
                    if m.is_drop() && self.free_interpositions.contains(m.to_sq()) {
                        r.len().shorter_by(2)
                    } else {
                        r.len()
                    }
                })
                .fold(MateLen::BELOW_ZERO, Ord::max);
            let hands = candidates().map(|(m, r)| {
                dump_hand_child(board, m, &r.hand());
                r.hand()
            });
            (len, proof_hand::proof_hand(board, hands))
        };
        dump_hand(board, !self.or_node, &hand);
        SearchResult::make_final(
            !self.or_node,
            hand,
            len.longer_by(1),
            self.amount_with(amount.max(1)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HAND_KINDS;

    const NO_HAND: Hand = [0; HAND_KINDS];

    fn unknown((pn, dn): (PnDn, PnDn)) -> SearchResult {
        SearchResult::make_unknown(pn, dn, MateLen::from_len(10), 1, BitSet64::full())
    }
    fn mate() -> SearchResult {
        SearchResult::make_final(true, NO_HAND, MateLen::from_len(3), 1)
    }
    fn no_mate() -> SearchResult {
        SearchResult::make_final(false, NO_HAND, MateLen::from_len(3), 1)
    }

    /// 子の結果と列の番号からノードを作る．`waiting` の子は候補に入れない．
    fn node(
        or_node: bool,
        results: Vec<SearchResult>,
        chains: &[u8],
        waiting: &[u32],
    ) -> ExpandedNode {
        let n = results.len() as u32;
        let children = Children {
            moves: (0..n).map(Move).collect(),
            evals: (0..n as i32).collect(),
            contexts: Vec::new(),
            results,
            chains: chains.to_vec(),
            order: (0..n).filter(|c| !waiting.contains(c)).collect(),
        };
        ExpandedNode::new(
            or_node,
            MateLen::from_len(10),
            (0, NO_HAND),
            children,
            BitSet64::full(),
            false,
            Bitboard::EMPTY,
        )
    }
    fn or_node(pn_dn: &[(PnDn, PnDn)]) -> ExpandedNode {
        let results = pn_dn.iter().copied().map(unknown).collect();
        node(true, results, &vec![NO_CHAIN; pn_dn.len()], &[])
    }
    fn pn_dn(node: &ExpandedNode) -> (PnDn, PnDn) {
        node.swap_for_side((node.phi(), node.delta()))
    }

    #[test]
    fn attacker_takes_smallest_pn_and_sums_dn() {
        assert_eq!(pn_dn(&or_node(&[(5, 3), (2, 4), (9, 1)])), (2, 8));
    }

    #[test]
    fn defender_takes_smallest_dn_and_sums_pn() {
        let results = [(5, 3), (2, 4), (9, 1)].map(unknown).to_vec();
        assert_eq!(pn_dn(&node(false, results, &[NO_CHAIN; 3], &[])), (16, 1));
    }

    #[test]
    fn children_outside_the_sum_count_only_once() {
        let mut e = or_node(&[(5, 3), (2, 4), (9, 7), (8, 6)]);
        e.sum_mask.reset(2);
        e.sum_mask.reset(3);
        e.tally_rest();
        assert_eq!(e.delta(), 4 + 3 + 7);
    }

    #[test]
    fn front_gets_an_eighth_more_than_the_runner_up() {
        // 2 番目の pn は 5 → 5 + 0 + 1．dn は他の子の 3 + 1 を除いた残り．
        let e = or_node(&[(5, 3), (2, 4), (9, 1)]);
        assert_eq!(e.front_thresholds((100, 1000)), (6, 996));
        // 2 番目の pn は 16 → 16 + 2 + 1．
        let e = or_node(&[(16, 3), (2, 4)]);
        assert_eq!(e.front_thresholds((100, 1000)).0, 19);
        assert_eq!(e.front_thresholds((10, 2)), (10, 0));
    }

    #[test]
    fn front_outside_the_sum_may_grow_to_the_largest_sibling() {
        let mut e = or_node(&[(2, 4), (5, 3), (9, 20)]);
        e.sum_mask.reset(0);
        e.sum_mask.reset(2);
        e.tally_rest();
        // 和の側は 3 だけ．最大値の側 (20) は差し引かない．
        assert_eq!(e.front_thresholds((100, 1000)).1, 997);
    }

    #[test]
    fn worsened_front_gives_way_to_the_next_child() {
        let mut e = or_node(&[(5, 3), (2, 4), (9, 1)]);
        e.record_front(unknown((8, 7)));
        assert_eq!(e.front_move(), Move(0));
        assert_eq!(pn_dn(&e), (5, 3 + 7 + 1));
        assert_eq!(e.children.order, [0, 1, 2]);
    }

    #[test]
    fn mating_child_settles_the_node() {
        let mut e = or_node(&[(2, 4), (5, 3), (9, 1)]);
        e.record_front(mate());
        assert_eq!(e.phi(), 0);
    }

    #[test]
    fn waiting_children_add_to_delta() {
        let results = [(2, 4), (5, 3), (9, 1), (1, 1), (1, 1)]
            .map(unknown)
            .to_vec();
        let e = node(true, results, &[0, 1, 2, 0, 0], &[3, 4]);
        assert_eq!(e.delta(), 4 + 3 + 1 + 1);
    }

    #[test]
    fn settled_child_lets_the_next_in_its_chain_in() {
        // 列 0 は 0 → 2 → 4．2 には最初から結論が出ている．
        let mut results = [(2, 4), (5, 3), (7, 1), (4, 1), (3, 2)]
            .map(unknown)
            .to_vec();
        results[2] = no_mate();
        let mut e = node(true, results, &[0, 1, 0, NO_CHAIN, 0], &[4]);
        e.record_front(no_mate());
        // 結論の出ている 2 を通り過ぎて 4 が入る．待っている手はもう無い．
        assert!(e.children.order.contains(&4));
        assert_eq!(e.deferred_delta(), 0);
        assert_eq!(e.front_move(), Move(4));
    }

    #[test]
    fn repetition_to_an_ancestor_is_passed_up_as_repetition() {
        let back_to = |ply| SearchResult::make_repetition(NO_HAND, MateLen::from_len(4), 1, ply);
        let mut board = Board::empty();
        board.set_sfen("4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1").unwrap();
        let e = node(true, vec![back_to(3)], &[NO_CHAIN], &[]);
        let passed = e.result(&board, 5);
        assert!(passed.is_repetition());
        assert_eq!(passed.repetition_start(), 3);
        // 自分のところへ戻るだけなら，経路によらない不詰になる．
        let settled = e.result(&board, 3);
        assert!(settled.is_final() && !settled.is_repetition());
    }
}
