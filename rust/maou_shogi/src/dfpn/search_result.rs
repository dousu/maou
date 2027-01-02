//! 探索結果の値型．
//!
//! ノードの状態 ([`super::search`])，置換表，探索ループがやり取りする中核データ．探索結果を pn/dn,
//! len (MateLen), amount, proof-hand などとともに 1 つの値型に保持する．
//!
//! ## 型
//! - `PnDn = u64`: 証明数・反証数．
//! - `SearchAmount = u32`，`Depth = i32`．
//! - `Hand` は持ち駒表現 (`[u8; HAND_KINDS]`) を再利用する．

use super::mate_len::MateLen;
use crate::types::HAND_KINDS;

/// 証明数・反証数．
pub(super) type PnDn = u64;
/// 探索量 (GC 優先度・tie-break 用)．
pub(super) type SearchAmount = u32;
/// 探索深さ (千日手 rep_start に使用)．
pub(super) type Depth = i32;
/// 攻め方持ち駒 (`[u8; HAND_KINDS]`)．
pub(super) type Hand = [u8; HAND_KINDS];

/// pn/dn の上限値．`u64::MAX / 2 - 1`．和をとっても溢れない余地を残す．
pub(super) const K_INFINITE_PN_DN: PnDn = u64::MAX / 2 - 1;

/// 千日手でない結果が `repetition_start` に持つ値．実在する深さのどれよりも大きい．
const NOT_REPETITION: Depth = Depth::MAX;

/// 和が `K_INFINITE_PN_DN` を超えないよう clamp する．
#[inline]
pub(super) fn clamp_pn_dn(v: PnDn) -> PnDn {
    v.min(K_INFINITE_PN_DN)
}

/// 64bit のビット集合 (δ を和で計上する子の集合 = sum_mask)．
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct BitSet64(pub u64);

impl BitSet64 {
    /// 全 bit を立てる (既定で全子を sum 集計)．
    #[inline]
    pub(super) const fn full() -> Self {
        BitSet64(u64::MAX)
    }
    /// 全 bit を落とした値 (TT の全ゼロ初期化専用)．
    ///
    /// 探索の意味を持たない — 空 slot は `is_null()` で弾かれるため
    /// この値が sum 集計に使われることはない (`Entry::zeroed` 参照)．
    #[inline]
    pub(super) const fn zeroed() -> Self {
        BitSet64(0)
    }
    /// `i` bit が立っているか (= δ を和で計上する子か)．
    ///
    /// **子が 64 を超える場合，64 番目以降は常に `true` (sum 集計) を返す**．
    /// bit を落とす操作 (二重カウント除去) は δ を sum から max へ緩めるだけの
    /// 最適化なので，落とせない = sum のまま = **δ を過大に見積もる保守側**で
    /// 健全性を損なわない (過小評価は偽証明を生むが，過大評価は探索が増えるだけ)．
    ///
    /// 受け方向 root (AND ノードだが王手中とは限らない) は合法手が 100 手を
    /// 超えるため，この境界を実際に踏む (以前は shift overflow で panic した)．
    #[inline]
    pub(super) const fn test(self, i: usize) -> bool {
        i >= 64 || (self.0 >> i) & 1 == 1
    }
    /// `i` bit を落とす (64 以上は保持できないので no-op — [`Self::test`] 参照)．
    #[inline]
    pub(super) fn reset(&mut self, i: usize) {
        if i < 64 {
            self.0 &= !(1u64 << i);
        }
    }
}

/// 探索結果値型．
///
/// Unknown と Final を union で共有せず両データを保持し，pn/dn を discriminant とする
/// (`is_final() = pn==0 || dn==0`)．
#[derive(Clone, Copy, Debug)]
pub(super) struct SearchResult {
    pn: PnDn,
    dn: PnDn,
    len: MateLen,
    amount: SearchAmount,
    // --- UnknownData (!IsFinal のとき有効) ---
    sum_mask: BitSet64,
    is_first_visit: bool,
    // --- FinalData (IsFinal のとき有効) ---
    repetition_start: Depth,
    hand: Hand,
}

impl SearchResult {
    /// Unknown (初回)．sum_mask=Full, is_first_visit=true．
    pub(super) fn make_first_visit(pn: PnDn, dn: PnDn, len: MateLen, amount: SearchAmount) -> Self {
        Self::new_unknown_inner(pn, dn, len, amount, BitSet64::full(), true)
    }
    /// Unknown (2 回目以降)．
    pub(super) fn make_unknown(
        pn: PnDn,
        dn: PnDn,
        len: MateLen,
        amount: SearchAmount,
        sum_mask: BitSet64,
    ) -> Self {
        Self::new_unknown_inner(pn, dn, len, amount, sum_mask, false)
    }
    /// Final (詰み proven=true / 不詰 proven=false)．
    pub(super) fn make_final(proven: bool, hand: Hand, len: MateLen, amount: SearchAmount) -> Self {
        let (pn, dn) = if proven {
            (0, K_INFINITE_PN_DN)
        } else {
            (K_INFINITE_PN_DN, 0)
        };
        Self::new_final_inner(pn, dn, len, amount, NOT_REPETITION, hand)
    }
    /// 千日手．pn=INF, dn=0, rep_start を保持．
    pub(super) fn make_repetition(
        hand: Hand,
        len: MateLen,
        amount: SearchAmount,
        rep_start: Depth,
    ) -> Self {
        Self::new_final_inner(K_INFINITE_PN_DN, 0, len, amount, rep_start, hand)
    }

    #[inline]
    fn new_unknown_inner(
        pn: PnDn,
        dn: PnDn,
        len: MateLen,
        amount: SearchAmount,
        sum_mask: BitSet64,
        is_first_visit: bool,
    ) -> Self {
        Self {
            pn,
            dn,
            len,
            amount,
            sum_mask,
            is_first_visit,
            repetition_start: 0,
            hand: [0; HAND_KINDS],
        }
    }
    #[inline]
    fn new_final_inner(
        pn: PnDn,
        dn: PnDn,
        len: MateLen,
        amount: SearchAmount,
        rep_start: Depth,
        hand: Hand,
    ) -> Self {
        Self {
            pn,
            dn,
            len,
            amount,
            sum_mask: BitSet64::full(),
            is_first_visit: false,
            repetition_start: rep_start,
            hand,
        }
    }

    #[inline]
    pub(super) fn pn(self) -> PnDn {
        self.pn
    }
    #[inline]
    pub(super) fn dn(self) -> PnDn {
        self.dn
    }
    /// φ値 (OR=pn, AND=dn)．
    #[inline]
    pub(super) fn phi(self, or_node: bool) -> PnDn {
        if or_node {
            self.pn
        } else {
            self.dn
        }
    }
    /// δ値 (OR=dn, AND=pn)．
    #[inline]
    pub(super) fn delta(self, or_node: bool) -> PnDn {
        if or_node {
            self.dn
        } else {
            self.pn
        }
    }
    /// 結論が出ているか (pn==0 または dn==0)．
    #[inline]
    pub(super) fn is_final(self) -> bool {
        self.pn == 0 || self.dn == 0
    }
    #[inline]
    pub(super) fn len(self) -> MateLen {
        self.len
    }
    #[inline]
    pub(super) fn amount(self) -> SearchAmount {
        self.amount
    }
    /// UnknownData: sum_mask (`!is_final()` のとき有効)．
    #[inline]
    pub(super) fn sum_mask(self) -> BitSet64 {
        self.sum_mask
    }
    /// UnknownData: is_first_visit (`!is_final()` のとき有効)．
    #[inline]
    pub(super) fn is_first_visit(self) -> bool {
        self.is_first_visit
    }
    /// FinalData: hand (`is_final()` のとき有効)．
    #[inline]
    pub(super) fn hand(self) -> Hand {
        self.hand
    }
    /// FinalData: repetition_start (`is_final()` のとき有効)．
    #[inline]
    pub(super) fn repetition_start(self) -> Depth {
        self.repetition_start
    }
    /// 千日手による不詰か．
    #[inline]
    pub(super) fn is_repetition(self) -> bool {
        self.dn == 0 && self.repetition_start != NOT_REPETITION
    }

    /// 子を「先に読みたい順」に並べるための鍵 (小さいほど先)．
    ///
    /// 比べるものは順に次のとおり．最後まで並んだ子は，呼び出し側が指し手の評価で分ける．
    /// 1. φ，次に δ が小さい．
    /// 2. 結論が出た子どうしでは，攻め方は早く終わる方，受け方は長引く方．詰みは手数，
    ///    不詰は千日手で戻る先の深さ (ふつうの不詰は最も深い扱い) で測る．
    /// 3. これまでに読んだ量が少ない．
    #[inline]
    pub(super) fn preference(self, or_node: bool) -> (PnDn, PnDn, i32, SearchAmount) {
        let duration = if self.pn == 0 {
            self.len.len() as i32
        } else if self.dn == 0 {
            self.repetition_start
        } else {
            0
        };
        let duration = if or_node { duration } else { -duration };
        (
            self.phi(or_node),
            self.delta(or_node),
            duration,
            self.amount,
        )
    }

    /// この結果のノードを少なくとも 1 回は読み進められるように広げた閾値 `(pn, dn)` を返す．
    ///
    /// 結論が出ていれば広げない．広げ幅は現在値 + 1 で頭打ちなので，繰り返し呼んでも
    /// 積み上がらない．
    #[inline]
    pub(super) fn widen_to_enter(self, (thpn, thdn): (PnDn, PnDn)) -> (PnDn, PnDn) {
        if self.is_final() {
            return (thpn, thdn);
        }
        let just_above = |v: PnDn| if v < K_INFINITE_PN_DN { v + 1 } else { 0 };
        (thpn.max(just_above(self.pn)), thdn.max(just_above(self.dn)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::mate_len::MateLen;
    use super::*;

    fn h0() -> Hand {
        [0; HAND_KINDS]
    }

    #[test]
    fn final_proven_disproven() {
        let p = SearchResult::make_final(true, h0(), MateLen::from_len(5), 1);
        assert!(p.is_final());
        assert_eq!(p.pn(), 0);
        assert_eq!(p.dn(), K_INFINITE_PN_DN);

        let d = SearchResult::make_final(false, h0(), MateLen::from_len(5), 1);
        assert!(d.is_final());
        assert_eq!(d.dn(), 0);
        assert!(!d.is_repetition()); // ふつうの不詰は千日手ではない
    }

    #[test]
    fn repetition_is_distinct_from_disproof() {
        let r = SearchResult::make_repetition(h0(), MateLen::from_len(0), 1, 3);
        assert!(r.is_final());
        assert_eq!(r.dn(), 0);
        assert!(r.is_repetition());
        assert_eq!(r.repetition_start(), 3);
    }

    #[test]
    fn unknown_carries_sum_mask_and_first_visit() {
        let u = SearchResult::make_first_visit(2, 4, MateLen::from_len(10), 1);
        assert!(!u.is_final());
        assert!(u.is_first_visit());
        assert_eq!(u.sum_mask(), BitSet64::full());

        let mut m = BitSet64::full();
        m.reset(3);
        let u2 = SearchResult::make_unknown(2, 4, MateLen::from_len(10), 1, m);
        assert!(!u2.is_first_visit());
        assert!(!u2.sum_mask().test(3));
        assert!(u2.sum_mask().test(2));
    }

    #[test]
    fn widen_reaches_just_above_current_values() {
        let u = SearchResult::make_unknown(5, 7, MateLen::from_len(10), 1, BitSet64::full());
        assert_eq!(u.widen_to_enter((1, 1)), (6, 8));
        assert_eq!(u.widen_to_enter((6, 8)), (6, 8), "2 回目は広がらない");
        assert_eq!(u.widen_to_enter((100, 1)), (100, 8));
        let f = SearchResult::make_final(true, h0(), MateLen::from_len(5), 1);
        assert_eq!(f.widen_to_enter((3, 3)), (3, 3), "結論が出ていれば広げない");
    }

    #[test]
    fn preference_orders_by_phi_then_delta() {
        let unknown =
            |pn, dn| SearchResult::make_unknown(pn, dn, MateLen::from_len(10), 1, BitSet64::full());
        assert!(unknown(2, 9).preference(true) < unknown(3, 1).preference(true));
        assert!(unknown(2, 5).preference(true) < unknown(2, 9).preference(true));
        assert!(unknown(9, 2).preference(false) < unknown(1, 3).preference(false));
    }

    #[test]
    fn preference_shortens_wins_and_prolongs_losses() {
        let mate = |plies| SearchResult::make_final(true, h0(), MateLen::from_len(plies), 1);
        assert!(mate(3).preference(true) < mate(7).preference(true));
        assert!(mate(7).preference(false) < mate(3).preference(false));
        // 千日手どうしは戻る先で比べる．ふつうの不詰は最も深いところへ戻る扱い．
        let back_to = |ply| SearchResult::make_repetition(h0(), MateLen::ZERO, 1, ply);
        let refuted = SearchResult::make_final(false, h0(), MateLen::ZERO, 1);
        assert!(back_to(1).preference(true) < back_to(4).preference(true));
        assert!(back_to(4).preference(false) < back_to(1).preference(false));
        assert!(refuted.preference(false) < back_to(4).preference(false));
    }
}
