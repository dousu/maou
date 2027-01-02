//! 置換表の 1 件分の記録 ([`Entry`])．
//!
//! 1 件は「盤面と攻め方の持ち駒」ごとに作り，次のことを覚える．
//! - 何手以内で詰むか / 何手以内では詰まないか (分かっていれば)．
//! - まだ結論が出ていないときの pn/dn と，読んだ量．
//!
//! 引くときは，持ち駒がぴったり同じでなくても使えるものを使う．攻め方の持ち駒は多いほど
//! 詰ませやすいので，詰みの記録は持ち駒が多い側へ，不詰の記録は少ない側へそのまま通用する
//! ([`Entry::refine`])．手数ごとに詰み・不詰を分けて覚える点と，持ち駒の包含で記録を
//! 使い回す点は，KomoringHeights の置換表を参考にした．
//!
//! 探索は 1 スレッドなので，排他は要らない．

use crate::dfpn::mate_len::{MateLen, UNLIMITED_PLIES};
use crate::dfpn::proof_hand::hand_gte;
use crate::dfpn::search_result::{BitSet64, Depth, Hand, PnDn, SearchAmount, K_INFINITE_PN_DN};
use crate::types::HAND_KINDS;

/// final 化時に amount へ足す優先度ボーナス．
const K_FINAL_AMOUNT_BONUS: SearchAmount = 1000;

/// 無効持ち駒 (空 slot 判定に使う sentinel)．hand は各駒 ≤ 18 なので 0xFF を sentinel に使える．
pub(crate) const NULL_HAND: Hand = [0xFF; HAND_KINDS];

/// 持ち駒をビット反転する (`Entry` の格納形式との相互変換)．
///
/// **なぜ反転して持つか**: 空 slot の印は `NULL_HAND`(=全 `0xFF`) なので，
/// 反転して格納すると**空 slot が全ゼロ**になる．すると TT の初期化が
/// 「64 バイトのパターン書き込み」から **memset(0)** に畳まれ，確保も
/// `alloc_zeroed` (遅延ゼロページ) に載せられる．実測 (1<<23 entries,
/// 537MB): パターン書き込み 2.769s → memset 0.366s → alloc_zeroed 0.000s．
///
/// **健全性の根拠**: 全ゼロを「空」と読ませてよいのは (1) `Entry` の他フィールドは
/// `is_null()` が偽のときしか読まれない (TT の全アクセス経路で確認済み) ことと，
/// (2) [`Entry::init`] が 11 フィールド**全部**を書くので，ゼロ済み slot を再利用
/// しても `pn = 0`(=詰み証明済) などが 残らないこと，による．
///
/// `NULL_HAND` が実局面と衝突しないことも別途確認済み: `Hand` は駒種別の枚数で
/// 上限は `MAX_HAND_COUNT = [18,4,4,4,4,2,2]`，唯一の算術経路
/// (`apply_delta_hand`) も i32 で計算して同上限へ clamp するので，
/// 全 `0xFF` は到達不能．
#[inline]
const fn inv_hand(h: Hand) -> Hand {
    let mut r = [0u8; HAND_KINDS];
    let mut i = 0;
    while i < HAND_KINDS {
        r[i] = !h[i];
        i += 1;
    }
    r
}

/// 空 slot を表す格納値 (= `inv_hand(NULL_HAND)` = 全ゼロ)．
const NULL_HAND_INV: Hand = [0x00; HAND_KINDS];

/// `min_depth_rep` の千日手フラグ bit．
/// `min_depth` (0 以上 [`UNLIMITED_PLIES`] 以下) は 15bit に収まるため，最上位 bit を流用する
/// (Entry を 64B = 1 cache line に収めるための pack; 探索意味論は不変)．
const REP_BIT: u16 = 0x8000;
/// `min_depth_rep` の下位 15bit (min_depth 本体)．
const MIN_DEPTH_MASK: u16 = 0x7FFF;

/// 置換表を引きながら絞り込んでいく pn/dn の下限．
#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub(super) pn: PnDn,
    pub(super) dn: PnDn,
    /// 現在より浅いところで書かれた記録を使ったか．その pn/dn は今の経路での値より
    /// 大きめのことがあり，閾値を広げないと先へ進めなくなる．
    pub(super) stale: bool,
}

impl Bounds {
    /// まだ何も分かっていない状態．
    pub(super) const UNKNOWN: Self = Self {
        pn: 1,
        dn: 1,
        stale: false,
    };
}

/// 置換表エントリ．
///
/// **64 バイト = 1 cache line** に収めるため `#[repr(C, align(64))]` でフィールドを整列する
/// (cache-line を跨ぐと TT look_up が memory-bound になる)．
/// `proven_len`/`disproven_len` は 16bit，`min_depth` は
/// 15bit + 千日手フラグ 1bit を `min_depth_rep` に pack する．値域は全て保たれ探索は不変．
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct Entry {
    board_key: u64,        // 盤面ハッシュ値
    parent_board_key: u64, // 親局面 (DAG 二重カウント補正の親参照用)
    pn: PnDn,
    dn: PnDn,
    sum_mask: BitSet64,     // δ を和で計上する子の集合
    amount: SearchAmount,   // 探索量
    proven_len: MateLen,    // この手数以上を許せば詰む
    disproven_len: MateLen, // この手数以内では詰まない
    min_depth_rep: u16,     // bit15=千日手フラグ / bits0..14=格納最浅深さ (TCA old-child 判定)
    /// 現局面の持ち駒を**ビット反転して**保持する (全ゼロ = 空 slot)．
    /// 直接読まず [`Entry::get_hand`] / [`inv_hand`] を通すこと．
    hand_inv: Hand,
    /// 親局面の持ち駒 (同じく反転保持)．
    parent_hand_inv: Hand,
}

impl Entry {
    /// 空 slot (`hand == NULL_HAND`)．
    ///
    /// **production では使わない** — テーブルの初期化は [`Self::zeroed`] を使う
    /// (全ゼロなら memset / `alloc_zeroed` に載るため)．「番兵値を持つ空 slot」と
    /// 「全ゼロの空 slot」がどちらも `is_null()` で空と読めることを固定する
    /// テスト用に残してある．
    #[cfg(test)]
    pub(super) fn null() -> Self {
        Self {
            board_key: 0,
            parent_board_key: 0,
            pn: 1,
            dn: 1,
            sum_mask: BitSet64::full(),
            amount: 1,
            proven_len: MateLen::BEYOND_UNLIMITED,
            disproven_len: MateLen::BELOW_ZERO,
            min_depth_rep: UNLIMITED_PLIES as u16,
            hand_inv: NULL_HAND_INV,
            parent_hand_inv: NULL_HAND_INV,
        }
    }

    /// 全ゼロの空 slot (テーブル初期化専用)．
    ///
    /// [`Self::null`] と**意味的に同じ必要はない** — 満たすべきは 2 点だけ:
    /// (1) [`Self::is_null`] が真を返す (`hand_inv` が全ゼロなので成立)，
    /// (2) [`Self::init`] が全フィールドを上書きする．
    /// そのため他フィールドのゼロ値 (`pn = 0` 等) は**読まれる前に必ず消える**．
    ///
    /// この値で埋めると初期化が memset に畳まれ，確保も `alloc_zeroed`
    /// (遅延ゼロページ) に載せられる ([`inv_hand`] のコメント参照)．
    pub(super) const fn zeroed() -> Self {
        Self {
            board_key: 0,
            parent_board_key: 0,
            pn: 0,
            dn: 0,
            sum_mask: BitSet64::zeroed(),
            amount: 0,
            proven_len: MateLen::ZERO,
            disproven_len: MateLen::ZERO,
            min_depth_rep: 0,
            hand_inv: NULL_HAND_INV,
            parent_hand_inv: NULL_HAND_INV,
        }
    }

    /// 新規局面でエントリを初期化する．
    pub(super) fn init(&mut self, board_key: u64, hand: Hand) {
        self.hand_inv = inv_hand(hand);
        self.amount = 1;
        self.board_key = board_key;
        self.proven_len = MateLen::BEYOND_UNLIMITED; // まだ詰みは見つかっていない
        self.disproven_len = MateLen::BELOW_ZERO; // まだ不詰は見つかっていない
        self.pn = 1;
        self.dn = 1;
        // 千日手フラグは下ろした状態になる．
        self.min_depth_rep = UNLIMITED_PLIES as u16;
        self.parent_board_key = 0;
        self.parent_hand_inv = NULL_HAND_INV;
        self.sum_mask = BitSet64::full();
    }

    /// 空 slot か．cluster scan の終端判定に使う．
    #[inline]
    pub(super) fn is_null(&self) -> bool {
        self.hand_inv == NULL_HAND_INV
    }
    /// 盤面ハッシュ一致．
    #[inline]
    pub(super) fn is_for(&self, board_key: u64) -> bool {
        self.board_key == board_key
    }
    /// 盤面 + 持ち駒一致．
    #[inline]
    pub(super) fn is_for_hand(&self, board_key: u64, hand: Hand) -> bool {
        self.board_key == board_key && self.hand_inv == inv_hand(hand)
    }
    /// 証明済 (proven) または反証済 (disproven) の確定結果を保持するか．
    /// 確定エントリは **証明木そのもの** であり，探索後の PV 復元 (STRICT VERIFY) が辿る経路．
    /// GC で消すと偽証明 (STRICT None) になるため，eviction から保護する判定に使う．
    /// null slot は sentinel のままなので false．
    #[inline]
    pub(super) fn is_final(&self) -> bool {
        self.proven_len != MateLen::BEYOND_UNLIMITED || self.disproven_len != MateLen::BELOW_ZERO
    }
    #[inline]
    pub(super) fn amount(&self) -> SearchAmount {
        self.amount
    }
    #[inline]
    pub(super) fn pn(&self) -> PnDn {
        self.pn
    }
    #[inline]
    pub(super) fn dn(&self) -> PnDn {
        self.dn
    }
    #[inline]
    pub(super) fn get_hand(&self) -> Hand {
        inv_hand(self.hand_inv)
    }
    #[inline]
    pub(super) fn sum_mask(&self) -> BitSet64 {
        self.sum_mask
    }
    #[inline]
    pub(super) fn proven_len(&self) -> MateLen {
        self.proven_len
    }
    #[inline]
    pub(super) fn disproven_len(&self) -> MateLen {
        self.disproven_len
    }
    #[inline]
    pub(super) fn is_possible_repetition(&self) -> bool {
        (self.min_depth_rep & REP_BIT) != 0
    }
    /// `min_depth_rep` から min_depth 本体 (下位 15bit) を i16 で取り出す．
    #[inline]
    fn raw_min_depth(&self) -> i16 {
        (self.min_depth_rep & MIN_DEPTH_MASK) as i16
    }
    /// min_depth 本体を更新する (千日手フラグ bit は保つ)．`d` は [0, 4000]．
    #[inline]
    fn set_raw_min_depth(&mut self, d: i16) {
        self.min_depth_rep = (self.min_depth_rep & REP_BIT) | (d as u16 & MIN_DEPTH_MASK);
    }
    /// 親候補 (DAG 親参照用)．
    #[inline]
    pub(super) fn parent_board_key(&self) -> u64 {
        self.parent_board_key
    }
    #[inline]
    pub(super) fn get_parent_hand(&self) -> Hand {
        inv_hand(self.parent_hand_inv)
    }
    /// 千日手フラグを立てる．
    #[inline]
    pub(super) fn set_possible_repetition(&mut self) {
        self.min_depth_rep |= REP_BIT;
    }

    /// 読んだ量を半分にする (桁あふれが近いときに全体を縮める)．
    #[inline]
    pub(super) fn halve_amount(&mut self) {
        self.amount = (self.amount / 2).max(1);
    }

    /// 盤面キー (GC compaction の再配置用)．
    #[inline]
    pub(super) fn board_key(&self) -> u64 {
        self.board_key
    }

    /// 未解決 (unknown) 局面の pn/dn・amount・親情報を更新する．
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_unknown(
        &mut self,
        depth: Depth,
        pn: PnDn,
        dn: PnDn,
        amount: SearchAmount,
        sum_mask: BitSet64,
        parent_board_key: u64,
        parent_hand: Hand,
    ) {
        let depth16 = depth as i16;
        if depth16 < self.raw_min_depth() {
            self.set_raw_min_depth(depth16);
        }
        self.pn = pn;
        self.dn = dn;
        self.sum_mask = sum_mask;
        self.amount = self.amount.max(amount);
        self.parent_board_key = parent_board_key;
        self.parent_hand_inv = inv_hand(parent_hand);
    }

    /// 「`len` 手以内で詰む」を記録する．
    pub(super) fn update_proven(&mut self, len: MateLen, amount: SearchAmount) {
        self.proven_len = self.proven_len.min(len);
        self.credit_conclusion(amount);
    }

    /// 「`len` 手以内では詰まない」を記録する．
    pub(super) fn update_disproven(&mut self, len: MateLen, amount: SearchAmount) {
        self.disproven_len = self.disproven_len.max(len);
        self.credit_conclusion(amount);
    }

    /// 結論を出すのに要した量を記録する．結論は残す価値が高いので上乗せする．
    fn credit_conclusion(&mut self, amount: SearchAmount) {
        self.amount = self.amount.max(amount.saturating_add(K_FINAL_AMOUNT_BONUS));
    }

    /// この記録から，同じ盤面で攻め方の持ち駒が `hand` の局面について分かることを `known` へ
    /// 反映する．戻り値は，この記録を使ったかどうか．
    ///
    /// 使い方は持ち駒の大小だけで決まる．
    /// - 記録の持ち駒以上なら，記録より詰ませやすい → 詰みと，dn の下限が通用する．
    /// - 記録の持ち駒以下なら，記録より詰ませにくい → 不詰と，pn の下限が通用する．
    /// - 同じ持ち駒なら両方が通用する．比べられないなら何も言えない．
    ///
    /// 持ち駒が違う記録の pn/dn は，今より深いところで書かれたものなら使わない．
    pub(super) fn refine(
        &mut self,
        hand: &Hand,
        depth: Depth,
        len: MateLen,
        known: &mut Bounds,
    ) -> bool {
        let recorded = self.get_hand();
        let easier = hand_gte(hand, &recorded);
        let harder = hand_gte(&recorded, hand);

        if easier && len >= self.proven_len {
            (known.pn, known.dn) = (0, K_INFINITE_PN_DN);
            return true;
        }
        if harder && len <= self.disproven_len {
            (known.pn, known.dn) = (K_INFINITE_PN_DN, 0);
            return true;
        }

        let same = easier && harder;
        let (depth, recorded_depth) = (depth as i16, self.raw_min_depth());
        if depth < recorded_depth {
            if !same {
                return false;
            }
            self.set_raw_min_depth(depth);
        }
        let raises_pn = harder && self.pn > known.pn;
        let raises_dn = easier && self.dn > known.dn;
        if raises_pn {
            known.pn = self.pn;
        }
        if raises_dn {
            known.dn = self.dn;
        }
        let raised = raises_pn || raises_dn;
        known.stale |= raised && recorded_depth < depth;
        same || raised
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HAND_KINDS;

    fn hand(pawns: u8) -> Hand {
        let mut h = [0u8; HAND_KINDS];
        h[0] = pawns;
        h
    }

    fn fresh(board_key: u64, h: Hand) -> Entry {
        let mut e = Entry::null();
        e.init(board_key, h);
        e
    }

    #[test]
    fn null_slot_detection() {
        let e = Entry::null();
        assert!(e.is_null());
        let e2 = fresh(0x1234, hand(1));
        assert!(!e2.is_null());
        assert!(e2.is_for(0x1234));
        assert!(e2.is_for_hand(0x1234, hand(1)));
        assert!(!e2.is_for_hand(0x1234, hand(2)));
    }

    fn ask(e: &mut Entry, h: Hand, depth: Depth, plies: u32) -> (bool, Bounds) {
        let mut known = Bounds::UNKNOWN;
        let used = e.refine(&h, depth, MateLen::from_len(plies), &mut known);
        (used, known)
    }

    #[test]
    fn conclusion_depends_on_allowed_plies() {
        // 2 手以内では詰まず，10 手以内なら詰む局面．
        let mut e = fresh(0x1, hand(1));
        e.update_proven(MateLen::from_len(10), 5);
        e.update_disproven(MateLen::from_len(2), 5);
        e.update_unknown(3, 7, 9, 1, BitSet64::full(), 0, NULL_HAND);

        for plies in [10, 11] {
            let (_, k) = ask(&mut e, hand(1), 3, plies);
            assert_eq!((k.pn, k.dn), (0, K_INFINITE_PN_DN));
        }
        for plies in [0, 2] {
            let (_, k) = ask(&mut e, hand(1), 3, plies);
            assert_eq!((k.pn, k.dn), (K_INFINITE_PN_DN, 0));
        }
        let (used, k) = ask(&mut e, hand(1), 3, 6);
        assert!(used);
        assert_eq!((k.pn, k.dn), (7, 9));
    }

    #[test]
    fn same_hand_from_shallower_depth_is_not_stale() {
        let mut e = fresh(0x1, hand(1));
        e.update_unknown(3, 7, 9, 1, BitSet64::full(), 0, NULL_HAND);
        assert!(!ask(&mut e, hand(1), 0, 10).1.stale);
        // 深さ 0 で引いたので，次に深さ 3 から引くと「浅いところの記録」になる．
        assert!(ask(&mut e, hand(1), 3, 10).1.stale);
    }

    #[test]
    fn proof_carries_to_larger_hand_and_refutation_to_smaller() {
        let mut e = fresh(0x1, hand(2));
        e.update_proven(MateLen::from_len(10), 1);
        e.update_disproven(MateLen::from_len(2), 1);
        let (used, k) = ask(&mut e, hand(3), 0, 12);
        assert!(used);
        assert_eq!((k.pn, k.dn), (0, K_INFINITE_PN_DN));
        let (used, k) = ask(&mut e, hand(1), 0, 1);
        assert!(used);
        assert_eq!((k.pn, k.dn), (K_INFINITE_PN_DN, 0));
        // 逆向きには通用しない．
        assert!(!ask(&mut e, hand(1), 0, 12).0);
        assert!(!ask(&mut e, hand(3), 0, 1).0);
    }

    #[test]
    fn bounds_carry_one_way_and_only_from_shallower_records() {
        let mut e = fresh(0x1, hand(2));
        e.update_unknown(4, 7, 9, 1, BitSet64::full(), 0, NULL_HAND);
        let (used, k) = ask(&mut e, hand(3), 5, 10);
        assert!(used && k.stale);
        assert_eq!((k.pn, k.dn), (1, 9));
        let (used, k) = ask(&mut e, hand(1), 4, 10);
        assert!(used && !k.stale);
        assert_eq!((k.pn, k.dn), (7, 1));
        assert!(!ask(&mut e, hand(3), 3, 10).0, "深いところの記録は使わない");
    }

    #[test]
    fn incomparable_hand_says_nothing() {
        let mut other = [0u8; HAND_KINDS];
        other[5] = 1;
        let mut e = fresh(0x1, other);
        e.update_unknown(0, 7, 9, 1, BitSet64::full(), 0, NULL_HAND);
        let (used, k) = ask(&mut e, hand(1), 5, 10);
        assert!(!used);
        assert_eq!((k.pn, k.dn), (1, 1));
    }
}
