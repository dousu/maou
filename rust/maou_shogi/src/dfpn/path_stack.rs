//! 探索パス上の祖先局面を保持する **flat な探索パス スタック**．
//!
//! 探索パス上の祖先局面 (千日手検出用の `path_depths` / path dominance 用の `dom_path`) を
//! 連続配列で保持する．`FxHashMap` で持つと bucket が確保領域全体に散在し，毎ノードの
//! insert/remove/get が散在 DRAM アクセスとなって探索がメモリ帯域律速になりやすい．
//!
//! ここでは探索パスを連続配列で持ち，祖先一致は逆順の線形走査で調べる．数十手の問題では
//! 走査が L1/L2 に収まり予測可能で，これだけで十分速い．一方，パス長は問題の手数に比例
//! して伸び，千手を超える詰将棋 (ミクロコスモス 1525 手) では 1 回の走査が千要素規模に
//! なる．照合は子局面を生成するたびに走り，その大半は「パス上に無い」ことを確かめるため
//! だけに端まで読む．
//!
//! ## 在否フィルタ
//! そこで両スタックは，キーの計数フィルタ [`PresenceFilter`] を併せ持ち，「パス上に無い」を
//! パス長に依らず 1 回の読み出しで答える．「あり得る」ときだけ線形走査で確かめる．
//!
//! - **偽陰性は無い**: push で +1，pop で −1 するので，パス上にあるキーのスロットは必ず
//!   1 以上になる．偽陽性 (別のキーとのスロット衝突) は走査が 1 回増えるだけで，結果は同じ．
//! - **消去は残った分だけ**: pop がスロットを元へ戻すため，探索が抜けた時点でフィルタは
//!   全ゼロに戻っている．`clear` は残った祖先の分だけを戻し，フィルタ全体を触らない
//!   (leaf-mate のように小さい solve を何度も呼ぶ用途で，消去が固定費にならない)．
//!
//! ## 探索不変性
//! - 探索 DFS は append/exit が厳密に LIFO (search 関数の入口で push・出口で pop)．
//! - 探索パス上で同一キーは高々 1 回しか現れない (再出現は千日手として検出され do_move しない)．
//!
//! → 逆順線形走査が返す祖先は HashMap が返すものと完全一致するため，置換は探索結果を変えない．

use super::search_result::Hand;

/// 在否フィルタのスロット数 (2 の冪)．
///
/// 1 スロット 2 バイトで 1 枚 32 KB．パス長 1,500 でも偽陽性は 1 割弱に収まる
/// (`1 << 12` まで減らすとミクロコスモスで約 1 割遅くなる)．
const FILTER_SLOTS: usize = 1 << 14;

/// パス上のキーをスロットごとに数える計数フィルタ．
///
/// キーは Zobrist hash なので，下位 bit をそのままスロット番号に使う．
/// パス長は手数の内部上限 (4,000) で抑えられるため，個数は `u16` で溢れない．
struct PresenceFilter {
    counts: Box<[u16; FILTER_SLOTS]>,
}

impl PresenceFilter {
    fn new() -> Self {
        Self {
            counts: Box::new([0; FILTER_SLOTS]),
        }
    }

    #[inline(always)]
    fn slot(key: u64) -> usize {
        (key as usize) & (FILTER_SLOTS - 1)
    }

    #[inline(always)]
    fn add(&mut self, key: u64) {
        self.counts[Self::slot(key)] += 1;
    }

    #[inline(always)]
    fn sub(&mut self, key: u64) {
        self.counts[Self::slot(key)] -= 1;
    }

    /// `key` がパス上に **あり得る** か．偽なら確実に無い．
    #[inline(always)]
    fn may_contain(&self, key: u64) -> bool {
        self.counts[Self::slot(key)] != 0
    }
}

/// 千日手検出用の flat パス スタック．
///
/// `board.hash` (全局面 hash, 手番・持駒込) をキーに，パス上の祖先 ply を保持する．
/// メソッド名/シグネチャは `FxHashMap` 互換 (insert/remove/get/clear)．
pub(super) struct PathStack {
    /// (full board hash, ply) を push 順に保持．
    entries: Vec<(u64, u32)>,
    /// `entries` の hash の在否フィルタ．
    filter: PresenceFilter,
}

impl PathStack {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(128),
            filter: PresenceFilter::new(),
        }
    }

    /// solve ごとにパスを空にする．
    #[inline]
    pub(super) fn clear(&mut self) {
        for (hash, _) in self.entries.drain(..) {
            self.filter.sub(hash);
        }
    }

    /// パス入口で祖先 (hash, ply) を push する．
    ///
    /// パス上で同一 hash は高々 1 回なので上書きは発生しない (単純 push)．
    #[inline]
    pub(super) fn insert(&mut self, hash: u64, ply: u32) {
        self.entries.push((hash, ply));
        self.filter.add(hash);
    }

    /// パス出口で祖先を取り除く．
    ///
    /// LIFO 規律により対象は通常末尾だが，`rposition` で末尾側の一致を取り除くことで
    /// 「そのキーのエントリを 1 つ消す」意味論を保つ．
    #[inline]
    pub(super) fn remove(&mut self, hash: &u64) {
        if let Some(pos) = self.entries.iter().rposition(|&(h, _)| h == *hash) {
            self.entries.remove(pos);
            self.filter.sub(*hash);
        }
    }

    /// パス上に同一 hash の祖先があればその ply を返す．
    ///
    /// 逆順走査で最も新しい (= 最も深い) 祖先を返す (パス上一意なので結果は一意)．
    #[inline]
    pub(super) fn get(&self, hash: &u64) -> Option<&u32> {
        if !self.filter.may_contain(*hash) {
            return None;
        }
        self.entries
            .iter()
            .rev()
            .find(|&&(h, _)| h == *hash)
            .map(|(_, p)| p)
    }
}

/// path dominance 用の flat パス スタック．
///
/// `position_key` (盤面のみ hash) をキーに，パス上の祖先 (攻め方持駒, ply) を保持する．
/// 子局面が同一 board_key かつ攻め方持駒が祖先以下 (= 劣位) なら反復として刈る．
pub(super) struct DomPathStack {
    /// (position_key, attacker_hand, ply) を push 順に保持．
    entries: Vec<(u64, Hand, u32)>,
    /// `entries` の position_key の在否フィルタ．
    filter: PresenceFilter,
}

impl DomPathStack {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(128),
            filter: PresenceFilter::new(),
        }
    }

    /// solve ごとにパスを空にする．
    #[inline]
    pub(super) fn clear(&mut self) {
        for (pos, _, _) in self.entries.drain(..) {
            self.filter.sub(pos);
        }
    }

    /// パス入口で祖先 (position_key, attacker_hand, ply) を push する．
    #[inline]
    pub(super) fn push(&mut self, pos: u64, hand: Hand, ply: u32) {
        self.entries.push((pos, hand, ply));
        self.filter.add(pos);
    }

    /// パス出口で当該 position_key の最も新しい祖先を取り除く．
    #[inline]
    pub(super) fn pop(&mut self, pos: u64) {
        if let Some(idx) = self.entries.iter().rposition(|&(p, _, _)| p == pos) {
            self.entries.remove(idx);
            self.filter.sub(pos);
        }
    }

    /// 子局面 `(pos, child_hand)` を劣位とする祖先 (同一 board_key かつ攻め方持駒が child 以上)
    /// があればその ply を返す．
    ///
    /// 逆順走査で `pos` 一致かつ `hand_gte(ancestor_hand, child_hand)` の最初の祖先を返す．
    #[inline]
    pub(super) fn find_dominator(&self, pos: u64, child_hand: &Hand) -> Option<u32> {
        if !self.filter.may_contain(pos) {
            return None;
        }
        self.entries
            .iter()
            .rev()
            .find(|&&(p, h, _)| p == pos && super::hand_gte(&h, child_hand))
            .map(|&(_, _, d)| d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pathstack_insert_get_remove_lifo() {
        let mut s = PathStack::new();
        s.insert(0xAA, 1);
        s.insert(0xBB, 3);
        s.insert(0xCC, 5);
        assert_eq!(s.get(&0xBB), Some(&3));
        assert_eq!(s.get(&0xCC), Some(&5));
        assert_eq!(s.get(&0xDD), None);
        // LIFO: 末尾 pop．
        s.remove(&0xCC);
        assert_eq!(s.get(&0xCC), None);
        assert_eq!(s.get(&0xAA), Some(&1));
    }

    #[test]
    fn pathstack_get_returns_deepest() {
        // 逆順走査は最も新しい (深い) 祖先を返す (パス上一意前提だが順序保証を確認)．
        let mut s = PathStack::new();
        s.insert(0x10, 2);
        s.insert(0x10, 8); // 仮に重複が起きても新しい方を返す
        assert_eq!(s.get(&0x10), Some(&8));
    }

    fn hand(pawns: u8, rooks: u8) -> Hand {
        let mut h = [0u8; crate::types::HAND_KINDS];
        h[0] = pawns;
        h[6] = rooks;
        h
    }

    #[test]
    fn dompath_find_dominator_superset() {
        let mut s = DomPathStack::new();
        let pos_a: u64 = 0xAAAA_0000_1111;
        let pos_b: u64 = 0xBBBB_0000_2222;
        s.push(pos_a, hand(2, 1), 4);
        // 子 hand(1,0) は祖先 hand(2,1) 以下 (劣位) → dominator あり (ply 4)．
        assert_eq!(s.find_dominator(pos_a, &hand(1, 0)), Some(4));
        // 子 hand(3,0) は祖先より歩が多い → 劣位でない → None．
        assert_eq!(s.find_dominator(pos_a, &hand(3, 0)), None);
        // 別 position → None．
        assert_eq!(s.find_dominator(pos_b, &hand(1, 0)), None);
    }

    #[test]
    fn dompath_pop_removes_latest_for_pos() {
        let mut s = DomPathStack::new();
        s.push(0x1, hand(1, 0), 2);
        s.push(0x1, hand(5, 0), 6); // 同 position の深い祖先
        s.pop(0x1); // 深い方 (ply 6) を取り除く
        assert_eq!(s.find_dominator(0x1, &hand(0, 0)), Some(2));
    }

    #[test]
    fn filter_counts_keys_sharing_a_slot() {
        let a: u64 = 0x1234;
        let b = a + FILTER_SLOTS as u64; // a と同じスロットに入る別のキー
        assert_eq!(PresenceFilter::slot(a), PresenceFilter::slot(b));

        let mut s = PathStack::new();
        s.insert(a, 1);
        // b はパス上に無いがフィルタは衝突で真になる (偽陽性)．走査が None を返す．
        assert!(s.filter.may_contain(b));
        assert_eq!(s.get(&b), None);

        s.insert(b, 2);
        s.remove(&b);
        // b を抜いても a の分は残る (個数で数えないと，ここで偽陰性になる)．
        assert_eq!(s.get(&a), Some(&1));
        s.remove(&a);
        assert!(!s.filter.may_contain(a));
    }

    #[test]
    fn filtered_lookup_matches_plain_scan() {
        // フィルタ無しの線形走査を正解として，伸び縮みするパスで結果を突き合わせる．
        // キーを 512 スロット × 8 通りに偏らせ，再訪とスロット衝突の両方を起こす．
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let key = |r: u64| (r % 512) | (((r >> 32) % 8) << 40);

        let mut path = PathStack::new();
        let mut dom = DomPathStack::new();
        let (mut max_len, mut false_positives) = (0, 0);
        for step in 0..20_000u32 {
            // 前半は伸びやすく，後半は縮みやすくする (千手級まで伸ばす)．
            let grow = if step < 10_000 { 60 } else { 40 };
            if next() % 100 < grow {
                let (k, h) = (key(next()), hand((next() % 3) as u8, 0));
                path.insert(k, step);
                dom.push(k, h, step);
            } else if let Some(&(k, _)) = path.entries.last() {
                path.remove(&k);
                dom.pop(k);
            }
            max_len = max_len.max(path.entries.len());

            let (k, h) = (key(next()), hand((next() % 3) as u8, 0));
            let scan_path = path.entries.iter().rev().find(|e| e.0 == k).map(|e| &e.1);
            let scan_dom = dom
                .entries
                .iter()
                .rev()
                .find(|e| e.0 == k && super::super::hand_gte(&e.1, &h))
                .map(|e| e.2);
            assert_eq!(path.get(&k), scan_path, "step={step}");
            assert_eq!(dom.find_dominator(k, &h), scan_dom, "step={step}");
            false_positives += u32::from(scan_path.is_none() && path.filter.may_contain(k));
        }
        assert!(max_len > 1_500, "パスが伸びていない: {max_len}");
        assert!(false_positives > 0, "スロット衝突が起きていない");
    }

    #[test]
    fn clear_restores_filter_with_leftover_path() {
        let mut path = PathStack::new();
        let mut dom = DomPathStack::new();
        for i in 0..300u64 {
            path.insert(i * 7, i as u32);
            dom.push(i * 7, hand(1, 0), i as u32);
        }
        // パスが残ったまま次の solve が始まっても，フィルタへ持ち越さない．
        path.clear();
        dom.clear();
        assert!(path.entries.is_empty() && dom.entries.is_empty());
        assert!(path.filter.counts.iter().all(|&c| c == 0));
        assert!(dom.filter.counts.iter().all(|&c| c == 0));
    }
}
