//! 詰み・不詰の結論が成り立つ持ち駒の境目 (証明駒・反証駒) を求める．
//!
//! 置換表は，詰みの記録を「攻め方の持ち駒がこれ以上なら詰む」，不詰の記録を「これ以下なら
//! 詰まない」として，持ち駒の違う局面にも使い回す ([`super::tt`])．使い回せる範囲を広げるには，
//! 詰みは必要な最小の持ち駒 (証明駒) で，不詰は耐えられる最大の持ち駒 (反証駒) で記録する．
//!
//! 駒の総数は決まっているので，攻め方の持ち駒を減らした局面では玉方の持ち駒が増える．
//! 逆も同じである．このため，子から集めただけでは足りず，持ち駒が変わることで
//! 相手や自分に**新しい手**が生まれないかを見て補正する．
//! - 証明駒: 玉方に新しい合駒が生まれるなら，攻め方がその駒を持っていることを条件に加える
//!   ([`proof_hand`])．これを欠くと，合駒で逃れる局面まで詰みと読む偽の証明になる．
//! - 反証駒: 攻め方に新しい駒打ちの王手が生まれるなら，その駒を条件から外す
//!   ([`refutation_hand`])．これを欠くと，その王手で詰む局面まで不詰と読んでしまう．
//!
//! 証明駒・反証駒の考え方は長井歩の df-pn の研究による．離れた王手と駒打ちの王手での補正は
//! KomoringHeights を参考にした．
//!
//! 持ち駒の並びは [`PieceType::hand_index`] の順 (歩 香 桂 銀 金 角 飛)．駒打ちの符号化に使う
//! `drop_move_index` とは金・角・飛の順が違うので混ぜないこと．

use crate::attack;
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, PieceType, HAND_KINDS};

use super::search_result::Hand;

/// 攻め方が `m` を指した後の持ち駒が `after` のとき，指す前の持ち駒を返す．
///
/// 打った駒は指す前には手元にあり，取った駒はまだ無かった．`board` は指す前の局面．
pub(super) fn hand_before(board: &Board, m: Move, after: Hand) -> Hand {
    let mut hand = after;
    if let Some(kind) = m.drop_piece_type().and_then(PieceType::hand_index) {
        hand[kind] = (hand[kind] + 1).min(PieceType::MAX_HAND_COUNT[kind]);
        return hand;
    }
    let taken = PieceType::from_u8(board.piece_at(m.to_sq()) & 0x0F)
        .and_then(|pt| pt.captured_to_hand().hand_index());
    if let Some(kind) = taken {
        hand[kind] = hand[kind].saturating_sub(1);
    }
    hand
}

/// 玉方の逃れの手 `escape` から，この局面 (玉方の手番) の反証駒を返す．
///
/// `after` は逃れた後の局面の反証駒．`escape` が合駒なら，その駒が玉方に 1 枚は
/// 残っていなければ打てないので，攻め方の枚数を「両者の合計 - 1」までに抑える．
pub(super) fn refutation_hand_by_escape(board: &Board, escape: Move, after: Hand) -> Hand {
    let mut hand = after;
    if let Some(kind) = escape.drop_piece_type().and_then(PieceType::hand_index) {
        let in_hands: u8 = board.hand.iter().map(|side| side[kind]).sum();
        hand[kind] = hand[kind].min(in_hands.saturating_sub(1));
    }
    hand
}

/// どの応手でも詰む局面 (玉方の手番) の証明駒を，応手ごとの証明駒 `children` から求める．
///
/// すべての応手に対応できるだけの駒が要るので，駒種ごとに最も多いものを採る．応手が
/// 1 つも無ければ (詰み上がり) 持ち駒は要らない．
///
/// そのうえで，離れた飛び駒の王手なら，玉方が 1 枚も持っていない駒種は攻め方が独占して
/// いることを条件に加える．攻め方の枚数が減れば，その分が玉方へ渡って合駒に使えてしまう．
/// 玉に隣接した王手や両王手では合駒ができないので，条件は要らない．
pub(super) fn proof_hand(board: &Board, children: impl Iterator<Item = Hand>) -> Hand {
    let mut hand = children.fold([0; HAND_KINDS], |acc: Hand, child| {
        std::array::from_fn(|kind| acc[kind].max(child[kind]))
    });
    let defender = board.turn;
    let gaps = interposable_squares(board, defender);
    if gaps.is_empty() {
        return hand;
    }
    let held = &board.hand[defender.index()];
    let monopolized = &board.hand[defender.opponent().index()];
    for (kind, &pt) in PieceType::HAND_PIECES.iter().enumerate() {
        let usable =
            pt != PieceType::Pawn || (gaps & pawn_droppable(board, defender)).is_not_empty();
        if held[kind] == 0 && usable {
            hand[kind] = monopolized[kind];
        }
    }
    hand
}

/// どの王手でも詰まない局面 (攻め方の手番) の反証駒を，王手ごとの反証駒 `children` から求める．
///
/// どの王手をも耐えるのに許せる上限なので，駒種ごとに最も少ないものを採る．王手が
/// 1 つも無ければ，いくら持っていてもよいところから始める．
///
/// そのうえで，今は持っていないが，持てば新しい王手を打てる駒種を 0 枚にする．その王手は
/// まだ読んでいないので，持っていても詰まないとは言えない．
pub(super) fn refutation_hand(board: &Board, children: impl Iterator<Item = Hand>) -> Hand {
    let mut hand = children.fold(PieceType::MAX_HAND_COUNT, |acc: Hand, child| {
        std::array::from_fn(|kind| acc[kind].min(child[kind]))
    });
    let attacker = board.turn;
    let Some(king_sq) = board.king_square(attacker.opponent()) else {
        return hand;
    };
    for (kind, &pt) in PieceType::HAND_PIECES.iter().enumerate() {
        let unread = board.hand[attacker.index()][kind] == 0;
        if unread && hand[kind] > 0 && board.has_checking_drop(attacker, pt, king_sq) {
            hand[kind] = 0;
        }
    }
    hand
}

/// `defender` の玉への王手を，間に駒を置いて防げるマス．
///
/// 王手が無い，両王手，玉に隣接した王手なら空．
fn interposable_squares(board: &Board, defender: Color) -> Bitboard {
    let checkers = board.checkers_of(defender);
    match (board.king_square(defender), checkers.lsb()) {
        (Some(king), Some(checker)) if checkers.count() == 1 => attack::between_bb(king, checker),
        _ => Bitboard::EMPTY,
    }
}

/// `us` が歩を打てる空きマス (二歩と，行き所のない最奥の段を除く)．
fn pawn_droppable(board: &Board, us: Color) -> Bitboard {
    let own_pawns = board.piece_bb[us.index()][PieceType::Pawn as usize];
    let last_rank = match us {
        Color::Black => 0,
        Color::White => 8,
    };
    !(board.all_occupied() | own_pawns.occupied_files() | Bitboard::rank_mask(last_rank))
}

/// 持ち駒の要素ごと比較: a の全要素が b 以上なら true．
///
/// 証明駒の優越判定に使用: 持ち駒が多い方が有利(攻め方)．
///
/// SWAR (SIMD Within A Register): 7 バイトを u64 にパックし分岐なしで一括比較する．
/// 各バイトに MSB(0x80) をセットして引き算し，MSB が全て残れば全要素 a[i] >= b[i]．
/// 持ち駒値は 0-18 の範囲なので各バイトの MSB は常に 0 であり，
/// (a[i] + 128) - b[i] >= 110 となるためバイト間の桁借りは発生しない．
// SWAR パッキングは HAND_KINDS == 7 を前提とする(u64 の 7 バイトに収める)．
const _: () = assert!(HAND_KINDS == 7, "hand_gte SWAR assumes HAND_KINDS == 7");

// SWAR 比較はエンディアン非依存(両オペランドが同一バイト順序でパックされるため
// バイト単位の加減算とマスク演算は正しく動作する)が，明示性のため LE を使用する．
#[cfg(not(target_endian = "little"))]
compile_error!("hand_gte SWAR is tested only on little-endian targets");

#[inline(always)]
pub(super) fn hand_gte(a: &[u8; HAND_KINDS], b: &[u8; HAND_KINDS]) -> bool {
    let a_packed = u64::from_le_bytes([a[0], a[1], a[2], a[3], a[4], a[5], a[6], 0]);
    let b_packed = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], 0]);
    const H: u64 = 0x8080_8080_8080_8080;
    ((a_packed | H) - b_packed) & H == H
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    fn board(sfen: &str) -> Board {
        let mut b = Board::empty();
        b.set_sfen(sfen)
            .unwrap_or_else(|e| panic!("bad sfen {sfen}: {e:?}"));
        b
    }

    /// テスト前提の検証: 手番側が単一王手を受けているか，離れ王手かを確認する．
    fn assert_single_check(b: &Board, distant: bool) {
        let us = b.turn;
        let c = b.checkers_of(us);
        assert_eq!(c.count(), 1, "setup: expected exactly one checker");
        let between = attack::between_bb(b.king_square(us).unwrap(), c.lsb().unwrap());
        assert_eq!(
            between.is_not_empty(),
            distant,
            "setup: distant-check expectation mismatch"
        );
    }

    #[test]
    fn hand_before_undoes_drops_and_captures() {
        // 黒番: 持ち駒は金．5b には白の成銀がいて，5c の黒の飛で取れる．
        let b = board("4k4/4+s4/4R4/9/9/9/9/9/4K4 b G 1");
        let sq = |col, row| crate::types::Square::new(col, row);
        let gold_drop = Move::new_drop(sq(0, 4), PieceType::Gold);
        assert_eq!(
            hand_before(&b, gold_drop, [0; HAND_KINDS]),
            [0, 0, 0, 0, 1, 0, 0]
        );
        let capture = Move::new_move(sq(4, 2), sq(4, 1), false, 28, PieceType::Rook as u8);
        assert_eq!(
            hand_before(&b, capture, [0, 0, 0, 1, 0, 0, 0]),
            [0; HAND_KINDS]
        );
        // 取った駒が条件に入っていなければ，そのまま．
        assert_eq!(
            hand_before(&b, capture, [1, 0, 0, 0, 0, 0, 0]),
            [1, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn escape_by_interposition_leaves_one_piece_to_the_defender() {
        let b = board("4k4/9/9/9/9/9/9/9/K3L4 w 2Gg 1");
        let drop = Move::new_drop(crate::types::Square::new(4, 4), PieceType::Gold);
        let limit = refutation_hand_by_escape(&b, drop, PieceType::MAX_HAND_COUNT);
        assert_eq!(
            limit,
            [18, 4, 4, 4, 2, 2, 2],
            "金は合計 3 枚のうち 2 枚まで"
        );
    }

    #[test]
    fn contact_check_terminal_is_empty() {
        // 白玉 5a に黒金 5b が接触王手．間が無いので証明駒は空．
        let b = board("4k4/4G4/9/9/9/9/9/9/4K4 w - 1");
        assert_single_check(&b, false);
        assert_eq!(proof_hand(&b, std::iter::empty()), [0; HAND_KINDS]);
    }

    #[test]
    fn distant_check_monopolized_gold_recorded() {
        // 白玉 5a に黒香 5i が離れ王手．黒は金1枚を持ち駒に持つ．
        // 防御(白)は何も持っていないので，攻めが独占する金が証明駒に入る (金=index4)．
        // 香は盤上(持ち駒0)なので記録されない．
        let b = board("4k4/9/9/9/9/9/9/9/K3L4 w G 1");
        assert_single_check(&b, true);
        assert_eq!(proof_hand(&b, std::iter::empty()), [0, 0, 0, 0, 1, 0, 0]);
    }

    #[test]
    fn distant_check_defender_has_gold_not_recorded() {
        // 同上だが防御(白)も金を1枚持つ → 防御が合駒できるので独占記録しない → 空．
        let b = board("4k4/9/9/9/9/9/9/9/K3L4 w Gg 1");
        assert_single_check(&b, true);
        assert_eq!(proof_hand(&b, std::iter::empty()), [0; HAND_KINDS]);
    }

    #[test]
    fn distant_check_monopolized_pawn_recorded_when_legal() {
        // 離れ王手 (香) ＆ 黒が歩2枚持ち．間マス(5b..5h)は二歩でなく歩打ち可能なので
        // 歩独占が記録される (歩=index0=2)．
        let b = board("4k4/9/9/9/9/9/9/9/K3L4 w 2P 1");
        assert_single_check(&b, true);
        assert_eq!(proof_hand(&b, std::iter::empty()), [2, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn distant_check_pawn_skipped_when_nifu_blocks_all() {
        // 白玉 1a に黒角 4d が離れ王手 (対角 1a-2b-3c-4d，間マス=2b,3c)．
        // 白は 2h,3h に歩 → 筋2,3 が二歩 → 間マス 2b,3c 双方で歩打ち不可 → 歩独占は記録しない．
        // 黒は歩1枚を持つが歩は skip されるので証明駒は空．
        let b = board("8k/9/9/5B3/9/9/9/6pp1/K8 w P 1");
        assert_single_check(&b, true);
        assert_eq!(proof_hand(&b, std::iter::empty()), [0; HAND_KINDS]);
    }

    #[test]
    fn no_check_returns_input_unchanged() {
        // 王手が掛かっていなければ補正は無い．
        let b = board("4k4/9/9/9/9/9/9/9/4K4 w - 1");
        assert_eq!(b.checkers_of(b.turn).count(), 0, "setup: no check");
        let input = [1, 2, 3, 0, 0, 0, 0];
        assert_eq!(proof_hand(&b, std::iter::once(input)), input);
    }

    #[test]
    fn proof_hand_covers_every_reply() {
        // 隣接した王手なので補正は無く，2 つの応手の多い方がそのまま残る．
        let b = board("4k4/4G4/9/9/9/9/9/9/4K4 w - 1");
        let children = [[2, 0, 0, 0, 0, 0, 0], [1, 0, 0, 2, 0, 0, 0]];
        assert_eq!(proof_hand(&b, children.into_iter()), [2, 0, 0, 2, 0, 0, 0]);
    }

    // ---- 反証駒 (disproof hand) ----

    #[test]
    fn refutation_hand_is_limited_by_the_weakest_child() {
        // 攻め方が全種類を持っているので，持ち駒の補正は掛からない．
        let b = board("4k4/9/9/9/9/9/9/9/4K4 b RBGSNLP 1");
        let children = [[1, 2, 3, 4, 2, 1, 1], [2, 1, 0, 4, 2, 2, 0]];
        assert_eq!(
            refutation_hand(&b, children.into_iter()),
            [1, 1, 0, 4, 2, 1, 0]
        );
        assert_eq!(
            refutation_hand(&b, std::iter::empty()),
            PieceType::MAX_HAND_COUNT
        );
    }

    #[test]
    fn refutation_hand_removes_checkable_rook_when_attacker_lacks_it() {
        // 黒玉 9a，白玉 5e (露出)，黒番 (攻め)．黒は飛を持っていない．
        // 飛を打てば 5e に筋/段で王手できる → 反証駒から飛を除く．
        let b = board("K8/9/9/9/4k4/9/9/9/9 b - 1");
        assert_eq!(b.turn, Color::Black);
        assert!(b.king_square(Color::White).is_some());
        let out = refutation_hand(&b, std::iter::once([0, 0, 0, 0, 0, 0, 2]));
        assert_eq!(out[6], 0, "rook removed (droppable check on exposed king)");
    }

    #[test]
    fn refutation_hand_keeps_rook_attacker_already_holds() {
        // 黒が飛を持っている → 飛打ちは子探索に含まれる → 反証駒から除かない．
        let b = board("K8/9/9/9/4k4/9/9/9/9 b R 1");
        let out = refutation_hand(&b, std::iter::once([0, 0, 0, 0, 0, 0, 2]));
        assert_eq!(out[6], 2, "held rook is kept");
    }

    #[test]
    fn refutation_hand_keeps_nifu_pawn_but_removes_rook() {
        // 白玉 1a，黒歩が筋1 (1e) にある，黒番．二歩で歩打ち不可 → 歩は残す，飛は除く．
        let b = board("8k/9/9/9/8P/9/9/9/K8 b - 1");
        let out = refutation_hand(&b, std::iter::once([5, 0, 0, 0, 0, 0, 2]));
        assert_eq!(out[0], 5, "pawn kept by nifu");
        assert_eq!(out[6], 0, "rook removed (can drop-check 1a)");
    }
}
