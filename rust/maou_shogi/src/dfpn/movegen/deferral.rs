//! 似た手の後回し．
//!
//! 同じマスへの合駒や，成る手と成らない手は，片方の結論がもう片方にもほぼ当てはまる．
//! これらを同時に読み始めると，同じ難しさを何重にも数えて pn が膨らむ．そこで，似た手を
//! 1 つの「列」にまとめ，列の中では前の手の結論が出るまで後の手を候補に入れない．
//!
//! 似た手とみなすのは次の 3 通り．
//! - 玉方が同じマスへ打つ合駒．
//! - 玉方の合駒のうち，攻め方がただで取れて，逆王手にもならないもの (マスが違ってもよい)．
//! - 攻め方・玉方とも，同じ駒が同じマスへ動く，成る手と成らない手．
//!
//! 列は手の並び順に沿って作るので，先に並んだ手ほど先に読まれる．この仕組みは
//! KomoringHeights の手の展開の遅延を参考にした．

use crate::attack;
use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, PieceType, Square};

/// 列に属さない手の印．
pub(crate) const NO_CHAIN: u8 = u8::MAX;

/// 1 局面で作る列の数の上限．これを超えた分の手は後回しにせず，すべて同時に読む．
const MAX_CHAINS: usize = 10;

/// 似ているかどうかを決める，手の特徴．
#[derive(Clone, Copy)]
enum Trait {
    /// 合駒．`idle` は，攻め方がただで取れて逆王手にもならないこと．
    Interposition { to: Square, idle: bool },
    /// 成るか成らないかを選べる移動．
    Promotable { from: Square, to: Square },
}

impl Trait {
    fn resembles(self, other: Trait) -> bool {
        match (self, other) {
            (
                Trait::Interposition { to, idle },
                Trait::Interposition {
                    to: other_to,
                    idle: other_idle,
                },
            ) => to == other_to || (idle && other_idle),
            (
                Trait::Promotable { from, to },
                Trait::Promotable {
                    from: other_from,
                    to: other_to,
                },
            ) => from == other_from && to == other_to,
            _ => false,
        }
    }
}

/// 各手が属する列の番号を `chains` へ書く (属さない手は [`NO_CHAIN`])．
///
/// `board` は手を指す前の局面．手は読みたい順に並んでいること．
pub(crate) fn assign_chains(board: &Board, moves: &[Move], attacker: Color, chains: &mut Vec<u8>) {
    // 列ごとに，最後に加わった手の特徴を覚えておく．
    let mut tails: [Option<Trait>; MAX_CHAINS] = [None; MAX_CHAINS];
    chains.clear();
    chains.extend(moves.iter().map(|&m| {
        let Some(this) = trait_of(board, m, attacker) else {
            return NO_CHAIN;
        };
        // 似た手で終わる列，それが無ければ空いている列へ加える．列は前から詰めて使う．
        let joined = tails
            .iter()
            .position(|tail| tail.is_none_or(|last| last.resembles(this)));
        match joined {
            Some(chain) => {
                tails[chain] = Some(this);
                chain as u8
            }
            None => NO_CHAIN,
        }
    }));
}

/// 後回しの対象になる手なら，その特徴を返す．
fn trait_of(board: &Board, m: Move, attacker: Color) -> Option<Trait> {
    let (us, to) = (board.turn, m.to_sq());
    if let Some(pt) = m.drop_piece_type() {
        // 攻め方の駒打ちは，駒種ごとに王手の性質が違うので対象にしない．
        return (us != attacker).then(|| Trait::Interposition {
            to,
            idle: !board.is_attacked_by(to, us) && !attacks_king(board, us, pt, to, attacker),
        });
    }
    let from = m.from_sq();
    if !from.is_promotion_zone(us) && !to.is_promotion_zone(us) {
        return None;
    }
    // 成って損をすることがまず無い駒だけを対象にする．
    let nearly_always_promotes = match PieceType::from_u8(board.piece_at(from) & 0x0F) {
        Some(PieceType::Pawn | PieceType::Bishop | PieceType::Rook) => true,
        // 香は，成らずに残る利きが 1 マスしか無い段へ進むときだけ．
        Some(PieceType::Lance) => to.row() == if us == Color::Black { 1 } else { 7 },
        _ => false,
    };
    nearly_always_promotes.then_some(Trait::Promotable { from, to })
}

/// `us` の駒 `pt` が `sq` にいると，`king_of` の玉に利くか．
fn attacks_king(board: &Board, us: Color, pt: PieceType, sq: Square, king_of: Color) -> bool {
    board
        .king_square(king_of)
        .is_some_and(|king| attack::piece_attacks(us, pt, sq, board.all_occupied()).contains(king))
}

/// 列ごとに，結論の出ていない手がすでに候補へ入っているかを覚える．
#[derive(Default)]
pub(crate) struct OpenChains(u16);

impl OpenChains {
    /// 列 `chain` の手を今は読まずに待たせるべきか．
    #[inline]
    pub(crate) fn is_waiting(&self, chain: u8) -> bool {
        chain != NO_CHAIN && self.0 >> chain & 1 == 1
    }

    /// 列 `chain` に，結論の出ていない手が加わったことを記録する．
    #[inline]
    pub(crate) fn mark(&mut self, chain: u8) {
        if chain != NO_CHAIN {
            self.0 |= 1 << chain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chains_of(sfen: &str, attacker: Color, moves: &[Move]) -> Vec<u8> {
        let mut board = Board::empty();
        board.set_sfen(sfen).unwrap();
        let mut chains = Vec::new();
        assign_chains(&board, moves, attacker, &mut chains);
        chains
    }

    /// 白玉 5a に黒の香 5i の王手．白の応手を考える．
    const LANCE_CHECK: &str = "4k4/9/9/9/9/9/9/9/K3L4 w 2P2L2N 1";

    #[test]
    fn interpositions_on_one_square_form_a_chain() {
        let to = Square::new(4, 1); // 玉の隣なので玉の支えがある
        let moves =
            [PieceType::Pawn, PieceType::Lance, PieceType::Knight].map(|pt| Move::new_drop(to, pt));
        assert_eq!(chains_of(LANCE_CHECK, Color::Black, &moves), [0, 0, 0]);
    }

    #[test]
    fn supported_interpositions_on_different_squares_stay_apart() {
        let near = Move::new_drop(Square::new(4, 1), PieceType::Pawn);
        let far = Move::new_drop(Square::new(4, 4), PieceType::Pawn);
        assert_eq!(chains_of(LANCE_CHECK, Color::Black, &[near, far]), [0, 1]);
    }

    #[test]
    fn idle_interpositions_share_a_chain_across_squares() {
        let moves = [3, 4, 5].map(|row| Move::new_drop(Square::new(4, row), PieceType::Pawn));
        assert_eq!(chains_of(LANCE_CHECK, Color::Black, &moves), [0, 0, 0]);
    }

    #[test]
    fn attackers_drops_are_never_deferred() {
        let moves =
            [PieceType::Gold, PieceType::Silver].map(|pt| Move::new_drop(Square::new(4, 1), pt));
        let chains = chains_of("4k4/9/9/9/9/9/9/9/K8 b GS 1", Color::Black, &moves);
        assert_eq!(chains, [NO_CHAIN, NO_CHAIN]);
    }

    #[test]
    fn promotion_choice_forms_a_chain_except_for_silver() {
        let (from, to) = (Square::new(4, 4), Square::new(4, 2));
        let pair = |pt: PieceType| {
            [true, false].map(|promote| Move::new_move(from, to, promote, 0, pt as u8))
        };
        let rook = chains_of(
            "4k4/9/9/9/4R4/9/9/9/K8 b - 1",
            Color::Black,
            &pair(PieceType::Rook),
        );
        assert_eq!(rook, [0, 0]);
        let silver = chains_of(
            "4k4/9/9/9/4S4/9/9/9/K8 b - 1",
            Color::Black,
            &pair(PieceType::Silver),
        );
        assert_eq!(silver, [NO_CHAIN, NO_CHAIN]);
    }

    #[test]
    fn chain_waits_only_while_a_member_is_unsettled() {
        let mut open = OpenChains::default();
        assert!(!open.is_waiting(3));
        open.mark(3);
        open.mark(NO_CHAIN);
        assert!(open.is_waiting(3));
        assert!(!open.is_waiting(2));
        assert!(!open.is_waiting(NO_CHAIN));
    }
}
