//! 探索ヒューリスティック: df-pn+ / DFPN-E の初期 pn/dn 推定と move ordering．
//!
//! # DFPN-E (Kishimoto et al., NeurIPS 2019) エッジコスト型ヒューリスティック
//!
//! 標準 df-pn+ はノード(局面)の特徴で初期 pn/dn を設定するが，
//! DFPN-E は**エッジ(手)**の特徴に基づくコストを加算する．
//! 展開済みノードではエッジコストをゼロに戻すため，
//! 実質的には初期 pn への加算として機能する．
//!
//! 詰将棋での手の質:
//! - OR ノードの王手: 成+取 > 取/成 > 近い静か手 > 遠い静か手
//! - AND ノードの応手: 合駒(攻め方有利) < 駒取り < 玉の逃げ

use crate::board::Board;
use crate::moves::Move;
use crate::types::{Color, PieceType, Square};

use super::PN_UNIT;

/// `to` への利き数に玉の隣接分を補正する．
///
/// `compute_checkers_at` は玉を除外して利き数を数えるため，玉が `to` に
/// 隣接していれば +1 して玉込みの利き数にする (initial pn/dn 推定用)．
#[cfg_attr(feature = "effect_table", allow(dead_code))]
#[inline]
pub(super) fn king_supports(board: &Board, to: Square, color: crate::types::Color) -> u32 {
    match board.king_square(color) {
        Some(k) => {
            let dc = (k.col() as i32 - to.col() as i32).abs();
            let dr = (k.row() as i32 - to.row() as i32).abs();
            u32::from(dc <= 1 && dr <= 1 && (dc != 0 || dr != 0))
        }
        None => 0,
    }
}

/// `to` への両者の利きの数 `(攻め方, 玉方)`．玉の利きも数える．
#[inline]
fn supports(board: &Board, to: Square, attacker: Color) -> (u32, u32) {
    let count = |side: Color| {
        // effect テーブルがあれば，玉込みの利き数をそのまま引ける．
        #[cfg(feature = "effect_table")]
        return u32::from(board.effect_count(side, to));
        #[cfg(not(feature = "effect_table"))]
        return board.compute_checkers_at(to, side).count() + king_supports(board, to, side);
    };
    (count(attacker), count(attacker.opponent()))
}

/// 攻め方の王手 `m` の後の局面に最初に与える `(pn, dn)`．
///
/// 詰みやすそうなら dn を，そうでなければ pn を 1 単位重くする．詰みやすいとみなすのは，
/// 王手した駒を支える利きが玉方の利きより多い手 (駒打ちは打った駒も 1 と数える) と，
/// 金か銀を取る手．加えて，玉方の利きが 2 つ以上あるマスへの王手は pn を 1 単位重くする．
///
/// 注意: 取った駒の番号は先後込みなので，金・銀を取る手の判定は後手が攻めるときしか
/// 当たらない (先手が取る後手の駒は 16 ずれて [`PieceType::from_u8`] が `None` を返す)．
/// 直すと読む順が変わるため，ここでは従来の結果を保っている．
pub(super) fn init_pn_dn_or(board: &Board, m: Move, attacker: Color) -> (u32, u32) {
    let (attack, defense) = supports(board, m.to_sq(), attacker);
    let well_supported = attack + u32::from(m.is_drop()) > defense;
    let takes_general = matches!(
        PieceType::from_u8(m.captured_piece_raw()),
        Some(PieceType::Gold | PieceType::Silver)
    );
    let promising = well_supported || takes_general;
    let pn = 1 + u32::from(!promising) + u32::from(defense >= 2);
    let dn = 1 + u32::from(promising);
    (pn * PN_UNIT, dn * PN_UNIT)
}

/// 玉方の応手 `m` の後の局面に最初に与える `(pn, dn)`．
///
/// 玉が動く手は重みを付けない．それ以外は，抵抗になりそうなら pn を，そうでなければ dn を
/// 1 単位重くする．抵抗になるとみなすのは，駒を取る手と，動いた先の玉方の利きが攻め方の
/// 利きより多い手 (合駒は打った駒も 1 と数える)．
pub(super) fn init_pn_dn_and(board: &Board, m: Move, attacker: Color) -> (u32, u32) {
    let captures = m.captured_piece_raw() > 0;
    let king_moves = !m.is_drop() && board.king_square(attacker.opponent()) == Some(m.from_sq());
    if king_moves && !captures {
        return (PN_UNIT, PN_UNIT);
    }
    let resists = captures || {
        let (attack, defense) = supports(board, m.to_sq(), attacker);
        defense + u32::from(m.is_drop()) > attack
    };
    let (pn, dn) = if resists { (2, 1) } else { (1, 2) };
    (pn * PN_UNIT, dn * PN_UNIT)
}

/// 駒の強さの目安 (添字は [`PieceType`] の値)．同点の子を並べるためだけに使う．
///
/// 小駒は歩から銀まで強くなり，金の動きをする駒と成っていない大駒を同格，成った大駒と
/// 玉を最上位とする．
const PIECE_WEIGHT: [i32; 15] = [
    0, // (なし)
    10, 20, 20, 30, // 歩 香 桂 銀
    50, 50, 50, // 角 飛 金
    80, // 玉
    50, 50, 50, 50, // と 成香 成桂 成銀
    80, 80, // 馬 龍
];

/// 指し手の見込みを表す値 (小さいほど先に読む)．探索の結果が同点の子を並べるのに使う．
///
/// 玉に近いマスへ，強い駒を動かす・打つ手を先にする．歩・角・飛は，成れるのに成らない手を
/// 大きく後回しにする (成って困るのは打ち歩詰めを避けるときくらいなので)．
pub(super) fn move_brief_eval(m: Move, king_sq: Square, board: &Board) -> i32 {
    let (to, us) = (m.to_sq(), board.turn);
    let moved = match m.drop_piece_type() {
        Some(pt) => Some(pt),
        None => PieceType::from_u8(board.piece_at(m.from_sq()) & 0x0F),
    };
    let arrived = match moved {
        Some(pt) if m.is_promotion() => pt.promoted(),
        other => other,
    };
    let could_promote =
        !m.is_drop() && (m.from_sq().is_promotion_zone(us) || to.is_promotion_zone(us));
    let declines_promotion = could_promote
        && !m.is_promotion()
        && matches!(
            moved,
            Some(PieceType::Pawn | PieceType::Bishop | PieceType::Rook)
        );
    let distance = to
        .col()
        .abs_diff(king_sq.col())
        .max(to.row().abs_diff(king_sq.row()));
    let weight = arrived.map_or(0, |pt| PIECE_WEIGHT[pt as usize]);
    10 * i32::from(distance) - weight + if declines_promotion { 1000 } else { 0 }
}

// === Move ordering keys (探索の手生成順を再現するソートキー) ===

/// 王手生成の生成順を再現する sort key．square index は (file-1)*9+(rank-1) なので raw square で
/// 昇順比較できる．順序: ① 盤上移動 (from-square 昇順 → to-square 昇順 → 不成→成)，② 駒打ち
/// (PAWN,LANCE,KNIGHT,SILVER,GOLD,BISHOP,ROOK 順 → to-square 昇順)．
/// 注: 開き王手/直接王手の細分順は未反映 (直接王手のみの局面では from-square 順で一致)．
fn drop_piece_order(pt: crate::types::PieceType) -> u64 {
    use crate::types::PieceType;
    // 駒打ちの drops[] 順: PAWN 先頭 + KNIGHT,LANCE,SILVER,GOLD,BISHOP,ROOK (桂が香より先)．
    match pt {
        PieceType::Pawn => 0,
        PieceType::Knight => 1,
        PieceType::Lance => 2,
        PieceType::Silver => 3,
        PieceType::Gold => 4,
        PieceType::Bishop => 5,
        PieceType::Rook => 6,
        _ => 7,
    }
}

pub(super) fn check_order_key(
    m: crate::moves::Move,
    discoverers: crate::bitboard::Bitboard,
    def_king: Option<crate::types::Square>,
) -> u64 {
    use crate::types::PieceType;
    if let Some(pt) = m.drop_piece_type() {
        // group 2: 駒打ち王手．駒打ち王手の生成順
        // (PAWN,LANCE,KNIGHT,SILVER,GOLD,BISHOP,ROOK) → 各 check_square 昇順．
        // ⚠ evasion drops[] (KNIGHT,LANCE,..) とは Knight/Lance が逆順なので別 mapping．
        let pmo = match pt {
            PieceType::Pawn => 0u64,
            PieceType::Lance => 1,
            PieceType::Knight => 2,
            PieceType::Silver => 3,
            PieceType::Gold => 4,
            PieceType::Bishop => 5,
            PieceType::Rook => 6,
            _ => 7,
        };
        (2u64 << 42) | (pmo << 7) | (m.to_sq().raw_u8() as u64)
    } else {
        // 盤上移動王手．王手生成順:
        //   ① 開き王手候補 from (= discoverers = blockers_for_king(them) & pieces(us)) を square 昇順で，
        //      各 from は pin-line 外への移動 (純開き王手) → pin-line 上への移動 (直接王手) の順に生成．
        //   ② 非候補 from (直接王手のみ) を square 昇順で生成．
        let from = m.from_sq();
        let to = m.to_sq();
        let pf = if m.is_promotion() { 0u64 } else { 1u64 };
        let disc = discoverers.contains(from);
        let group = if disc { 0u64 } else { 1u64 };
        // 開き王手候補 from 内: pin-line 外 (sub 0) → pin-line 上 (sub 1)．
        let sub = if disc {
            match def_king {
                Some(k) if crate::attack::line_through(k, from).contains(to) => 1u64,
                _ => 0u64,
            }
        } else {
            0u64
        };
        (group << 42)
            | ((from.raw_u8() as u64) << 22)
            | (sub << 21)
            | (pf << 20)
            | ((to.raw_u8() as u64) << 11)
    }
}

/// 盤上移動の駒種を駒種別生成順へ写像する (Evasion 非玉手の group 番号)．
/// PAWN→0, LANCE→1, KNIGHT→2, SILVER→3, BISHOP→4, ROOK→5, GOLD/成駒(金移動)→6, HORSE→7, DRAGON→8．
fn piece_gen_order(raw_pt: u8) -> u64 {
    match raw_pt {
        1 => 0,      // Pawn
        2 => 1,      // Lance
        3 => 2,      // Knight
        4 => 3,      // Silver
        5 => 4,      // Bishop
        6 => 5,      // Rook
        7 => 6,      // Gold
        9..=12 => 6, // と金/成香/成桂/成銀 (金の動き)
        13 => 7,     // Horse
        14 => 8,     // Dragon
        _ => 9,
    }
}

/// 王手回避手の生成順を再現する key．
/// ① 玉移動 (to-square 昇順) → ② 非玉の盤上移動 (駒種 group 順 → from-square 昇順 → 不成/成) →
/// ③ 駒打ち (PAWN..ROOK 順 → to-square 昇順)．`board` は親 (受け方手番) 局面．
pub(super) fn evasion_order_key(board: &crate::board::Board, m: crate::moves::Move) -> u64 {
    if let Some(pt) = m.drop_piece_type() {
        // group 2 (駒打ちは最後)．evasion drop 順は **歩を全マス先に並べ，続いて各 to_sq ごとに
        // drops[] 順 (香→桂→銀→金→角→飛)** で生成する (例: P*8c P*8d P*8e P*8f / L*8c G*8c R*8c
        // / L*8d ...)．歩優先 (bit39) → to_sq 主 (bits 11-) → 駒種 従 (低 bit) とすることで同マス
        // drop が連続し，後回しの列で先の駒から順に読まれる (中合い G*8c が後回しになる)．
        let pawn_first = if pt == crate::types::PieceType::Pawn {
            0u64
        } else {
            1u64
        };
        (2u64 << 40)
            | (pawn_first << 39)
            | ((m.to_sq().raw_u8() as u64) << 11)
            | drop_piece_order(pt)
    } else {
        let from = m.from_sq().raw_u8() as u64;
        let to = m.to_sq().raw_u8() as u64;
        let pf = if m.is_promotion() { 0u64 } else { 1u64 };
        let own_king = board.king_square(board.turn);
        if own_king == Some(m.from_sq()) {
            // group 0: 玉移動 (to-square 昇順)．
            to << 11
        } else {
            // group 1: 非玉の盤上移動 (駒種 group → from 昇順 → 成/不成 → to 昇順)．
            let raw_pt = board.piece_at(m.from_sq()) & 0x0F;
            let go = piece_gen_order(raw_pt);
            (1u64 << 40) | (go << 30) | (from << 20) | (pf << 19) | (to << 11)
        }
    }
}
