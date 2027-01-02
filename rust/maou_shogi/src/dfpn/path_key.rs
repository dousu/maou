//! 探索経路を表す 64bit のハッシュ (path key)．
//!
//! 千日手の結果は局面だけでは決まらず，そこへ至る経路にも依存する．そこで千日手の記録
//! ([`super::tt`]) は，局面ではなく経路を鍵にして引く．
//!
//! 経路の鍵は「何手目に何を指したか」を 1 手ずつ 64bit 値へ混ぜ，XOR で重ねた値とする．
//! 手数も混ぜるので，同じ手を違う順で指した経路は別の鍵になる．経路を鍵にして千日手を
//! 記録する考え方は KomoringHeights を参考にした．

use crate::moves::Move;

/// [`Move`] の値のうち，どの手かを決める下位ビット (移動先 7 + 移動元か打つ駒 7 + 成り 1)．
/// 上位には取った駒などの付随情報が入るので混ぜない．
const MOVE_ID_BITS: u32 = 0x7FFF;

/// 現在の経路の鍵 `path_key` から，`ply` 手目に `m` を指した後の鍵を返す．
///
/// XOR で重ねるだけなので，同じ引数でもう一度呼ぶと元の鍵へ戻る．
#[inline]
pub(super) fn path_key_after(path_key: u64, m: Move, ply: usize) -> u64 {
    path_key ^ scramble(((ply as u64) << 32) | u64::from(m.raw_u32() & MOVE_ID_BITS))
}

/// 近い値どうしがばらばらの 64bit 値になるように混ぜる (splitmix64 の攪拌関数)．
///
/// 手ごとの乱数表を持つ代わりに計算で済ませる．表は手数の上限だけ場所を取り，引くたびに
/// メモリを読むことになる．
#[inline]
const fn scramble(x: u64) -> u64 {
    let x = x.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::movegen;

    fn first_move(sfen: &str) -> (Board, Move) {
        let mut b = Board::empty();
        b.set_sfen(sfen).unwrap();
        let m = movegen::generate_legal_moves(&mut b)[0];
        (b, m)
    }

    #[test]
    fn xor_roundtrip_is_identity() {
        // before == after なので 2 回適用で元に戻る．
        let (_b, m) = first_move("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let k0 = 0x1234_5678_9ABC_DEF0u64;
        let k1 = path_key_after(k0, m, 3);
        assert_ne!(k1, k0, "a move must change the path key");
        assert_eq!(
            path_key_after(k1, m, 3),
            k0,
            "XOR diff must be self-inverse"
        );
    }

    #[test]
    fn depth_changes_contribution() {
        // 同じ手でも深さが違えば寄与が違う (順序入替えの衝突回避)．
        let (_b, m) = first_move("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        assert_ne!(path_key_after(0, m, 2), path_key_after(0, m, 5));
    }

    #[test]
    fn deterministic() {
        let (_b, m) = first_move("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        assert_eq!(path_key_after(42, m, 4), path_key_after(42, m, 4));
    }
}
