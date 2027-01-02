//! 合流による二重計上の補正．
//!
//! 違う手順で同じ局面へ合流すると，その局面の難しさが，分かれ目のノードで 2 つの子から
//! 重ねて足される．合流のたびに倍になりうるので，放っておくと pn/dn が実際の難しさから
//! 大きく離れ，読むべき手が後回しになる．
//!
//! ここでは，これから読む局面へ別の経路から来た記録が置換表に残っていないかを調べる．
//! 残っていれば，その経路を 1 手ずつさかのぼり，今の経路とぶつかった所を分かれ目とみなして，
//! そこで分かれた 2 つの子を和ではなく最大値でまとめさせる．
//!
//! 置換表に親を覚えておいて分かれ目を探す方法は長井歩の df-pn の研究による．影響が小さい
//! 所で打ち切る条件は KomoringHeights を参考にした．

use crate::board::Board;
use crate::dfpn::search_result::{Hand, PnDn};
use crate::dfpn::solver::DfPnSolver;
use crate::dfpn::tt::TranspositionTable;

/// 1 手さかのぼる間に値がこれより大きく増えたら，増えた分はほかの手から来ており，二重に
/// 数えた影響は小さいとみなす．
const NEGLIGIBLE_ABOVE: PnDn = 6;

/// 合流する 2 つの経路の分かれ目．
struct Junction {
    /// 今の経路での分かれ目の深さ．
    depth: usize,
    /// 分かれ目が攻め方のノードか．
    or_node: bool,
    /// 分かれ目から，もう一方の経路へ進んだ子．
    other_child: (u64, Hand),
}

impl DfPnSolver {
    /// 今のノード (経路の末尾) の先頭の子が別の経路と合流するなら，分かれ目のノードで
    /// 二重に数えないようにする．
    pub(super) fn correct_double_count(&mut self, tt: &TranspositionTable, board: &Board) {
        let Some(Junction {
            depth,
            or_node,
            other_child,
        }) = self.find_junction(tt, board)
        else {
            return;
        };
        self.dag_fires += 1;

        // 分かれ目までの途中に，値の大半がほかの手から来ているノードがあれば，直しても
        // ほとんど変わらない．
        let (upstream, downstream) = self.expansion_stack.split_at_mut(depth + 1);
        let above_current = downstream.len() - 1;
        let drowned_out = downstream[..above_current].iter().any(|node| {
            node.is_or_node() == or_node && node.delta_besides_front() > NEGLIGIBLE_ABOVE
        });
        if !drowned_out {
            upstream[depth].merge_front_with(other_child);
        }
    }

    /// 先頭の子へ来る別の経路を置換表の記録でさかのぼり，今の経路との分かれ目を探す．
    fn find_junction(&self, tt: &TranspositionTable, board: &Board) -> Option<Junction> {
        let (current, ancestors) = self.expansion_stack.split_last()?;
        let next_move = current.front_move();
        // さかのぼっている局面と，その 1 手前が攻め方の手番か．
        let mut position = (
            board.board_hash_after(next_move),
            board.hand_after(next_move, self.attacker),
        );
        let mut or_node = current.is_or_node();
        // 1 つ先 (子の側) の値と，そこから大きく増えずに続いているか．
        let (mut later_pn, mut later_dn) = (PnDn::MAX, PnDn::MAX);
        let (mut pn_steady, mut dn_steady) = (true, true);

        for step in 0..ancestors.len() {
            let parent = tt.known_parent(position.0, position.1)?;
            if step == 0 && parent.key_hand == current.key_hand() {
                return None; // 記録に残っているのは今の経路そのもの．
            }
            pn_steady &= parent.pn <= later_pn.saturating_add(NEGLIGIBLE_ABOVE);
            dn_steady &= parent.dn <= later_dn.saturating_add(NEGLIGIBLE_ABOVE);
            if !pn_steady && !dn_steady {
                return None;
            }
            let met = ancestors
                .iter()
                .rposition(|node| node.key_hand() == parent.key_hand);
            if let Some(depth) = met {
                // 和でまとめるのは，攻め方のノードでは dn，玉方のノードでは pn．
                let summed_is_steady = if or_node { dn_steady } else { pn_steady };
                return summed_is_steady.then_some(Junction {
                    depth,
                    or_node,
                    other_child: position,
                });
            }
            position = parent.key_hand;
            (later_pn, later_dn) = (parent.pn, parent.dn);
            or_node = !or_node;
        }
        None
    }
}
