//! df-pn の探索本体と，ノードの展開．
//!
//! 探索は [`DfPnSolver::run_search_at_len`] から始まり，次の 3 つを繰り返す．
//! - ノードを開く: 手を生成し，子ごとに置換表を引いて [`expansion::ExpandedNode`] を作る．
//! - 先頭の子を読み，結果をノードと置換表へ反映する．
//! - pn か dn が閾値に達したら親へ戻る．
//!
//! 1 スレッドで動く．置換表は [`DfPnSolver`] に持たせず `&mut` で渡す (手の生成に使う
//! `&mut self` と借用が重ならないように)．
//!
//! ## 読む量を減らす工夫
//! - **1 手詰の先読み**: 玉方の手を初めて読むとき，その先の 1 手詰と「王手が無い」を，
//!   ノードを開かずに見つける ([`DfPnSolver::check_obvious_final_or_node`])．
//! - **似た手の後回し**: 同じマスへの合駒や成・不成は，先の手の結論が出るまで待たせる
//!   ([`super::movegen::deferral`])．
//! - **持ち駒をまたいだ再利用**: 置換表は盤面だけを鍵にして引き，持ち駒の大小で記録を
//!   使い回す ([`super::tt`])．
//! - **合流の補正**: 同じ局面へ合流する子の難しさを二重に足さない ([`double_count`])．
//!
//! ## 結論の確かめ方
//! 探索の pn/dn だけでは，経路によって結論が変わる局面で誤ることがありうる．詰みを返す前に，
//! 玉方のすべての合法手について手順を指し直して確かめる ([`pv`])．
//!
//! 全体の組み立ては，df-pn (長井歩) と，その改良をまとめた詰将棋ソルバー KomoringHeights を
//! 参考にした．

mod double_count;
pub(crate) mod expansion;
mod pv;

/// solve 1 回で確保する主 TT の要素数を決める (`TTSIZE` env で上書き可)．
///
/// **サイズの元は「どれだけノードを置く見込みか」であって「どこで打ち切るか」
/// ではない．** 時間でだけ止める用途 (USI `go mate`) は `max_nodes` に
/// `u64::MAX` を置くしかないので，呼び出し側は
/// [`super::DfPnSolver::set_tt_nodes_hint`] で切り離せる．
///
/// `warm_tt_pool` が**同じ式**を使う必要があるため関数に括り出してある —
/// ずれると温めたバケットと実際に要求されるバケットが食い違い，
/// warm が丸ごと無駄になる (プールはサイズ別バケットなので静かに外れる)．
pub(super) fn tt_entries_for(budget_nodes: u64, min_tt_entries: usize) -> usize {
    if let Ok(s) = std::env::var("TTSIZE") {
        return s.parse::<usize>().unwrap_or(1 << 23).max(1 << 12);
    }
    // floor は既定 1<<18 (production)．leaf-mate ソルバは min_tt_entries を
    // 小さくして per-leaf の TT 確保コストを下げる (new_leaf_mate)．
    ((budget_nodes as usize).saturating_mul(2)).clamp(min_tt_entries, 1 << 23)
}

use super::heuristics::{check_order_key, evasion_order_key};
use super::mate_len::{MateLen, UNLIMITED_PLIES};
use super::movegen::deferral::{assign_chains, OpenChains};
use super::path_key::path_key_after;
use super::search_result::{BitSet64, PnDn, SearchResult, K_INFINITE_PN_DN};
use super::solver::{DfPnSolver, ProgressSample, SearchReport, StopReason, TsumeResult};
use super::tt::TranspositionTable;
use crate::board::Board;
use expansion::{Children, ExpandedNode, TOO_LARGE_TO_SUM};

/// init_pn_dn (unit-16) を pn/dn unit=2 へ縮約する除数．
const DIV: u64 = 8;

/// move のδ値を sum で計上すべきか判定する．
/// 基本は true (sum)．OR node で「2/3 段目 (受け方先) への香の成/不成 (玉が直前にいる)」のみ
/// false (max) を返す = 似た子局面で過小評価を避ける．`board` は親局面 (この手を指す側の手番)．
fn is_sum_delta_node(board: &Board, m: crate::moves::Move, or_node: bool) -> bool {
    use crate::types::{Color, PieceType};
    if m.is_drop() || !or_node {
        return true;
    }
    let from = m.from_sq();
    // 移動駒種 (raw piece type の下位 4bit)．香 = Lance のみ判定対象．
    if (board.piece_at(from) & 0x0F) != PieceType::Lance as u8 {
        return true;
    }
    let to = m.to_sq();
    let to_raw = to.raw_u8();
    let rank0 = (to_raw % 9) as i32; // 0-based rank (rank1=0 .. rank9=8)
    let king = match board.king_square(board.turn.opponent()) {
        Some(k) => k.raw_u8() as i32,
        None => return true,
    };
    let to_i = to_raw as i32;
    // 黒番は to が rank2/3 (rank0∈{1,2}) かつ玉が to の 1 つ上 (rank 減 = raw-1)．
    // 白番は to が rank7/8 (rank0∈{6,7}) かつ玉が to の 1 つ下 (rank 増 = raw+1)．
    let hit = if board.turn == Color::Black {
        (rank0 == 1 || rank0 == 2) && king == to_i - 1
    } else {
        (rank0 == 6 || rank0 == 7) && king == to_i + 1
    };
    !hit
}

/// look-ahead 不詰判定に `does_have_mate_possibility` (blocker 無視 over-approx) を使う．
/// **default ON** (`NODHMP` で opt-out)．exact `!has_checks` だと blocker で塞がれた王手候補を
/// 即 disproof してしまうが (例: 王手0 でも香の成り候補がある局面)，over-approx は詰みの可能性が
/// 残る局面を defer するため取りこぼしを避ける (sound)．
pub(super) fn dhmp_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("NODHMP").is_err())
}

/// look-ahead 1 手詰 scan を玉から距離 ≤2 候補に限定する (default ON; `NONEAR2` で opt-out)．
/// 距離 ≤2 は full scan と node 不変かつ sound (per-candidate verify)．遠方候補の検証・do_move
/// fallback を省き do_moves を削減する ([`super::solver::mate1ply_cached_near2`])．
pub(super) fn near2_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("NONEAR2").is_err())
}

/// `HAND` env: 指定 sfen prefix のノードの final 結果 (proof/disproof hand) を dump する診断用．
pub(super) fn hand_prefix() -> Option<String> {
    static C: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::env::var("HAND").ok().filter(|s| !s.is_empty()))
        .clone()
}

/// `SEED` env: 指定 sfen prefix の親ノードで各子の look_up 結果 (TT/cross-hand) と look-ahead
/// 前後を dump する診断．child loop の per-child hot path で参照するため，env::var ではなく
/// OnceLock で 1 回読みして借用を返す (clone しない = 20.2M children/39te での lock+alloc を回避)．
fn seed_prefix() -> &'static Option<String> {
    static C: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::env::var("SEED").ok().filter(|s| !s.is_empty()))
}

/// `NODAG` env: 合流の補正 ([`double_count`]) を無効化する診断用 (process 内 1 回読み)．
fn no_dag() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("NODAG").is_ok())
}

/// `VDIAG` env: STRICT verify ([`DfPnSolver::verify_proof`]) の判定を局面ごとに dump する
/// 診断用 (process 内 1 回読み)．偽証明 (`STRICT VERIFY None`) が **どの分岐で** 生じたかを
/// 局所化する — OR (proven child 無し) / AND (逃れ手あり) / 千日手拒否 / budget 枯渇の区別．
/// verify は proven 後に 1 回だけ走るため探索 hot path には乗らない．
pub(super) fn vdiag_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("VDIAG").is_ok())
}

/// `DFPN_STATS` env: solve 終了時の統計サマリ (`[dfpn] root ...`) を stderr に出す診断用
/// (process 内 1 回読み)．default OFF — leaf-mate 統合探索や棋譜解析では solve が
/// 局面ごと・葉ごとに大量に走るため，常時出力だと stderr が診断行で溢れる．
fn dfpn_stats_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("DFPN_STATS").is_ok())
}

thread_local! {
    /// do_moves per-site breakdown (DMBREAK 報告用; solve 毎に reset)．
    /// [0]=読む子へ進む手 [1]=(未使用) [2]=look-ahead [3]=proof-hand(1手詰).
    static DM_SITE: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
    /// PROF per-phase 累積時間(ns) / 呼び出し回数 (PROF 報告用; solve 毎に reset)．
    /// idx: 0=movegen 1=tt_lookup 2=lookahead(check_obvious) 3=dag(合流の補正) 4=build 全体.
    static PROF_NS: std::cell::Cell<[u64; 12]> = const { std::cell::Cell::new([0; 12]) };
    static PROF_CNT: std::cell::Cell<[u64; 12]> = const { std::cell::Cell::new([0; 12]) };
}

/// `PROF` env: mid 探索の per-phase 時間内訳を report する (process 内 1 回読み)．
/// off 時は `then(Instant::now)` の bool 評価のみで実質ゼロコスト．
#[inline]
fn prof_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("PROF").is_ok())
}
#[inline]
fn prof_add(idx: usize, ns: u64) {
    PROF_NS.with(|c| {
        let mut a = c.get();
        a[idx] += ns;
        c.set(a);
    });
    PROF_CNT.with(|c| {
        let mut a = c.get();
        a[idx] += 1;
        c.set(a);
    });
}

/// do_moves per-site カウンタを 1 増やす (idx: 0=step 1=dag 2=lookahead 3=proofhand)．
#[inline]
fn dm_bump(idx: usize) {
    DM_SITE.with(|c| {
        let mut a = c.get();
        a[idx] += 1;
        c.set(a);
    });
}

/// [diag] SPROF env: find_shortest の pass 別に反証構造 (node 種別/終端原因/子構成/
/// 残 len 分布) を集計する．off 時は OnceLock bool 分岐のみで実質ゼロコスト．
#[derive(Clone, Copy)]
struct Sprof {
    bx_or: u64,
    bx_and: u64,
    bx_or_first: u64,
    bx_and_first: u64,
    t_or_no_check: u64,
    t_and_mated: u64,
    t_budget_or: u64,
    t_budget_and: u64,
    c_dom: u64,
    c_rep: u64,
    or_children: u64,
    or_drops: u64,
    or_seed_proven: u64,
    or_seed_disproven: u64,
    and_children: u64,
    la_mate1: u64,
    la_no_mate: u64,
    la_budget_gate: u64,
    stash_hit: u64,
    or_len_hist: [u64; 48],
    and_len_hist: [u64; 48],
}

impl Sprof {
    const ZERO: Sprof = Sprof {
        bx_or: 0,
        bx_and: 0,
        bx_or_first: 0,
        bx_and_first: 0,
        t_or_no_check: 0,
        t_and_mated: 0,
        t_budget_or: 0,
        t_budget_and: 0,
        c_dom: 0,
        c_rep: 0,
        or_children: 0,
        or_drops: 0,
        or_seed_proven: 0,
        or_seed_disproven: 0,
        and_children: 0,
        la_mate1: 0,
        la_no_mate: 0,
        la_budget_gate: 0,
        stash_hit: 0,
        or_len_hist: [0; 48],
        and_len_hist: [0; 48],
    };
}

thread_local! {
    static SPROF: std::cell::RefCell<Sprof> = const { std::cell::RefCell::new(Sprof::ZERO) };
    /// [diag] build 回数 per distinct node (full hash key; pass 毎 reset)．
    static SPROF_SEEN: std::cell::RefCell<rustc_hash::FxHashMap<u64, u32>> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
    /// [diag] build 回数 per distinct (node, path_key) (pass 毎 reset)．
    /// 同一 path 経由の rebuild = path-keyed expansion cache の捕捉上限．
    static SPROF_SEEN_PATH: std::cell::RefCell<rustc_hash::FxHashMap<(u64, u64), u32>> =
        std::cell::RefCell::new(rustc_hash::FxHashMap::default());
    /// [diag] stack level 別「pop 済み子 (= 親健在なら stash 到達可能)」hash 集合．
    /// level L のノードが pop されたら set[L+1] (その子らの stash) は無効化 (clear)．
    static SPROF_POPPED: std::cell::RefCell<Vec<rustc_hash::FxHashSet<u64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// [diag] 子 pop 時に記録: level `cidx` の hash を stash 到達可能集合へ，子自身の
/// stash (level cidx+1) は無効化．
fn sprof_stash_pop(cidx: usize, hash: u64) {
    if !sprof_enabled() {
        return;
    }
    SPROF_POPPED.with(|c| {
        let mut v = c.borrow_mut();
        if v.len() <= cidx + 1 {
            v.resize_with(cidx + 2, Default::default);
        }
        v[cidx + 1].clear();
        v[cidx].insert(hash);
    });
}

/// [diag] ノードを開く直前に判定: この (level, hash) は stash 到達可能な rebuild か．
fn sprof_stash_check(level: usize, hash: u64) {
    if !sprof_enabled() {
        return;
    }
    let hit = SPROF_POPPED.with(|c| {
        c.borrow()
            .get(level)
            .map(|s| s.contains(&hash))
            .unwrap_or(false)
    });
    if hit {
        sprof(|s| s.stash_hit += 1);
    }
}

#[inline]
fn sprof_enabled() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("SPROF").is_ok())
}

#[inline]
fn sprof<F: FnOnce(&mut Sprof)>(f: F) {
    if sprof_enabled() {
        SPROF.with(|c| f(&mut c.borrow_mut()));
    }
}

fn sprof_reset() {
    if sprof_enabled() {
        SPROF.with(|c| *c.borrow_mut() = Sprof::ZERO);
        SPROF_SEEN.with(|c| c.borrow_mut().clear());
        SPROF_SEEN_PATH.with(|c| c.borrow_mut().clear());
        SPROF_POPPED.with(|c| c.borrow_mut().clear());
    }
}

fn sprof_report(tag: &str) {
    if !sprof_enabled() {
        return;
    }
    SPROF.with(|c| {
        let s = c.borrow();
        eprintln!(
            "[sprof] pass {tag}: built or={} (first={}) and={} (first={}) | term: or_no_check={} and_mated={} budget(or/and)={}/{} | child-cut: dom={} rep={}",
            s.bx_or, s.bx_or_first, s.bx_and, s.bx_and_first, s.t_or_no_check, s.t_and_mated, s.t_budget_or, s.t_budget_and, s.c_dom, s.c_rep
        );
        eprintln!(
            "[sprof]   children: or={} (drops={} seed_prov={} seed_disp={}) and={} | lookahead: mate1={} no_mate={} budget_gate={} | stash_hit={}",
            s.or_children,
            s.or_drops,
            s.or_seed_proven,
            s.or_seed_disproven,
            s.and_children,
            s.la_mate1,
            s.la_no_mate,
            s.la_budget_gate,
            s.stash_hit
        );
        let fmt_hist = |h: &[u64; 48]| -> String {
            h.iter()
                .enumerate()
                .filter(|(_, &v)| v > 0)
                .map(|(i, &v)| {
                    if i == 47 {
                        format!("MAX:{v}")
                    } else {
                        format!("{i}:{v}")
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        eprintln!("[sprof]   or_len_hist  {}", fmt_hist(&s.or_len_hist));
        eprintln!("[sprof]   and_len_hist {}", fmt_hist(&s.and_len_hist));
    });
    SPROF_SEEN.with(|c| {
        let seen = c.borrow();
        // 再訪分布: visit 回数 k のノード数と，k>=2 ノードが占める再 build 総数．
        let mut by_k = [0u64; 9]; // 1..=8, [8]=9+
        let mut rebuilds_total = 0u64;
        let mut max_k = 0u32;
        for &k in seen.values() {
            by_k[((k as usize).min(9)) - 1] += 1;
            rebuilds_total += (k as u64) - 1;
            max_k = max_k.max(k);
        }
        let dist = by_k
            .iter()
            .enumerate()
            .filter(|(_, &v)| v > 0)
            .map(|(i, &v)| {
                if i == 8 {
                    format!("9+:{v}")
                } else {
                    format!("{}:{v}", i + 1)
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "[sprof]   revisit: distinct={} rebuilds={} max_visits={} dist(visits:count) {}",
            seen.len(),
            rebuilds_total,
            max_k,
            dist
        );
    });
    SPROF_SEEN_PATH.with(|c| {
        let seen = c.borrow();
        let rebuilds_same_path: u64 = seen.values().map(|&k| (k as u64) - 1).sum();
        eprintln!(
            "[sprof]   revisit(same-path): distinct(node,path)={} same_path_rebuilds={}",
            seen.len(),
            rebuilds_same_path
        );
    });
}

/// 子の一覧 ([`Children`]) の使い回し．
///
/// ノードごとに確保し直すと，39 手詰 (約 310 万ノードのとき) で 1,900 万回近い確保と解放に
/// なる．読み終えたノードの領域を容量ごと取っておき，次のノードで使う．中身は取り出すときに
/// 空にするので，探索の結果には影響しない．
#[derive(Default)]
pub(super) struct BufPool {
    spare: Vec<Children>,
}

impl BufPool {
    fn take(&mut self) -> Children {
        let mut children = self.spare.pop().unwrap_or_default();
        children.clear();
        children
    }
    fn give_back(&mut self, children: Children) {
        self.spare.push(children);
    }
    fn clear(&mut self) {
        self.spare.clear();
    }
}

/// 子局面へ渡す len 予算．透過中合い (chain マス) drop は無駄合いゆえ len を減じず 1 増やす
/// (直後の攻め方取り返しの 1 減と相殺 → 合駒+取り返し pair の len コスト 0 = 無駄合い-free)．
/// 手数無制限 (first-mate) では credit せず → canonical anchor / first-mate 挙動 不変．
#[inline]
fn child_len(
    chain_sqs: &crate::bitboard::Bitboard,
    m: crate::moves::Move,
    len: MateLen,
) -> MateLen {
    if len < MateLen::UNLIMITED && m.is_drop() && chain_sqs.contains(m.to_sq()) {
        len.longer_by(1)
    } else {
        len.shorter_by(1)
    }
}

impl DfPnSolver {
    /// mid 探索の root (反復深化 + 診断)．production `solve()` の唯一の engine．
    /// 詰将棋を解き [`TsumeResult`] のみ返す (診断メタデータは捨てる)．
    /// メタデータが必要な場合は [`Self::solve_report_impl`] を使う．
    pub(super) fn solve_impl(&mut self, board: &mut Board) -> TsumeResult {
        self.solve_report_impl(board).result
    }

    /// 詰将棋を解き，結果 + 診断メタデータ ([`SearchReport`]) を構築して返す (探索本体)．
    pub(super) fn solve_report_impl(&mut self, board: &mut Board) -> SearchReport {
        // 攻め方の決定．`defensive` のときだけ root を AND ノード (受け方の手番) にする．
        // 以降の探索・TT・proof_hand は全て `board.turn == self.attacker` の相対判定なので
        // この 1 箇所で攻守どちらの向きにも切り替わる．
        self.attacker = if self.defensive {
            board.turn.opponent()
        } else {
            board.turn
        };
        self.nodes = 0;
        self.path_depths.clear();
        self.expansion_stack.clear();
        self.expansion_buf_pool.clear();
        self.dag_fires = 0;
        self.dom_path.clear();
        self.dom_fires = 0;
        self.progress.clear();
        DM_SITE.with(|c| c.set([0; 4]));
        PROF_NS.with(|c| c.set([0; 12]));
        PROF_CNT.with(|c| c.set([0; 12]));
        super::movegen::reset_legal_quick_dm();
        crate::movegen::reset_pawn_drop_mate_dm();
        crate::board::reset_do_move_count();
        super::movegen::mate1ply::reset_mate_cand_stats();
        super::movegen::mate1ply::reset_mate1ply_stats();
        self.timed_out = false;
        self.start_time = std::time::Instant::now();

        // len-aware TT (local; 再帰へ &mut で渡す)．サイズは budget 比例で確保し，満杯時は
        // GC (maybe_collect_garbage) で低 amount entry を間引く．`TTSIZE` で entry 数を上書き可．
        let size = tt_entries_for(
            self.tt_nodes_hint.unwrap_or(self.max_nodes),
            self.min_tt_entries,
        );
        // 千日手テーブルも固定サイズ (generation GC で bound)．既定は主 TT と同数
        // (24 byte/entry ≒ 主 TT の 37.5% メモリ)．`REPSIZE` で上書き可．
        let rep_size = if let Ok(s) = std::env::var("REPSIZE") {
            s.parse::<usize>().unwrap_or(size).max(1 << 12)
        } else {
            size
        };
        let mut tt = TranspositionTable::new(size, rep_size);

        // do_move 数を計測開始 (verify は除外するため探索後に読む)．
        crate::board::reset_do_move_count();
        // 初回探索: 手数無制限で詰みを 1 つ見つける．root expansion は
        // `run_search_at_len` 内で len ごとに構築し，閾値反復 (反復深化) 間で `expansion_stack[0]`
        // に持続させる (子の結果や並びが反復跨ぎで累積する)．
        let mut last = self.run_search_at_len(&mut tt, board, MateLen::UNLIMITED);
        sprof_report("init(unlimited)");
        let shorten_diag = std::env::var("SHORTEN").is_ok();
        // [diag] COLD_SHORTEN: 余詰の各 len=d-2 探索前に TT を cold 化し，残存する偽 proof が
        // warm-TT/cross-hand 再利用に由来するか切り分ける (cold で偽 proof が消えれば warm が原因)．
        let cold_shorten = std::env::var("COLD_SHORTEN").is_ok();
        if shorten_diag {
            eprintln!(
                "[dfpn] shorten init: mate_len={} pn={} dn={} nodes={}",
                last.len().len(),
                last.pn(),
                last.dn(),
                self.nodes
            );
        }
        // 余詰探索 (find_shortest): 見つかった詰み手数 d に対し len=d-2 で再探索し，より短い
        // 詰みがあれば置換，無ければ d が最短手数として確定する (KomoringHeights の余詰探索を参考にした)．
        // dual-range len-aware TT (proven_len/disproven_len) により，前回 len=d で proven の
        // ノードも len<d では再評価される一方，無関係なノードは warm TT のまま再利用され
        // 不要な再探索を避ける (詰将棋の手数は奇数ゆえ 2 ずつ短縮する)．
        // find_shortest=true では **最小性が証明できた場合のみ** 詰みを返す (`shortest_confirmed`)．
        // 最小性の証明 = 「len=d-2 の探索が不詰 (dn==0) を返す」= d-2 手以下の詰みが無い，または
        // d<=1 (1 手詰は自明に最短)．budget/timeout で d-2 の探索が inconclusive のまま打ち切られた
        // 場合は最小性未確定ゆえ **詰みでなく Unknown を返す** (find_shortest=false は短縮せず
        // 発見時点の PV を返すのでこのフラグは使わない)．
        let mut shortest_confirmed = false;
        if self.find_shortest && last.pn() == 0 {
            loop {
                if self.nodes >= self.max_nodes || self.is_timed_out() {
                    self.timed_out = self.is_timed_out();
                    break; // budget/timeout: 最小性未確定 (shortest_confirmed=false)．
                }
                let d = last.len().len();
                // 最短の下限: 攻め方向 root (OR) は奇数手ゆえ 1，受け方向 root (AND) は
                // 偶数手ゆえ 2．これ以上短い詰みは無いので自明に最短．
                let floor = if self.defensive { 2 } else { 1 };
                if d <= floor {
                    shortest_confirmed = true;
                    break;
                }
                let nodes_before = self.nodes;
                if cold_shorten {
                    tt = TranspositionTable::new(size, rep_size);
                }
                let shorter = self.run_search_at_len(&mut tt, board, MateLen::from_len(d - 2));
                sprof_report(&format!("len={}", d - 2));
                if shorten_diag {
                    eprintln!(
                        "[dfpn] shorten try len={}: pn={} dn={} mate_len={} cost={} nodes (total {})",
                        d - 2,
                        shorter.pn(),
                        shorter.dn(),
                        shorter.len().len(),
                        self.nodes - nodes_before,
                        self.nodes
                    );
                }
                if shorter.pn() == 0 && shorter.len().len() < d {
                    last = shorter; // **厳密に短い** 詰みを発見 → さらに短い手数を試す．
                } else if shorter.dn() == 0 {
                    // d-2 手以下の詰みは無い (健全な disproof) → 現在の d が真の最短と確定．
                    shortest_confirmed = true;
                    break;
                } else {
                    // d-2 探索が budget/timeout で inconclusive (pn!=0 && dn!=0)，または len 境界の
                    // 偽結果 → 最小性を証明できていない (shortest_confirmed=false)．
                    break;
                }
            }
        }

        // 2 指標を併記: nodes = 探索ノード訪問数 (ノードを開く毎に 1),
        // do_moves = do_move 数 (nodes_searched)．混同しないこと．
        let search_do_moves = crate::board::do_move_count();
        if dfpn_stats_enabled() {
            eprintln!(
                "[dfpn] root pn={} dn={} mate_len={} nodes={} do_moves={} dm/node={:.2} tt_cap={} gc={} dag={} dom={}",
                last.pn(),
                last.dn(),
                last.len().len(),
                self.nodes,
                search_do_moves,
                search_do_moves as f64 / (self.nodes.max(1)) as f64,
                tt.capacity(),
                tt.gc_count(),
                self.dag_fires,
                self.dom_fires
            );
        }
        super::movegen::mate1ply::report_mate_cand_stats();
        if std::env::var("DMBREAK").is_ok() {
            let dm = DM_SITE.with(|c| c.get());
            let lq = super::movegen::legal_quick_dm();
            let m1n = crate::board::mate1ply_none_dm();
            let pdm = crate::movegen::pawn_drop_mate_dm();
            let known: u64 = dm.iter().sum::<u64>() + lq + m1n + pdm;
            eprintln!(
                "[dfpn] do_move breakdown: step(再帰)={} dag(DAG)={} lookahead={} proofhand={} is_legal_quick={} mate1ply_None={} pawn_drop_mate(打歩詰検証)={} | known_sum={} other={}",
                dm[0],
                dm[1],
                dm[2],
                dm[3],
                lq,
                m1n,
                pdm,
                known,
                search_do_moves.saturating_sub(known)
            );
        }
        if prof_enabled() {
            let wall = self.start_time.elapsed().as_nanos() as u64;
            let ns = PROF_NS.with(|c| c.get());
            let cnt = PROF_CNT.with(|c| c.get());
            // idx: 0=movegen 1=tt_lookup 2=lookahead 3=dag 4=build_total (umbrella ⊃ 0,1,2 + build_other)．
            let w = wall.max(1) as f64;
            let row = |name: &str, t: u64, c: u64| {
                let avg = t.checked_div(c).unwrap_or(0);
                eprintln!(
                    "[dfpn] PROF  {:<32} {:>10.1}us cnt={:<9} avg={:>5}ns {:>5.1}%",
                    name,
                    t as f64 / 1000.0,
                    c,
                    avg,
                    t as f64 / w * 100.0
                );
            };
            // idx: 0=movegen 1=tt_lookup 2=lookahead 3=dag 4=build_total(umbrella)
            //      5=dml_build 6=child_loop(⊃1,2) 7=from_parts(sort)．
            let cl_other = ns[6].saturating_sub(ns[1] + ns[2]); // child-loop per-child overhead (seed/query/path)
                                                                // cl_other 内訳 (idx 8=seed, 9=querysetup, 10=pathcheck, 11=sm_dml); 残り cl_rest は簿記/分岐．
            let cl_rest = cl_other.saturating_sub(ns[8] + ns[9] + ns[10] + ns[11]);
            let glue = wall.saturating_sub(ns[4] + ns[3]); // search/step machinery (do_move/setresult/recursion)
            eprintln!(
                "[dfpn] PROF search_wall={:.1}us (探索のみ; verify/PV 除く)",
                wall as f64 / 1000.0
            );
            row("build_total(node 展開, umbrella)", ns[4], cnt[4]);
            row("  movegen", ns[0], cnt[0]);
            row("  dml_build", ns[5], cnt[5]);
            row("  child_loop(⊃lookup,lookahead)", ns[6], cnt[6]);
            row("    tt_lookup", ns[1], cnt[1]);
            row("    lookahead(mate1ply)", ns[2], cnt[2]);
            row("    cl_other(seed/query/pathcheck)", cl_other, 0);
            row("      seed(eval+init_pn_dn)", ns[8], cnt[8]);
            row("      querysetup(hash+context)", ns[9], cnt[9]);
            row("      pathcheck(dom+rep stack)", ns[10], cnt[10]);
            row("      sm_dml(sum_mask+defer)", ns[11], cnt[11]);
            row("      cl_rest(簿記/分岐)", cl_rest, 0);
            row("  from_parts(sort/recalc)", ns[7], cnt[7]);
            row("dag(double count)", ns[3], cnt[3]);
            row("glue(do_move/setresult/recursion)", glue, 0);
        }

        // root pn/dn を停止時点で退避 (SearchReport 用; 詰み時 pn=0 / 不詰時 dn=0)．
        let root_pn = last.pn();
        let root_dn = last.dn();
        let (result, mate_len_found, stop_reason, best_mate) = if last.pn() == 0 {
            // STRICT PV replay: proven 証明木を実際に replay し，OR は proven child を，
            // AND は **全合法防御** を列挙して詰みに帰着するか厳密検証する (TT pn/dn を信用しない)．
            // Some(d) = sound mate-d / None = 偽証明 or 不完全 (budget 枯渇は別表示)．
            let mut path: Vec<u64> = Vec::new();
            let mut memo: rustc_hash::FxHashMap<u64, Option<u16>> =
                rustc_hash::FxHashMap::default();
            let mut pv_choice: rustc_hash::FxHashMap<u64, crate::moves::Move> =
                rustc_hash::FxHashMap::default();
            let mut budget: u64 = 80_000_000;
            let mut root_dep = usize::MAX;
            let verify_start = std::time::Instant::now();
            // 2-tier verify: まず fast (OR node で最初の検証済候補を採用; soundness 同一) で
            // 検証し，得られた PV が search の最短 claim (mate_len) 以下ならそのまま採用する．
            // fast の PV が claim を超えた場合のみ full (全候補から最短選択 = 従来動作) へ
            // fallback して最短性を保全する (fast は最短選択だけが非保証のため)．
            let mut verified = self.verify_proof(
                &mut tt,
                board,
                &mut path,
                &mut memo,
                &mut pv_choice,
                &mut budget,
                &mut root_dep,
                true,
            );
            let mut pv: Vec<crate::moves::Move> = Vec::new();
            let mut tier = "fast";
            if verified.is_some() {
                pv = self.build_pv(board, &pv_choice, last.len().len() as usize + 8);
                if pv.len() > last.len().len() as usize {
                    tier = "full-fallback";
                    path.clear();
                    memo.clear();
                    pv_choice.clear();
                    budget = 80_000_000;
                    root_dep = usize::MAX;
                    verified = self.verify_proof(
                        &mut tt,
                        board,
                        &mut path,
                        &mut memo,
                        &mut pv_choice,
                        &mut budget,
                        &mut root_dep,
                        false,
                    );
                    if verified.is_some() {
                        pv = self.build_pv(board, &pv_choice, last.len().len() as usize + 8);
                    }
                }
            }
            let verify_wall = verify_start.elapsed();
            // **STRICT verify を authoritative にする** (soundness keystone)．
            // 探索の pn/dn は GHI (proof-tree 循環を TT 再利用で作る) 等で偽 proven を生じ得るが，
            // verify_proof は全合法防御を実 replay し path 循環も検出する厳密判定ゆえ，これを最終権威
            // とする．Some(d)=真の強制詰み → Checkmate．None (偽証明 or budget 不完全) → **偽の詰みを
            // 返さず Unknown** (詰みを取りこぼしても偽詰みは出さない; soundness > completeness)．
            // default 構成では verify は常に Some ゆえ挙動不変; 閾値変更等で探索が偽 proven を出した
            // 場合のみ Unknown へ落ちる．
            match verified {
                Some(d) if self.find_shortest && !shortest_confirmed => {
                    // find_shortest=true だが budget/timeout で最小性を証明しきれなかった
                    // (len=d-2 の不詰を確認できていない) → 非最小の詰みを返さず Unknown．
                    // ただし「≤d 手の詰みは検証済」を mate_len_found=Some(d) で伝え，そこまでに
                    // 見つけた最短 (= verify 済) の詰み手順 `pv` を best_mate に残す (大きなリソースを
                    // 費した探索の成果を最低限保持; 最短であることは未保証)．予算追加で Solved になる
                    // 最有力ケース．
                    eprintln!(
                        "[dfpn] find_shortest 未確定 (最小性 unproven; verify Some({}), budget/timeout) → Unknown (best_mate={} 手を保持)",
                        d,
                        pv.len()
                    );
                    (
                        TsumeResult::Unknown {
                            nodes_searched: self.nodes,
                        },
                        Some(d as u32),
                        StopReason::MinimalityUnconfirmed,
                        pv,
                    )
                }
                Some(d) => {
                    // 成功時の診断は DFPN_STATS gate 下 (他の統計と同じ扱い)．leaf-mate 統合
                    // 探索では 1 手あたり数千回 solve が走り，proven のたびに出すと stderr が
                    // 溢れて自己対局の進捗行や A/B サマリを流し去ってしまう (実測: 24 局で
                    // 数万行)．偽証明・budget 枯渇の警告 (下の None 分岐) は soundness の
                    // アラームなので gate しない．
                    if dfpn_stats_enabled() {
                        eprintln!(
                            "[dfpn] STRICT VERIFY Some({}) (root mate_len={}, budget_left={}, wall={:.2}s, tier={})",
                            d,
                            last.len().len(),
                            budget,
                            verify_wall.as_secs_f64(),
                            tier
                        );
                    }
                    // PV は pv_choice (verify が記録した無駄合い除外後の最適手) を辿って復元済．
                    // 最短確定手順は result 側の moves に入るため best_mate は空．
                    (
                        TsumeResult::Checkmate {
                            moves: pv,
                            nodes_searched: self.nodes,
                        },
                        Some(d as u32),
                        StopReason::Solved,
                        Vec::new(),
                    )
                }
                None => {
                    let reason = if budget == 0 {
                        eprintln!(
                            "[dfpn] STRICT VERIFY INCONCLUSIVE (budget exhausted) → Unknown (偽詰み回避)"
                        );
                        StopReason::Inconclusive
                    } else {
                        eprintln!(
                            "[dfpn] STRICT VERIFY None (偽証明/不完全) → Unknown (偽詰み回避)"
                        );
                        StopReason::FalseProof
                    };
                    (
                        TsumeResult::Unknown {
                            nodes_searched: self.nodes,
                        },
                        None,
                        reason,
                        Vec::new(),
                    )
                }
            }
        } else if last.dn() == 0 {
            (
                TsumeResult::NoCheckmate {
                    nodes_searched: self.nodes,
                },
                None,
                StopReason::Disproven,
                Vec::new(),
            )
        } else {
            // pn≠0 かつ dn≠0 の未解決 unknown．停止契機で内訳を区別する．
            let reason = if self.timed_out {
                StopReason::Timeout
            } else if self.nodes >= self.max_nodes {
                StopReason::NodesExhausted
            } else {
                StopReason::Inconclusive
            };
            (
                TsumeResult::Unknown {
                    nodes_searched: self.nodes,
                },
                None,
                reason,
                Vec::new(),
            )
        };
        // mate1ply 検証統計は **STRICT verify フェーズを含めた**最後に report する
        // (verify も `mate1ply_with_cached_checks` を呼ぶため，探索直後に出すと
        // verify 中に検出した偽 1 手詰が集計から漏れ `FALSE_MATE(bug)=0` と誤表示される)．
        super::movegen::mate1ply::report_mate1ply_stats();
        // 診断メタデータを 1 回だけ組み立てて返す (per-node コスト無し)．
        let elapsed_ms = self.start_time.elapsed().as_millis() as u64;
        SearchReport {
            result,
            root_pn,
            root_dn,
            elapsed_ms,
            mate_len_found,
            shortest_confirmed,
            stop_reason,
            progress: std::mem::take(&mut self.progress),
            best_mate,
        }
    }

    /// 「`len` 手以内で詰むか」を root から読み，結果を置換表へ書いて返す．
    ///
    /// 閾値を 0 から始め，結論が出るまで少しずつ広げて読み直す．root のノードは作ったまま
    /// 残すので，前の回までに分かった子の値は引き継がれる．置換表も呼び出しをまたいで残る
    /// ので，最短手数を確かめるために `len` を縮めて呼び直しても，読んだ分は無駄にならない．
    fn run_search_at_len(
        &mut self,
        tt: &mut TranspositionTable,
        board: &mut Board,
        len: MateLen,
    ) -> SearchResult {
        /// 1 回ごとに閾値を何倍にするか．小さいと読み直しが増え，大きいと深追いする．
        const GROWTH: f64 = 1.7;
        /// 閾値の上限．無限大 (結論) には届かせない．
        const CEILING: PnDn = K_INFINITE_PN_DN - 1;

        sprof_reset();
        if let Err(settled) = self.open_node(tt, board, len, 0, 0, true, BitSet64::full()) {
            return settled; // 王手が無い，またはすでに詰んでいる．
        }
        let (mut thpn, mut thdn): (PnDn, PnDn) = (0, 0);
        let mut result = self.expansion_stack[0].result(board, 0);
        loop {
            if self.nodes >= self.max_nodes || self.is_timed_out() {
                self.timed_out = self.is_timed_out();
                break;
            }
            result = self.search_node(tt, board, (thpn, thdn), 0, 0, &mut 0);
            // 進捗トラジェクトリ: root 反復ごとに pn/dn/nodes/経過時間を記録
            // (collect_progress 時のみ; per-node ではなく反復単位ゆえ低コスト)．
            if self.collect_progress {
                self.progress.push(ProgressSample {
                    nodes: self.nodes,
                    elapsed_ms: self.start_time.elapsed().as_millis() as u64,
                    pn: result.pn(),
                    dn: result.dn(),
                    mate_len: len.len(),
                });
            }
            // ROOT: root 反復ごとの th と結果を dump する診断用．
            if std::env::var("ROOT").is_ok() {
                eprintln!(
                    "ROOT th=({},{}) -> pn={} dn={}",
                    thpn,
                    thdn,
                    result.pn(),
                    result.dn()
                );
            }
            let out_of_range = result.pn().max(result.dn()) >= K_INFINITE_PN_DN;
            if result.is_final() || out_of_range {
                break;
            }
            let grow = |v: PnDn| ((v as f64 * GROWTH) as PnDn + 1).min(CEILING);
            thpn = thpn.max(grow(result.pn()));
            thdn = thdn.max(grow(result.dn()));
            if thpn == CEILING && thdn == CEILING {
                break;
            }
        }
        let (board_key, attacker_hand) = self.expansion_stack[0].key_hand();
        let root = tt.context(0, board_key, attacker_hand, 0);
        tt.store(&root, result, (0, super::tt::entry::NULL_HAND));
        self.expansion_stack.clear();
        result
    }

    /// 今の局面のノードを作り，経路の末尾へ積む．
    ///
    /// 積まずに済む場合は，その場で分かる結果を `Err` で返す (詰み上がり，王手なし，手数切れ，
    /// 予算切れ，深すぎ)．
    #[allow(clippy::too_many_arguments)]
    fn open_node(
        &mut self,
        tt: &mut TranspositionTable,
        board: &mut Board,
        len: MateLen,
        depth: u32,
        path_key: u64,
        first_search: bool,
        sum_mask: BitSet64,
    ) -> Result<(), SearchResult> {
        self.nodes += 1;
        // 時刻を見るのは 1024 ノードに 1 回．
        if self.nodes & 0x3FF == 0 && self.is_timed_out() {
            self.timed_out = true;
        }
        if self.nodes >= self.max_nodes || self.timed_out {
            // 結論の出ていない結果を返せば，呼び出し元が予算切れに気付いて順に戻る．
            return Err(SearchResult::make_first_visit(1, 1, len, 1));
        }
        if depth >= UNLIMITED_PLIES {
            // 深さの上限に達した．root へ戻る千日手とみなして打ち切る．
            let attacker_hand = board.hand[self.attacker.index()];
            return Err(SearchResult::make_repetition(attacker_hand, len, 1, 0));
        }
        // 混んだ置換表を放っておくと，引くたびの走査が長くなる．
        if self.nodes & 0xFFF == 0 {
            tt.maybe_collect_garbage();
        }
        let __bt = prof_enabled().then(std::time::Instant::now);
        let built = self.build_expansion(tt, board, len, depth, path_key, first_search, sum_mask);
        if let Some(t) = __bt {
            prof_add(4, t.elapsed().as_nanos() as u64);
        }
        self.expansion_stack.push(built?);
        Ok(())
    }

    /// 経路の末尾のノードを，pn か dn が閾値に達するまで読み，その結果を返す．
    ///
    /// `widening` は，閾値を広げて読んでいる段数．浅いところで書かれた値は今の経路での値より
    /// 大きいことがあり，そのまま閾値と比べると，何も読まずに戻ることを繰り返してしまう．
    /// そういう子があるノードから先では，初めての局面に 1 つ着くまで，ノードを少なくとも
    /// 1 回は読み進められるだけ閾値を広げる (岸本章宏の threshold controlling algorithm)．
    fn search_node(
        &mut self,
        tt: &mut TranspositionTable,
        board: &mut Board,
        thresholds: (PnDn, PnDn),
        depth: u32,
        path_key: u64,
        widening: &mut u32,
    ) -> SearchResult {
        let here = self.expansion_stack.len() - 1;
        if !no_dag() {
            let __dag = prof_enabled().then(std::time::Instant::now);
            self.correct_double_count(tt, board);
            if let Some(t) = __dag {
                prof_add(3, t.elapsed().as_nanos() as u64);
            }
        }
        let mut result = self.expansion_stack[here].result(board, depth as i32);
        if result.is_final() {
            return result;
        }
        let widening_on_entry = *widening;
        *widening += u32::from(self.expansion_stack[here].has_stale_child());

        // 子がこの局面へ戻ってきたことに気付けるように，経路へ加える．
        let (board_key, attacker_hand) = self.expansion_stack[here].key_hand();
        self.path_depths.insert(board.hash, depth);
        self.dom_path.push(board_key, attacker_hand, depth);
        loop {
            let (thpn, thdn) = if *widening > 0 {
                result.widen_to_enter(thresholds)
            } else {
                thresholds
            };
            let out_of_budget = self.nodes >= self.max_nodes || self.timed_out;
            if result.pn() >= thpn || result.dn() >= thdn || out_of_budget {
                break;
            }
            self.read_front_child(tt, board, (thpn, thdn), depth, path_key, widening);
            result = self.expansion_stack[here].result(board, depth as i32);
            if widening_on_entry > 0 && *widening == 0 {
                break; // 先で初めての局面に着いた．広げて入ってきた分は果たしたので戻る．
            }
        }
        self.path_depths.remove(&board.hash);
        self.dom_path.pop(board_key);
        // ここで加えた分は，外へ持ち出さない．
        *widening = widening_on_entry.min(*widening);
        result
    }

    /// 経路の末尾のノードから先頭の子を 1 つ読み，結果をノードと置換表へ反映する．
    fn read_front_child(
        &mut self,
        tt: &mut TranspositionTable,
        board: &mut Board,
        thresholds: (PnDn, PnDn),
        depth: u32,
        path_key: u64,
        widening: &mut u32,
    ) {
        let here = self.expansion_stack.len() - 1;
        let node = &self.expansion_stack[here];
        let parent = node.key_hand();
        let m = node.front_move();
        let context = node.front_context();
        let (before, child_len) = (node.front_result(), node.front_len());
        let (thpn, thdn) = node.front_thresholds(thresholds);
        let is_new = before.is_first_visit();

        let captured = board.do_move(m);
        dm_bump(0); // 読む子へ進む do_move
        sprof_stash_check(self.expansion_stack.len(), board.hash);
        let child_path = path_key_after(path_key, m, depth as usize);
        let child_depth = depth + 1;
        let opened = self.open_node(
            tt,
            board,
            child_len,
            child_depth,
            child_path,
            is_new,
            before.sum_mask(),
        );
        if is_new {
            *widening = widening.saturating_sub(1);
        }
        let result = match opened {
            Err(settled) => settled,
            Ok(()) => {
                // 初めての局面は，子を 1 段並べただけで閾値に届くことが多い．そのときは読まない．
                let at_sight = is_new
                    .then(|| self.expansion_stack[here + 1].result(board, child_depth as i32))
                    .filter(|r| r.is_final() || r.pn() >= thpn || r.dn() >= thdn);
                let result = match at_sight {
                    Some(result) => result,
                    None => {
                        self.search_node(tt, board, (thpn, thdn), child_depth, child_path, widening)
                    }
                };
                if let Some(child) = self.expansion_stack.pop() {
                    sprof_stash_pop(here + 1, board.hash);
                    self.expansion_buf_pool.give_back(child.into_children());
                }
                result
            }
        };
        board.undo_move(m, captured);
        self.expansion_stack[here].record_front(result);
        tt.store(&context, result, parent);
    }

    /// [`ExpandedNode`] の構築: movegen + 各子 seed (TT LookUp) + 千日手判定．
    /// `Err(result)` = 終局 (合法手なし) の即時結果．`Ok(exp)` = 展開済ノード．
    #[allow(clippy::too_many_arguments)]
    fn build_expansion(
        &mut self,
        tt: &mut TranspositionTable,
        board: &mut Board,
        len: MateLen,
        depth: u32,
        path_key: u64,
        first_search: bool,
        sum_mask: BitSet64,
    ) -> Result<ExpandedNode, SearchResult> {
        let attacker = self.attacker;
        let or_node = board.turn == attacker;
        sprof(|s| {
            let b = (len.len() as usize).min(47);
            if or_node {
                s.bx_or += 1;
                s.bx_or_first += first_search as u64;
                s.or_len_hist[b] += 1;
            } else {
                s.bx_and += 1;
                s.bx_and_first += first_search as u64;
                s.and_len_hist[b] += 1;
            }
        });
        if sprof_enabled() {
            SPROF_SEEN.with(|c| *c.borrow_mut().entry(board.hash).or_insert(0) += 1);
            SPROF_SEEN_PATH
                .with(|c| *c.borrow_mut().entry((board.hash, path_key)).or_insert(0) += 1);
        }

        let mut children = self.expansion_buf_pool.take();
        let __mg = prof_enabled().then(std::time::Instant::now);
        if or_node {
            self.check_moves_into(board, &mut children.moves);
        } else {
            let av = self.generate_defense_moves_inner(board, false);
            children.moves.extend_from_slice(av.as_slice());
        }
        if let Some(t) = __mg {
            prof_add(0, t.elapsed().as_nanos() as u64);
        }

        if children.moves.is_empty() {
            // OR (王手なし) = 不詰 disproven / AND (受けなし=詰み) = proven (詰み完了 len 0)．
            let r = if or_node {
                let hand = super::proof_hand::refutation_hand(board, std::iter::empty());
                SearchResult::make_final(false, hand, MateLen::UNLIMITED, 1)
            } else {
                let hand = super::proof_hand::proof_hand(board, std::iter::empty());
                SearchResult::make_final(true, hand, MateLen::ZERO, 1)
            };
            sprof(|s| {
                if or_node {
                    s.t_or_no_check += 1
                } else {
                    s.t_and_mated += 1
                }
            });
            self.expansion_buf_pool.give_back(children);
            return Err(r);
        }

        // len 予算切れ cutoff: 合法手があり (= mate ≤0 の terminal は上で処理済) かつ len < 1 手なら，
        // budget `len` 内で詰ませられない → **budget-limited disproven** (disproven_len = len)．
        // OR は攻め方が ≥1 手指す必要があり，AND も受け方が指せば mate ≥1 手なので len ≤ 0 では不詰．
        // これを欠くと len 予算を超える深さまで探索が進み，例えば len=27 探索が 29 手詰を proven 化
        // する偽 proof となる (find_shortest の余詰が真の最短へ収束しない根本原因; cold TT でも再現)．
        // 手数無制限の探索では len が高位飽和し決して発火しないので first-mate 挙動は不変．
        if len < MateLen::from_len(1) {
            sprof(|s| {
                if or_node {
                    s.t_budget_or += 1
                } else {
                    s.t_budget_and += 1
                }
            });
            let hand = board.hand[attacker.index()];
            self.expansion_buf_pool.give_back(children);
            return Err(SearchResult::make_final(false, hand, len, 1));
        }

        // 生成手を生成順へ並べ替える (これがソート入力)．後回しの列も子の一覧もこの順で作る．
        // promo は成→不成の順．
        if or_node {
            // OR-node 王手順 (開き王手候補 → 直接王手 → 駒打ち)．
            // discoverers (= blockers_for_king(them) & pieces(us)) は build 毎に 1 回算出して共有．
            let def_king = board.king_square(attacker.opponent());
            let discoverers = def_king
                .map(|k| board.compute_discoverers(attacker, k))
                .unwrap_or(crate::bitboard::Bitboard::EMPTY);
            children
                .moves
                .sort_by_key(|&m| check_order_key(m, discoverers, def_king));
        } else {
            children.moves.sort_by_key(|&m| evasion_order_key(board, m));
        }

        // 似た手を列にまとめる．列の前の手に結論が出るまで，後の手は候補に入れない．
        let __dml_t = prof_enabled().then(std::time::Instant::now);
        assign_chains(board, &children.moves, attacker, &mut children.chains);
        let mut open_chains = OpenChains::default();
        if let Some(t) = __dml_t {
            prof_add(5, t.elapsed().as_nanos() as u64);
        }

        let __cl_t = prof_enabled().then(std::time::Instant::now);
        let defender_king = board.king_square(attacker.opponent());
        let n = children.moves.len();
        children.evals.reserve(n);
        children.results.reserve(n);
        children.contexts.reserve(n);
        children.order.reserve(n);
        let mut has_stale_child = false;
        // 親から渡された sum_mask を起点に，非 final 子のうち sum 集約に適さない手 (is_sum_delta_node が
        // false) / δ が [`TOO_LARGE_TO_SUM`] 以上の手を max 集約へ落とす．
        let mut cur_sum_mask = sum_mask;
        // 透過中合いマス (AND node のみ非空)．子 len credit 判定に使う (loop 不変ゆえ 1 回算出)．
        let chain_sqs = self.transparent_interposition_squares(board);

        for i in 0..n {
            let m = children.moves[i];
            // eval / seed は親局面で計算 (move_brief_eval / init_pn_dn)．
            // [PROF idx8=seed] cl_other 内訳: move_brief_eval + init_pn_dn．
            let __seed_t = prof_enabled().then(std::time::Instant::now);
            let eval = match defender_king {
                Some(k) => super::move_brief_eval(m, k, board),
                None => 0,
            };
            let (sp, sd) = if or_node {
                super::init_pn_dn_or(board, m, attacker)
            } else {
                super::init_pn_dn_and(board, m, attacker)
            };
            let seed = ((sp as u64 / DIV).max(1), (sd as u64 / DIV).max(1));
            if let Some(t) = __seed_t {
                prof_add(8, t.elapsed().as_nanos() as u64);
            }
            // 子 len 予算 (透過中合い drop は credit)．seed/look-ahead 双方で同一値を使う．
            let cl = child_len(&chain_sqs, m, len);

            // 子 key/hand を **do_move せず** incremental に算出する (per-child do_move を回避し
            // per-node time を節約)．do_move は子局面が必須な look-ahead でのみ行う．**TT board_key は
            // position-only** (`board_hash_after`)．hand は entry に別管理し cross-hand を効かせる．
            // 千日手判定だけ full hash．
            // [PROF idx9=querysetup] cl_other 内訳: hashes_after(2 hash) + hand_after + path_key_after
            // + context + prefetch．
            let __qs_t = prof_enabled().then(std::time::Instant::now);
            let (ch_full, ch_pos) = board.hashes_after(m);
            let child_hand = board.hand_after(m, attacker);
            let child_pk = path_key_after(path_key, m, depth as usize);
            let q = tt.context(child_pk, ch_pos, child_hand, (depth + 1) as i32);
            // memory-bound な TT cluster fetch を投機 prefetch し，直後の dom_path/path_depths lookup と
            // DRAM latency を重ねる (search-invariant な hint; look_up が skip されても無害)．
            tt.prefetch(&q);
            if let Some(t) = __qs_t {
                prof_add(9, t.elapsed().as_nanos() as u64);
            }

            // path 上に同一 board_key かつ攻め方持駒が child 以上 (= child が劣位) の祖先があれば反復
            // として刈る．tsume では (position_key, attacker_hand) が全局面を一意決定するため，これは
            // exact 千日手 (`path_depths`) の持駒 superset 方向への一般化 (exact は hand 等値の特殊ケース)．
            // **TT LookUp より前に** 刈ることで高コストな劣位部分木の展開を未然に防ぐ (node 削減の本体)．
            // [PROF idx10=pathcheck] cl_other 内訳: dominance find_dominator + 千日手 path_depths.get
            // (両方 path stack の O(depth) 逆順走査)．path_depths.get は dom miss 時のみ評価で探索不変．
            let __pc_t = prof_enabled().then(std::time::Instant::now);
            let dom_depth = self.dom_path.find_dominator(ch_pos, &child_hand);
            let rep_ply = if dom_depth.is_none() {
                self.path_depths.get(&ch_full).copied()
            } else {
                None
            };
            if let Some(t) = __pc_t {
                prof_add(10, t.elapsed().as_nanos() as u64);
            }
            let mut r = if let Some(anc_depth) = dom_depth {
                self.dom_fires += 1;
                sprof(|s| s.c_dom += 1);
                SearchResult::make_repetition(child_hand, len, 1, anc_depth as i32)
            } else if let Some(anc_ply) = rep_ply {
                // path 上の同一局面 = 千日手．
                sprof(|s| s.c_rep += 1);
                SearchResult::make_repetition(child_hand, len, 1, anc_ply as i32)
            } else {
                let __lu = prof_enabled().then(std::time::Instant::now);
                let (res, stale) = tt.look_up(&q, cl, || seed);
                if let Some(t) = __lu {
                    prof_add(1, t.elapsed().as_nanos() as u64);
                }
                sprof(|s| {
                    if or_node && res.is_final() {
                        if res.pn() == 0 {
                            s.or_seed_proven += 1
                        } else {
                            s.or_seed_disproven += 1
                        }
                    }
                });
                has_stale_child |= stale;
                res
            };
            sprof(|s| {
                if or_node {
                    s.or_children += 1;
                    if m.is_drop() {
                        s.or_drops += 1;
                    }
                } else {
                    s.and_children += 1;
                }
            });
            // 非 final 子の δ 集約方式を決める．似た子局面で過小評価を招く手 (`!is_sum_delta_node`) と
            // 既に δ が巨大な子 (`>= TOO_LARGE_TO_SUM`) は max 集約へ落とす (sum_mask bit を reset)．
            // look-ahead で final 化する前の seed の δ で判定する．
            // [PROF idx11=sm_dml] cl_rest 内訳: sum_mask reset (is_sum_delta_node) + 後回しの判定．
            let __sd_t = prof_enabled().then(std::time::Instant::now);
            if !r.is_final()
                && (!is_sum_delta_node(board, m, or_node) || r.delta(or_node) >= TOO_LARGE_TO_SUM)
            {
                cur_sum_mask.reset(i);
            }
            // 同じ列の前の手がまだ決着していなければ，この手は候補に入れずに待たせる．
            let chain = children.chains[i];
            let is_skipped = !r.is_final() && open_chains.is_waiting(chain);
            if let Some(t) = __sd_t {
                prof_add(11, t.elapsed().as_nanos() as u64);
            }

            // 1 手詰先読み (check_obvious_final_or_node)．non-skipped のみ．
            // AND node の first-visit child は子が OR node (攻め方手番)．board は do_move 済 (= 子局面)
            // なので攻め方の 1 手詰／詰み無を先読みし，proven/disproven を seed する．これにより
            // 「詰む応手」を展開せず除外，「逃れる応手」を即 disproof し breadth を抑える．
            // [diag] SEED: 指定 sfen prefix の親ノードで各子の look_up 結果 (TT/cross-hand) と
            // look-ahead 前後を dump し，disproof の出所 (cross-hand TT vs fresh look-ahead) を特定する．
            // SEED は OnceLock で 1 回読み (per-child の env::var lock+alloc を回避)．未設定時は
            // sfen() も呼ばず false (production hot path で実質ゼロコスト)．
            let seed_diag = seed_prefix()
                .as_ref()
                .map(|p| board.sfen().starts_with(p.as_str()))
                .unwrap_or(false);
            let pre_lu = (r.pn(), r.dn(), r.is_final(), r.is_first_visit());

            // 子結果が final になったら TT へ格納する (PV/伝播の整合)．
            if !is_skipped && !or_node && first_search && r.is_first_visit() {
                // 子局面 (do_move 済) が必要なのはここだけ (look-ahead 内で DoMove/UndoMove する)．
                // [PROF idx2=lookahead] do_move+undo+store 込で計時．
                let __la = prof_enabled().then(std::time::Instant::now);
                let captured = board.do_move(m);
                dm_bump(2); // look-ahead (AND node の first-visit 子へ do_move)
                let __obv = self.check_obvious_final_or_node(board, cl);
                sprof(|s| match &__obv {
                    Some(res) if res.pn() == 0 => s.la_mate1 += 1,
                    Some(_) => s.la_no_mate += 1,
                    None => {}
                });
                if let Some(res) = __obv {
                    tt.store(&q, res, (ch_pos, child_hand));
                    r = res;
                }
                board.undo_move(m, captured);
                if let Some(t) = __la {
                    prof_add(2, t.elapsed().as_nanos() as u64);
                }
            }
            if seed_diag {
                eprintln!(
                    "SEED child={} skip={} seed=({},{}) lookup=(pn{} dn{} fin{} fv{}) final=(pn{} dn{} fin{})",
                    m.to_usi(),
                    is_skipped,
                    seed.0,
                    seed.1,
                    pre_lu.0,
                    pre_lu.1,
                    pre_lu.2,
                    pre_lu.3,
                    r.pn(),
                    r.dn(),
                    r.is_final()
                );
            }

            if !r.is_final() {
                open_chains.mark(chain);
            }
            children.evals.push(eval);
            children.results.push(r);
            children.contexts.push(q);
            if !is_skipped {
                children.order.push(i as u32);
            }
        }
        if let Some(t) = __cl_t {
            prof_add(6, t.elapsed().as_nanos() as u64);
        }
        let __fp_t = prof_enabled().then(std::time::Instant::now);

        let node = ExpandedNode::new(
            or_node,
            len,
            (super::position_key(board), board.hand[attacker.index()]),
            children,
            cur_sum_mask,
            has_stale_child,
            chain_sqs,
        );
        if let Some(t) = __fp_t {
            prof_add(7, t.elapsed().as_nanos() as u64);
        }
        Ok(node)
    }

    /// `board` は子 OR node (攻め方手番) へ do_move 済前提．末端の固定深さ探索により
    /// 自明な詰み (1 手詰) / 不詰 (王手手段なし) を**展開せず**検知する:
    /// - 王手手段なし (`!does_have_mate_possibility`) → disproven (不詰確定)．
    /// - 1 手詰あり → proven (mate-1)．
    ///
    /// 持ち駒は，結論が成り立つ境目のもの ([`super::proof_hand`]) で返す．
    fn check_obvious_final_or_node(
        &self,
        board: &mut Board,
        child_len: MateLen,
    ) -> Option<SearchResult> {
        // 不詰判定に `does_have_mate_possibility` (blocker 無視の over-approx) を使う．exact
        // `!has_checks` は blocker で塞がれた王手候補を即不詰断定してしまい，詰みの可能性が残る局面を
        // 早期に disproof してしまう．over-approx はそうした局面を defer する (sound)．
        //
        // **安価な不詰判定を先に評価**し，詰みの可能性がある場合のみ高コストな 1 手詰スキャン
        // (`mate1ply_with_cached_checks` = 王手生成 + 各王手の mate scan) を行う．
        // `does_have_mate_possibility` が false のとき王手手段が無く scan も必ず None を返すため
        // (no_mate 時の scan は無駄)，この遅延は探索不変 (search-invariant)．これにより不詰
        // (disproof) 経路で 1 手詰スキャンを完全に省略できる．
        let (no_mate, mm_opt) = if dhmp_enabled() {
            if !board.does_have_mate_possibility(board.turn) {
                (true, None)
            } else if super::movegen::mate1ply::mate1ply_enabled() {
                // 玉の周りの候補だけを列挙 (full movegen 回避)．
                (false, self.mate1ply(board))
            } else if near2_enabled() {
                // 距離 ≤2 候補のみ検査 (node 不変; 遠方候補の verify/do_move fallback を省く)．
                (false, self.mate1ply_cached_near2(board))
            } else {
                (false, self.mate1ply_with_cached_checks(board).0)
            }
        } else {
            let (mm, has_checks) = self.mate1ply_with_cached_checks(board);
            (!has_checks, mm)
        };
        if no_mate {
            // 攻め方に王手手段なし → 詰み不可能 → 不詰 (手数によらない)．
            let hand = super::proof_hand::refutation_hand(board, std::iter::empty());
            Some(SearchResult::make_final(false, hand, MateLen::UNLIMITED, 1))
        } else if let Some(mate_move) = mm_opt {
            // 1 手詰 → 詰み proven (mate-1)．**ただし子の len 予算 `child_len` が mate-1 を許す
            // 場合のみ** seed する: find_shortest の余詰 (tight len 再探索) で予算超過の deep ノードを
            // look-ahead が proven 化し proof len が len 予算を超過する偽 proof (len=53 探索が
            // mate_len=55 を返す等) を防ぐ．予算不足なら seed せず通常探索に budget で disprove させる
            // (sound; 手数無制限の探索では child_len も無制限なので常に通過し挙動不変)．
            if child_len < MateLen::from_len(1) {
                sprof(|s| s.la_budget_gate += 1);
                return None;
            }
            // 詰み上がりの証明駒を，詰ます手の前の持ち駒へ戻す．
            let hand = {
                let cap = board.do_move(mate_move);
                dm_bump(3); // 1手詰 proof-hand 計算
                let proof_after = super::proof_hand::proof_hand(board, std::iter::empty());
                board.undo_move(mate_move, cap);
                super::proof_hand::hand_before(board, mate_move, proof_after)
            };
            // [diag] MATE: look-ahead 1 手詰の手と proof hand を dump (HAND prefix gate)．
            if let Some(prefix) = hand_prefix() {
                if board.sfen().starts_with(prefix.as_str()) {
                    eprintln!(
                        "MATE mate1ply={} proof P{} L{} N{} S{} G{} B{} R{} sfen={}",
                        mate_move.to_usi(),
                        hand[0],
                        hand[1],
                        hand[2],
                        hand[3],
                        hand[4],
                        hand[5],
                        hand[6],
                        board.sfen()
                    );
                }
            }
            Some(SearchResult::make_final(
                true,
                hand,
                MateLen::from_len(1),
                1,
            ))
        } else {
            None
        }
    }
}
