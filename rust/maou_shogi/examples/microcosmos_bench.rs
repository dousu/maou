//! ミクロコスモス (1525 手詰) の詰み発見にかかる時間を測る．
//!
//! 長手数の詰将棋では，探索パスの照合 (`dfpn/path_stack.rs`) のように手数に比例して重くなる
//! 処理が時間を左右する．数十手の問題では差が出ないので，その種の変更はこの局面で測る．
//!
//! 使用例:
//!
//! ```bash
//! # 今のコードを 1 回測る
//! cargo run --release --locked -p maou_shogi --example microcosmos_bench
//!
//! # 在否フィルタの前後を交互に測って比べる
//! bash scripts/bench_microcosmos.sh
//! ```
//!
//! 測るのは **最初の詰みを見つけて検証し終えるまで** (`find_shortest=false`) である．見つかる
//! 手順は 1545 手で，最短の 1525 手ではない．最短の確定は時間が桁違いにかかるため対象にしない．
//!
//! 時間のほかに次を確かめ，どれかが違えば終了コード 1 で終わる:
//!
//! - 手順の全ての手が合法で，攻め方の手が全て王手で，最後の局面が詰みである
//! - 手数と手順のハッシュ，探索ノード数が基準値と一致する
//!
//! 探索を意図して変えたときは基準値も変わる．その場合は手順が正しいことを確かめたうえで，
//! 下の `EXPECTED_*` を更新すること．
//!
//! メモリを約 2.4 GB，CPU を 1 コア使う．必ず `--release` で動かすこと．変更の前後を比べるときは
//! `docs/rust-backend.md` の「性能計測時の注意」に従う (上のスクリプトはこれに合わせてある)．

use std::process::ExitCode;
use std::time::Instant;

use maou_shogi::board::Board;
use maou_shogi::dfpn::{DfPnSolver, TsumeResult};
use maou_shogi::movegen::generate_legal_moves;
use maou_shogi::moves::Move;

/// 橋本孝治作「ミクロコスモス」(1986)．
const SFEN: &str =
    "g1+P1k1+P+P+L/1p3P3/+R+p2pp1pl/1NNsg+p2+R/+b+nL+P1+p3/1P3ssP1/2P1+Ps2N/4+P1P1L/+B5G1g b - 1";

/// 置換表と千日手表の要素数．
///
/// 既定の上限 (2^23) では置換表の間引きが起き，間引きの時期しだいでノード数が変わる．間引きの
/// 起きない大きさに固定して，照合の速さだけを比べられるようにする．
const TT_ENTRIES: &str = "33554432";
const REP_ENTRIES: &str = "16777216";

const EXPECTED_NODES: u64 = 26_290_233;
const EXPECTED_PLIES: usize = 1545;
const EXPECTED_PV_HASH: u64 = 0xfeb0_89c8_f7a3_230f;

/// 手順の照合用の FNV-1a．USI 表記の手を区切りなしで連結して計算する．
fn pv_hash(moves: &[Move]) -> u64 {
    moves
        .iter()
        .flat_map(|m| m.to_usi().into_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// 手順を初形から指し直し，正しい詰み手順かを確かめる．
fn check_mate_line(moves: &[Move]) -> Result<(), String> {
    let mut board = Board::empty();
    board
        .set_sfen(SFEN)
        .map_err(|e| format!("SFEN を読めない: {e:?}"))?;
    for (i, m) in moves.iter().enumerate() {
        let usi = m.to_usi();
        if !generate_legal_moves(&mut board)
            .iter()
            .any(|l| l.to_usi() == usi)
        {
            return Err(format!("{} 手目 {usi} が合法手ではない", i + 1));
        }
        board.do_move(*m);
        if i % 2 == 0 && !board.is_in_check(board.turn()) {
            return Err(format!("{} 手目 {usi} が王手ではない", i + 1));
        }
    }
    if !board.is_in_check(board.turn()) || !generate_legal_moves(&mut board).is_empty() {
        return Err("最後の局面が詰みではない".to_string());
    }
    Ok(())
}

/// 1 回解いて時間を表示する．戻り値は (秒, 基準値との食い違い)．
fn run_once(label: &str) -> (f64, Vec<String>) {
    let mut board = Board::empty();
    board.set_sfen(SFEN).expect("固定の SFEN は読める");
    let mut solver = DfPnSolver::with_timeout(2047, 1_000_000_000, 3600);
    solver.set_find_shortest(false);

    let start = Instant::now();
    let result = solver.solve(&mut board);
    let secs = start.elapsed().as_secs_f64();

    let TsumeResult::Checkmate {
        moves,
        nodes_searched,
    } = result
    else {
        return (secs, vec![format!("詰みを見つけられなかった: {result:?}")]);
    };
    let hash = pv_hash(&moves);
    println!(
        "{label}: {secs:.1}s  {nodes_searched} nodes  {:.0} nodes/s  {} 手  pv={hash:016x}",
        nodes_searched as f64 / secs,
        moves.len(),
    );

    let mut errors = Vec::new();
    if let Err(e) = check_mate_line(&moves) {
        errors.push(format!("手順が正しくない: {e}"));
    }
    if moves.len() != EXPECTED_PLIES || hash != EXPECTED_PV_HASH {
        errors.push(format!(
            "手順が基準と違う: {} 手 pv={hash:016x} (基準 {EXPECTED_PLIES} 手 pv={EXPECTED_PV_HASH:016x})",
            moves.len()
        ));
    }
    if nodes_searched != EXPECTED_NODES {
        errors.push(format!(
            "ノード数が基準と違う: {nodes_searched} (基準 {EXPECTED_NODES})"
        ));
    }
    (secs, errors)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut runs = 1u32;
    let mut label = "run".to_string();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match (arg.as_str(), it.next()) {
            ("--runs", Some(v)) if v.parse::<u32>().is_ok_and(|n| n > 0) => {
                runs = v.parse().expect("直前で確かめた");
            }
            ("--label", Some(v)) => label.clone_from(v),
            _ => {
                eprintln!("usage: microcosmos_bench [--runs N] [--label NAME]");
                return ExitCode::from(2);
            }
        }
    }

    // ソルバーは診断出力や置換表の大きさを環境変数で切り替える．呼び出し側の設定が紛れ込むと
    // 時間もノード数も変わるので，全て外してから必要な 2 つだけを決める．
    for (key, _) in std::env::vars_os() {
        std::env::remove_var(key);
    }
    std::env::set_var("TTSIZE", TT_ENTRIES);
    std::env::set_var("REPSIZE", REP_ENTRIES);

    // 1500 手を超える手順の検証は再帰が深く，既定のスタックでは足りないことがある．
    let worker = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let mut times = Vec::new();
            let mut ok = true;
            for _ in 0..runs {
                let (secs, errors) = run_once(&label);
                times.push(secs);
                for e in &errors {
                    eprintln!("NG: {e}");
                }
                ok &= errors.is_empty();
            }
            if runs > 1 {
                let mean = times.iter().sum::<f64>() / times.len() as f64;
                println!("{label}: {runs} 回平均 {mean:.1}s");
            }
            if ok {
                println!("OK: 手順は正しく，手数・手順・ノード数とも基準と一致");
            }
            ok
        })
        .expect("スレッドを作れる");
    match worker.join() {
        Ok(true) => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}
