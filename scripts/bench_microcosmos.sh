#!/bin/bash
# ミクロコスモス (1525 手詰) の詰み発見の時間を，2 つのコミットで交互に測って比べる．
#
#   bash scripts/bench_microcosmos.sh                            # 在否フィルタの効果を再現する
#   bash scripts/bench_microcosmos.sh --base main --head HEAD    # 別の変更を比べる (コミット済みの分)
#
#   --base COMMIT  変更前 (既定 049fd793)
#   --head COMMIT  変更後 (既定 04795f77．049fd793 に在否フィルタだけを足したコミット)
#   --pairs N      前後 1 組を何回測るか (既定 4)
#   --note TEXT    並行して動いていたものなど，記録に残す覚え書き
#
# 測り方は docs/rust-backend.md の「性能計測時の注意」に合わせてある: 両方を先に組み立て，
# 前→後，後→前，… と交互に測り，ノード数の一致を確かめ，最小と最大も出す．
# 測る中身と確かめる項目は rust/maou_shogi/examples/microcosmos_bench.rs の先頭を参照．
# 今の作業ツリーのこの example を両方のコミットに写すので，example が無いコミットも測れる．
#
# - コミットは target/microcosmos/ の下に git worktree で取り出し，終わったら外す．今の作業
#   ツリーとブランチには触れない．組み立てた実行ファイルと記録は target/microcosmos/ に残る．
# - メモリは約 2.4 GB，CPU は 1 コアを使う．
# - 手順かノード数が基準と違えば，その時点で測定をやめて終了コード 1 で終わる．
set -euo pipefail

BASE=049fd793
HEAD_REV=04795f77
PAIRS=4
NOTE=なし
usage() {
  echo "usage: bash scripts/bench_microcosmos.sh [--base COMMIT] [--head COMMIT] [--pairs N] [--note TEXT]" >&2
  exit 2
}
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || usage
  case "$1" in
    --base) BASE=$2 ;;
    --head) HEAD_REV=$2 ;;
    --pairs) PAIRS=$2 ;;
    --note) NOTE=$2 ;;
    *) usage ;;
  esac
  shift 2
done
[[ "$PAIRS" =~ ^[1-9][0-9]*$ ]] || usage

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
EXAMPLE=rust/maou_shogi/examples/microcosmos_bench.rs
WORK=$PWD/target/microcosmos

resolve() {
  git rev-parse --verify --quiet "$1^{commit}" || {
    echo "コミット $1 が無い．git fetch origin を先に実行する (浅い clone なら --unshallow も付ける)．" >&2
    return 1
  }
}
before_sha=$(resolve "$BASE")
after_sha=$(resolve "$HEAD_REV")

for side in before after; do
  if [ -e "$WORK/src-$side" ]; then
    echo "前回の作業場所が残っている．git worktree remove --force target/microcosmos/src-$side で外す．" >&2
    exit 1
  fi
done
cleanup() {
  for side in before after; do
    [ ! -e "$WORK/src-$side" ] || git worktree remove --force "$WORK/src-$side"
  done
}
trap cleanup EXIT

mkdir -p "$WORK"
build() { # build <before|after> <コミット>
  local src=$WORK/src-$1
  git worktree add --quiet --detach "$src" "$2"
  mkdir -p "$src/$(dirname "$EXAMPLE")"
  cp "$EXAMPLE" "$src/$EXAMPLE"
  (cd "$src" && CARGO_TARGET_DIR=$WORK/build-$1 \
    cargo build --release --locked -p maou_shogi --example microcosmos_bench)
}
build before "$before_sha"
build after "$after_sha"

LOG=$WORK/result-$(date +%Y%m%d-%H%M%S).txt
{
  echo "変更前: $(git log -1 --format='%h %s' "$before_sha")"
  echo "変更後: $(git log -1 --format='%h %s' "$after_sha")"
  echo "環境:   $(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo 2>/dev/null | sed -n 1p)，$(rustc --version)"
  echo "並行:   $NOTE"
} | tee "$LOG"

run() {
  echo "$(date +%H:%M:%S) 負荷 $(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo 不明)" | tee -a "$LOG"
  "$WORK/build-$1/release/examples/microcosmos_bench" --label "$1" 2>&1 | tee -a "$LOG"
}
for i in $(seq "$PAIRS"); do
  if [ $((i % 2)) -eq 1 ]; then
    run before
    run after
  else
    run after
    run before
  fi
done

awk '
  function add(s, t) {
    n[s]++; sum[s] += t
    if (n[s] == 1 || t < lo[s]) lo[s] = t
    if (n[s] == 1 || t > hi[s]) hi[s] = t
  }
  function show(name, s) {
    printf "%s: 平均 %.1fs (最小 %.1f，最大 %.1f，%d 回)\n", name, sum[s] / n[s], lo[s], hi[s], n[s]
  }
  $1 == "before:" || $1 == "after:" { add($1, $2 + 0) }
  END {
    b = "before:"; a = "after:"
    show("変更前", b); show("変更後", a)
    printf "平均の差: %+.1f%%．", ((sum[a] / n[a]) / (sum[b] / n[b]) - 1) * 100
    if (lo[a] <= hi[b] && lo[b] <= hi[a]) print "前後の範囲が重なるので，速さが変わったとは言い切れない"
    else print "前後の範囲は重ならない"
  }' "$LOG" | tee -a "$LOG"
echo "記録: $LOG"
