#!/usr/bin/env python3
"""学習データの前処理 (`maou pre-process`) を Colab で回す 1 ファイル driver．

学習 (`scripts/colab_learn_job.py`) とは分けてある．前処理は GPU を使わない
(Polars / DuckDB / Rust I/O だけ) ので **CPU ランタイム** で回し，学習だけを
**G4** で回す．この driver の出力 (`OUT_REL`) を学習 driver の `TRAIN_REL` に書く．

並列数は `--process-max-workers` 既定の 3 で CPU 数に連動しない．
前処理中の使用メモリ (MemTotal − MemAvailable) のピークを STATUS の
`mem_used_peak_gib` に残し，次回の点検はこの実測と総メモリを比べる．

## 人間の操作

### セル A — 置く (最初の 1 回だけ)

Drive 書き込みはマウント経由でのみ行う規約 (docs/colab-cli-notes.md §7.1)．

```python
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/shogi/scripts
!curl -sL https://raw.githubusercontent.com/dousu/maou/main/scripts/colab_preprocess_job.py \\
   -o /content/drive/MyDrive/shogi/scripts/colab_preprocess_job.py
```

### セル B — 点検 (投入の前に)

前処理は起こさない．HCPE・探索値 (と teacher の一致)・出力先・wheel を見て
PASS / FAIL を出す．**ALL PASS でなければ投入しない**．

```python
from google.colab import drive; drive.mount("/content/drive")
%run /content/drive/MyDrive/shogi/scripts/colab_preprocess_job.py --check
```

### セル C — 投入 (これで走り出す)

```python
from google.colab import drive; drive.mount("/content/drive")
%run /content/drive/MyDrive/shogi/scripts/colab_preprocess_job.py
```

セル C はそのまま keep-alive 兼モニタとして走り続ける．切断されたら同じ
セルを貼り直せばよい (ワーカーが生きていれば再接続してモニタするだけ)．

## 何が起きるか

1. wheel (`maou`，extras なし — 前処理は torch も ONNX も使わない) を入れ，
   Drive から HCPE と探索値をローカルへ取る
2. `pre-process --search-value-path ...` を **nohup の別プロセス**で起こす
3. 出力を Drive へ同期し，置換件数を STATUS に書いてから VM を unassign する

## 結果の見方

STATUS の `search_values_loaded` (探索値の一意局面数) と
`search_values_applied` (置換した行数) を見る．探索値は学習側 HCPE から
作ったものなので，ほぼすべてが置換される．`applied_ratio` が
`MIN_APPLIED_RATIO` を下回ると `verdict: suspect` になり，学習 driver の
点検が通らない．
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# =====================================================================
# CONFIG — ここだけが設定
# =====================================================================
DRIVE = Path("/content/drive/MyDrive/shogi")
WORK = Path("/content/shogi")

#: 学習側 HCPE．DRIVE からの相対パス．**必ず train だけを指す**
#: (検証側の教師を変えない — val は探索値なしで前処理済みのものを使う)．
HCPE_REL = "hcpe/hcpe_20260805/train"
#: 探索値の shard ディレクトリ (`utility search-values` の出力)．
#: **この順で `--search-value-path` に渡し，同じ局面は後のものが勝つ．**
#: Zobrist hash は手数を含まないので帯をまたいで重なる
#: (0806∩0923 551,265 件 / 20261028∩既存 30,984 件)．
#: 3 つとも同じ teacher (`TEACHER_SHA256`) なので順は値にほぼ効かない．
SEARCH_VALUE_RELS: tuple[str, ...] = (
    "search_values/search_values_20260806",  # ply >= 120
    "search_values/search_values_20260923",  # ply 60-99
    "search_values/search_values_20261028",  # ply 20-59
)
#: 探索値を出した teacher の sha256．`provenance.json` を持つ
#: ディレクトリはこれと一致しなければ点検で落とす (pre-process 自身は
#: provenance を見ないので，教師の混入はここでしか止められない)．
#: 0806 は provenance 導入前の蓄積なので記録が無い．
TEACHER_SHA256 = "8949d72912f251dc5537a3a5232ac527f9fbcb6f23aae486269036e0207d448d"
#: 出力先．DRIVE と WORK で共通の相対パス．命名は `<種別>_<YYYYMMDD>`
#: (docs/colab-cli-notes.md §7.4)．**中身 (どの探索値を入れたか) は名前に
#: 詰め込まない** — STATUS と worklog に残す．学習 driver の `TRAIN_REL`．
OUT_REL = "preprocess/preprocess_20261205"
#: ジョブの記録 (`maou_test/jobs/<JOB_NAME>/`)．
JOB_NAME = "preprocess_20261205"
#: pre-process へ追加で渡す引数．基準 run (B) は何も足していない．
PREPROCESS_EXTRA_ARGS: tuple[str, ...] = ()

#: 置換した行数 / 読み込んだ探索値の一意局面数 の下限．探索値は学習側
#: HCPE から作ったので，ほぼ全部が当たる (B: 非置換 14,683 件 ≈ 0.06%)．
#: 下回ったら入力の取り違え (val を指した / 別の HCPE) を疑う．
MIN_APPLIED_RATIO = 0.99

#: 最終同期のあと VM を手放すまでの猶予 (分)．
UNASSIGN_GRACE_MIN = 30.0
#: pip の受信待ち・再試行 (docs/colab-cli-notes.md §10.1)．
PIP_TIMEOUT_S = 60
PIP_RETRIES = 10
PIP_ATTEMPTS = 3
#: 入力を Drive から取り直す回数．
FETCH_ATTEMPTS = 3
#: 前処理中に使用メモリを測る間隔 (秒)．
MEM_SAMPLE_S = 10.0
#: 点検で「前回の実測ピーク / 総メモリ」がこれを超えたら落とす．
MEM_HEADROOM = 0.9

REPO = "dousu/maou"
JST = dt.timezone(dt.timedelta(hours=9))
#: maou CLI の起動方法 (テストで差し替える)．
MAOU_CMD: tuple[str, ...] = (sys.executable, "-m", "maou")

#: 失敗時に採る VM の状態 (docs/colab-cli-notes.md §10 の MUST)．
DIAG_COMMANDS: tuple[tuple[str, str], ...] = (
    ("uptime", "uptime"),
    ("dmesg", "dmesg -T 2>&1 | tail -n 300"),
    ("free", "free -m"),
    ("meminfo", "cat /proc/meminfo"),
    (
        "cgroup_memory",
        "cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.peak "
        "/sys/fs/cgroup/memory.events 2>&1",
    ),
    ("df", "df -h"),
    ("nvidia-smi", "nvidia-smi"),
    ("ps", "ps aux --sort=-rss | head -n 40"),
    (
        "python",
        f"{shlex.quote(sys.executable)} -m pip list 2>/dev/null "
        "| grep -iE '^(maou|polars|pyarrow|numpy|duckdb) ' ; "
        f"{shlex.quote(sys.executable)} -V",
    ),
)


# =====================================================================
# パス (DRIVE / WORK から都度作る — テストで差し替えられるように)
# =====================================================================
def job_dir() -> Path:
    """VM 上のジョブ記録ディレクトリ．"""
    return WORK / "maou_test" / "jobs" / JOB_NAME


def job_drive_dir() -> Path:
    """Drive 上のジョブ記録ディレクトリ (退避先)．"""
    return DRIVE / "maou_test" / "jobs" / JOB_NAME


def status_path() -> Path:
    return job_dir() / "STATUS"


def job_log() -> Path:
    return job_dir() / "job.log"


def stage_log() -> Path:
    return job_dir() / "preprocess.log"


def pidfile() -> Path:
    return job_dir() / "worker.pid"


def hold_file() -> Path:
    return job_dir() / "KEEP_VM"


def diag_dir() -> Path:
    return job_dir() / "diag"


def pip_lock() -> Path:
    # job_dir は Drive へ退避するので，ロックはその外に置く
    return WORK / "pip.lock"


# =====================================================================
# 共通
# =====================================================================
def now() -> str:
    return dt.datetime.now(JST).isoformat(timespec="seconds")


def log(msg: str) -> None:
    """時刻つきで 1 行出し，`job.log` にも残す．"""
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    job_dir().mkdir(parents=True, exist_ok=True)
    with job_log().open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def read_status(path: Path) -> dict[str, object]:
    """STATUS (JSON) を読む．無い・壊れているなら空 dict．"""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def set_status(**kw: object) -> None:
    """人間とモニタ (と学習 driver の点検) が読む JSON を書く．"""
    job_dir().mkdir(parents=True, exist_ok=True)
    current = read_status(status_path())
    current.update(kw)
    current["updated"] = now()
    tmp = status_path().with_suffix(".tmp")
    tmp.write_text(
        json.dumps(current, ensure_ascii=False, indent=2)
    )
    os.replace(tmp, status_path())


def run(cmd: list[str], logfile: Path) -> int:
    """コマンドを実行し，**本当の exit code** を返す (`| tail` は使わない)．"""
    log("$ " + shlex.join(cmd))
    with logfile.open("a", encoding="utf-8") as fh:
        proc = subprocess.run(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            check=False,
        )
    log(f"  rc={proc.returncode}")
    return proc.returncode


def tree_size(root: Path) -> tuple[int, int]:
    """配下の (ファイル数, 合計バイト)．"""
    if not root.exists():
        return (0, 0)
    files = [p for p in root.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def rsync(src: Path, dst: Path, label: str) -> bool:
    """`src` を `dst` へ `--delete` で同期し，件数とバイト数を突き合わせる．"""
    dst.mkdir(parents=True, exist_ok=True)
    rc = run(
        ["rsync", "-a", "--delete", f"{src}/", f"{dst}/"],
        job_log(),
    )
    s_n, s_b = tree_size(src)
    d_n, d_b = tree_size(dst)
    ok = rc == 0 and (s_n, s_b) == (d_n, d_b)
    log(
        f"  rsync {label}: rc={rc} src={s_n} files/{s_b} B "
        f"dst={d_n} files/{d_b} B {'OK' if ok else 'MISMATCH'}"
    )
    return ok


def fetch_dir(rel: str) -> bool:
    """Drive の `rel` をローカルへ取り，照合が合うまで数回やり直す．"""
    src, dst = DRIVE / rel, WORK / rel
    if not src.is_dir():
        log(f"  input missing on Drive: {src}")
        return False
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        if rsync(src, dst, rel):
            return True
        if attempt < FETCH_ATTEMPTS:
            log(
                f"  retry fetch {rel} ({attempt}/{FETCH_ATTEMPTS})"
            )
            time.sleep(30)
    return False


def collect_diag() -> None:
    """VM の状態を `diag/` に書く (OOM の証拠は VM の dmesg にしか無い)．"""
    diag_dir().mkdir(parents=True, exist_ok=True)
    for name, cmd in DIAG_COMMANDS:
        try:
            r = subprocess.run(
                cmd,
                shell=True,
                check=False,
                capture_output=True,
                text=True,
                timeout=60,
            )
            text = f"$ {cmd}\n(rc={r.returncode})\n{r.stdout}{r.stderr}"
        except (OSError, subprocess.SubprocessError) as e:
            text = f"$ {cmd}\n({type(e).__name__}: {e})\n"
        (diag_dir() / f"{name}.txt").write_text(text)
    log(f"  diag written to {diag_dir()}")


def sync_job_dir() -> bool:
    """STATUS とログを Drive へ逃がす．

    書き込み中の `job.log` は件数照合が必ずずれるので本体は除き，別名の
    snapshot を送る．**VM を手放すと記録は消える**ので，成否を問わず
    unassign の前に必ず通す．

    Returns:
        rsync が成功したか．
    """
    dst = job_drive_dir()
    dst.mkdir(parents=True, exist_ok=True)
    if job_log().exists():
        shutil.copyfile(
            job_log(), job_dir() / "job_log_snapshot.txt"
        )
    rc = subprocess.call(
        [
            "rsync",
            "-a",
            "--exclude",
            job_log().name,
            "--exclude",
            pidfile().name,
            f"{job_dir()}/",
            f"{dst}/",
        ]
    )
    log(f"  rsync job dir -> Drive: rc={rc}")
    return rc == 0


def fail(error: str) -> int:
    """失敗を記録し，diag を採って記録を Drive へ逃がしてから VM を手放す．

    docs/colab-cli-notes.md §10 の MUST: 退避が rsync で確かめられたときだけ
    猶予のあと unassign する．退避できなければ VM を残す (証拠は VM にしか無い)．
    """
    log(f"FATAL {error}")
    set_status(phase="failed", error=error)
    collect_diag()
    if sync_job_dir():
        unassign(UNASSIGN_GRACE_MIN)
    else:
        log(
            "UNASSIGN_SKIPPED reason=evacuation failed; VM kept"
        )
    return 1


def install_wheel() -> None:
    """Release `latest` から実行中の Python 版に合う wheel を入れる．

    手順は docs/colab-cli-notes.md §6 / §10.1 が正 (タグ固定の
    `releases/tags/latest`，`cp{major}{minor}` で 1 枚に絞る，pip の
    受信待ちと丸ごとの再試行，点検とワーカーの排他)．前処理は torch も
    ONNX も使わないので extras は付けない．

    Raises:
        RuntimeError: 対応 wheel が無い / pip が失敗した場合．
    """
    url = f"https://api.github.com/repos/{REPO}/releases/tags/latest"
    with urllib.request.urlopen(url, timeout=60) as resp:
        release = json.load(resp)
    assets = release.get("assets", [])
    pytag = (
        f"cp{sys.version_info.major}{sys.version_info.minor}"
    )
    wheels = [
        a["browser_download_url"]
        for a in assets
        if a["name"].endswith(".whl") and pytag in a["name"]
    ]
    if not wheels:
        raise RuntimeError(
            f"no {pytag} wheel in release {release.get('tag_name')}: "
            f"{[a['name'] for a in assets]}"
        )
    log(f"  wheel: {wheels[0].rsplit('/', 1)[-1]}")
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--timeout",
        str(PIP_TIMEOUT_S),
        "--retries",
        str(PIP_RETRIES),
        f"maou @ {wheels[0]}",
    ]
    WORK.mkdir(parents=True, exist_ok=True)
    with pip_lock().open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(
                "  another pip install is running; waiting for it"
            )
            fcntl.flock(lock, fcntl.LOCK_EX)
        rc = -1
        for attempt in range(1, PIP_ATTEMPTS + 1):
            rc = run(cmd, job_log())
            if rc == 0:
                return
            if attempt < PIP_ATTEMPTS:
                log(
                    f"  pip install failed rc={rc} "
                    f"(attempt {attempt}/{PIP_ATTEMPTS}); retrying"
                )
                time.sleep(30)
        raise RuntimeError(
            f"pip install failed rc={rc} after {PIP_ATTEMPTS} attempts"
        )


def unassign(grace_min: float) -> None:
    """猶予のあと VM を手放す (`KEEP_VM` を touch すれば残る)．"""
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr:
        log("  TBE_RUNTIME_ADDR is not set; skip unassign")
        return
    at = dt.datetime.now(JST) + dt.timedelta(minutes=grace_min)
    log(
        f"  UNASSIGN_AT={at.isoformat(timespec='seconds')} "
        f"(touch {hold_file()} to keep)"
    )
    deadline = time.monotonic() + grace_min * 60
    while time.monotonic() < deadline:
        if hold_file().exists():
            log(f"  {hold_file()} exists; VM kept")
            return
        time.sleep(30)
    if hold_file().exists():
        log(f"  {hold_file()} exists; VM kept")
        return
    req = urllib.request.Request(
        f"http://{addr}/unassign", data=b"", method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            log(f"UNASSIGN_REQUESTED status={resp.status}")
    except urllib.error.HTTPError as e:
        log(f"UNASSIGN_FAILED status={e.code}")
    except OSError as e:
        log(f"UNASSIGN_FAILED {type(e).__name__}: {e}")


def meminfo_gib() -> tuple[float, float] | None:
    """`/proc/meminfo` から (総メモリ, 使用中 = MemTotal − MemAvailable) を GiB で返す．

    ページキャッシュ (入力の読み込みや出力の書き出しで膨らむ) は
    MemAvailable 側に入るので，使用中には数えない．OOM に効く量に近い．
    """
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return None
    kb: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            kb[key] = int(parts[0])
    if "MemTotal" not in kb or "MemAvailable" not in kb:
        return None
    total = kb["MemTotal"] / 2**20
    return total, total - kb["MemAvailable"] / 2**20


def run_sampling_memory(
    cmd: list[str], logfile: Path
) -> tuple[int, float | None]:
    """コマンドを実行し，(exit code, 使用メモリのピーク GiB) を返す．"""
    log("$ " + shlex.join(cmd))
    peak: float | None = None
    with logfile.open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT
        )
        while True:
            m = meminfo_gib()
            if m is not None:
                peak = m[1] if peak is None else max(peak, m[1])
            try:
                proc.wait(timeout=MEM_SAMPLE_S)
                break
            except subprocess.TimeoutExpired:
                continue
    log(
        f"  rc={proc.returncode} mem_used_peak="
        f"{'?' if peak is None else f'{peak:.1f}'} GiB"
    )
    return proc.returncode, peak


# =====================================================================
# 前処理の結果を読む
# =====================================================================
_LOADED_RE = re.compile(
    r"Loaded (\d+) search values from (\d+) file"
)


def parse_result(logfile: Path) -> dict[str, object] | None:
    """pre-process が stdout に出す結果 JSON (1 行) の最後の 1 件を拾う．

    `maou pre-process` は `json.dumps(result)` を 1 行で出す
    (`src/maou/interface/preprocess.py` の `transform`)．キーは
    `aggregated` / `fallback_positions` / `search_values_applied` と，
    並列バッチが例外を出したときのデータ名ごとのエラー文．

    Returns:
        結果の dict．見つからなければ None．
    """
    if not logfile.exists():
        return None
    for line in reversed(
        logfile.read_text(errors="replace").splitlines()
    ):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict) and "aggregated" in parsed:
            return parsed
    return None


def parse_loaded(logfile: Path) -> int | None:
    """`Loaded N search values from M file(s)` の N (一意局面数) を拾う．"""
    if not logfile.exists():
        return None
    found: int | None = None
    for line in logfile.read_text(
        errors="replace"
    ).splitlines():
        m = _LOADED_RE.search(line)
        if m:
            found = int(m.group(1))
    return found


def batch_errors(result: dict[str, object]) -> list[str]:
    """結果 dict から並列バッチの例外 (exit 0 のまま残る) を拾う．

    pre-process はバッチの例外を記録して先へ進み，exit 0 で終わる
    (`src/maou/app/pre_process/hcpe_transform.py`)．exit code だけを
    見ると，一部の入力が落ちたことに気付けない．
    """
    return [
        f"{k}: {v}"
        for k, v in result.items()
        if isinstance(v, str) and "generated an exception" in v
    ]


def judge(
    loaded: int | None, applied: int | None
) -> tuple[str, float | None]:
    """置換の非空性と被覆率から `ok` / `suspect` を決める．

    Args:
        loaded: 読み込んだ探索値の一意局面数．
        applied: 置換した行数．

    Returns:
        (verdict, applied / loaded)．数えられなければ ratio は None．
    """
    if not loaded or applied is None:
        return "suspect", None
    ratio = applied / loaded
    return (
        "ok" if ratio >= MIN_APPLIED_RATIO else "suspect"
    ), ratio


# =====================================================================
# ワーカー (nohup の別プロセスで走る本体)
# =====================================================================
def worker() -> int:
    """fetch → pre-process → 判定 → Drive 同期 → unassign を通しでやる．"""
    out_local, out_drive = WORK / OUT_REL, DRIVE / OUT_REL
    set_status(
        phase="fetch",
        started=now(),
        pid=os.getpid(),
        out=OUT_REL,
        hcpe=HCPE_REL,
        search_values=list(SEARCH_VALUE_RELS),
    )
    log(f"=== pre-process job start -> {OUT_REL}")

    install_wheel()

    for rel in (HCPE_REL, *SEARCH_VALUE_RELS):
        if not fetch_dir(rel):
            return fail(f"fetch failed: {rel}")

    # pre-process は出力先を空にしない (同名は上書き，余りは残る)．
    # 前の試行の chunk が混ざらないよう，毎回まっさらから作る
    if out_local.exists():
        log(f"  clearing previous local output {out_local}")
        shutil.rmtree(out_local)

    set_status(phase="preprocess")
    cmd = [
        *MAOU_CMD,
        "pre-process",
        "--input-path",
        str(WORK / HCPE_REL),
        "--output-dir",
        str(out_local),
    ]
    for rel in SEARCH_VALUE_RELS:
        cmd += ["--search-value-path", str(WORK / rel)]
    cmd += list(PREPROCESS_EXTRA_ARGS)
    t0 = time.monotonic()
    rc, mem_peak = run_sampling_memory(cmd, stage_log())
    elapsed = int(time.monotonic() - t0)
    mem = meminfo_gib()
    set_status(
        mem_used_peak_gib=None
        if mem_peak is None
        else round(mem_peak, 1),
        mem_total_gib=None if mem is None else round(mem[0], 1),
        cpu_count=os.cpu_count(),
    )
    if rc != 0:
        return fail(
            f"pre-process rc={rc} (see {stage_log().name})"
        )

    result = parse_result(stage_log())
    if result is None:
        return fail("pre-process printed no result JSON")
    errors = batch_errors(result)
    if errors:
        return fail(
            f"pre-process batch error(s): {len(errors)}; e.g. {errors[0][:300]}"
        )
    loaded = parse_loaded(stage_log())
    applied_raw = result.get("search_values_applied")
    applied = (
        int(applied_raw)
        if isinstance(applied_raw, str | int)
        else None
    )
    verdict, ratio = judge(loaded, applied)
    n, b = tree_size(out_local)
    log(
        f"  aggregated={result.get('aggregated')} loaded={loaded} "
        f"applied={applied} ratio={ratio} verdict={verdict} "
        f"files={n} bytes={b} elapsed={elapsed}s"
    )
    if n == 0:
        return fail("pre-process wrote no file")

    set_status(phase="sync")
    ok = rsync(out_local, out_drive, OUT_REL)
    set_status(
        phase="done" if ok else "failed",
        exit=0 if ok else 1,
        error=None if ok else "output sync mismatch",
        elapsed_s=elapsed,
        aggregated=result.get("aggregated"),
        fallback_positions=result.get("fallback_positions"),
        search_values_loaded=loaded,
        search_values_applied=applied,
        applied_ratio=ratio,
        verdict=verdict,
        files=n,
        bytes=b,
        evacuated=ok,
    )
    ok_job = sync_job_dir()
    log(
        f"JOB_DONE exit={0 if ok else 1} verdict={verdict} "
        f"applied={applied} loaded={loaded} files={n} bytes={b} "
        f"EVACUATED={'OK' if ok and ok_job else 'FAILED'}"
    )
    if not (ok and ok_job):
        collect_diag()
        sync_job_dir()
        log(
            "UNASSIGN_SKIPPED reason=evacuation incomplete; VM kept"
        )
        return 1
    unassign(UNASSIGN_GRACE_MIN)
    return 0


# =====================================================================
# セル側 (ブラウザの kernel で走る)
# =====================================================================
def provenance_teachers(sv_dir: Path) -> set[str] | None:
    """`provenance.json` の teacher sha256 の集合 (記録が無ければ None)．"""
    prov = sv_dir / "provenance.json"
    if not prov.exists():
        return None
    runs = json.loads(prov.read_text()).get("runs", [])
    return {str(r.get("model_sha256")) for r in runs}


def check() -> int:
    """投入前の点検．前処理は起こさず，各項目に PASS / FAIL を出す．

    Returns:
        すべて PASS なら 0，ひとつでも落ちたら 1．
    """
    fails: list[str] = []

    def item(ok: bool, label: str, detail: str = "") -> None:
        print(
            f"[{'PASS' if ok else 'FAIL'}] {label}"
            + (f" — {detail}" if detail else "")
        )
        if not ok:
            fails.append(label)

    print(f"=== preflight (pre-process) {now()} ===")
    item(DRIVE.exists(), "Drive mounted", str(DRIVE))

    prev = read_status(job_drive_dir() / "STATUS")
    if prev:
        print(
            f"[INFO] 前回 ({prev.get('updated', '?')}): "
            f"phase={prev.get('phase')} verdict={prev.get('verdict')} "
            f"applied={prev.get('search_values_applied')}"
        )
        if (
            prev.get("phase") == "done"
            and prev.get("exit") == 0
        ):
            print(
                "[DONE] **前処理は完了しています．セル C は不要です．** "
                f"学習 driver の TRAIN_REL = {OUT_REL!r}"
            )
    else:
        print("[INFO] 前回の記録なし")

    hcpe = DRIVE / HCPE_REL
    n_hcpe = (
        len(list(hcpe.glob("**/*.feather")))
        if hcpe.is_dir()
        else 0
    )
    item(n_hcpe > 0, "HCPE train", f"{n_hcpe} feather")
    item(
        "val" not in HCPE_REL.split("/"),
        "HCPE excludes val",
        HCPE_REL,
    )

    for rel in SEARCH_VALUE_RELS:
        d = DRIVE / rel
        n_sv = (
            len(list(d.glob("**/*.feather")))
            if d.is_dir()
            else 0
        )
        item(
            n_sv > 0, f"search values {rel}", f"{n_sv} feather"
        )
        if not d.is_dir():
            continue
        try:
            teachers = provenance_teachers(d)
        except ValueError as e:
            item(False, f"provenance {rel}", f"unreadable: {e}")
            continue
        if teachers is None:
            print(
                f"[INFO] provenance {rel}: none (predates it)"
            )
        else:
            item(
                teachers == {TEACHER_SHA256},
                f"provenance teacher {rel}",
                ", ".join(
                    t[:16] + "..." for t in sorted(teachers)
                ),
            )

    out = DRIVE / OUT_REL
    n_out, b_out = tree_size(out)
    print(
        f"[INFO] output {OUT_REL}: {n_out} files / {b_out} B"
        + (" (上書きされる)" if n_out else "")
    )

    try:
        install_wheel()
        item(True, "wheel", "maou installed")
    except Exception as exc:
        item(False, "wheel", f"{type(exc).__name__}: {exc}")
    help_out = subprocess.run(
        [*MAOU_CMD, "pre-process", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    item(
        "--search-value-path" in help_out.stdout,
        "wheel has --search-value-path",
        f"rc={help_out.returncode}",
    )
    # pyarrow は前処理に要る (Polars → Rust の受け渡しが `df.to_arrow()` の
    # RecordBatch，`src/maou/domain/data/rust_io.py`)．maou 0.104.1 以前の
    # wheel は依存に宣言しておらず Colab 同梱に頼っていたので確かめる
    arrow = subprocess.run(
        [sys.executable, "-c", "import pyarrow"],
        capture_output=True,
        text=True,
        check=False,
    )
    item(
        arrow.returncode == 0,
        "pyarrow importable",
        arrow.stderr.strip()[-200:],
    )

    # 前処理の必要メモリは前回の実測 (あれば) と総メモリを比べて判断する
    mem = meminfo_gib()
    total = None if mem is None else mem[0]
    print(
        f"[INFO] runtime: {os.cpu_count()} CPU / "
        f"{'?' if total is None else f'{total:.1f}'} GiB"
    )
    peak = prev.get("mem_used_peak_gib")
    if isinstance(peak, int | float) and total is not None:
        item(
            peak <= total * MEM_HEADROOM,
            "memory vs previous peak",
            f"previous peak {peak} GiB / total {total:.1f} GiB "
            f"(<= {MEM_HEADROOM:.0%})",
        )
    else:
        print(
            "[INFO] 前処理の使用メモリは未計測 (今回の STATUS に "
            "mem_used_peak_gib が残る)"
        )
    usage = shutil.disk_usage(WORK if WORK.exists() else "/")
    print(f"[INFO] disk free: {usage.free / 2**30:.0f} GiB")

    print(
        f"\n=== {'ALL PASS — 投入してよい' if not fails else 'FAILED: ' + ', '.join(fails)} ==="
    )
    return 1 if fails else 0


def worker_alive() -> bool:
    """`worker.pid` のプロセスが生きているか．"""
    if not pidfile().exists():
        return False
    try:
        os.kill(int(pidfile().read_text().strip()), 0)
    except (ValueError, OSError):
        return False
    return True


def ensure_worker() -> bool:
    """ワーカーを起こす (生きていれば再接続するだけ)．

    Returns:
        モニタすべきワーカーがいるか．Drive の記録が完了済みなら起こさない．
    """
    if worker_alive():
        log(
            f"worker already running (pid {pidfile().read_text().strip()}); attaching"
        )
        return True
    prev = read_status(job_drive_dir() / "STATUS")
    if prev.get("phase") == "done" and prev.get("exit") == 0:
        print(
            f"pre-process already done ({prev.get('updated')}); "
            f"verdict={prev.get('verdict')}. Not starting. "
            f"(やり直すなら Drive の {job_drive_dir()}/STATUS を消す)"
        )
        return False
    job_dir().mkdir(parents=True, exist_ok=True)
    with (job_dir() / "worker.out").open("a") as fh:
        proc = subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--worker",
            ],
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pidfile().write_text(str(proc.pid))
    log(f"worker started (pid {proc.pid})")
    return True


def monitor() -> None:
    """keep-alive 兼モニタ．止めてよい (ジョブは別プロセス)．"""
    from IPython.display import clear_output

    while True:
        clear_output(wait=True)
        print(f"=== pre-process monitor  {now()} ===")
        print(f"worker alive: {worker_alive()}")
        if status_path().exists():
            print(status_path().read_text())
        for path, tail in ((job_log(), 12), (stage_log(), 8)):
            if path.exists():
                lines = path.read_text(
                    errors="replace"
                ).splitlines()
                print(f"\n--- {path.name} (last {tail}) ---")
                print("\n".join(lines[-tail:]))
        if not worker_alive():
            # 失敗も終了である (落ちたワーカーを相手に待ち続けない)
            state = read_status(status_path())
            phase = state.get("phase")
            print(
                f"\nworker is not running (phase={phase or 'unknown'})."
            )
            if phase == "failed":
                print(f"error: {state.get('error')}")
                print(
                    f"diag: {diag_dir()} (Drive: {job_drive_dir()})"
                )
            elif not state:
                print(
                    "STATUS was never written — see "
                    f"{job_dir() / 'worker.out'}"
                )
            print("this cell can be stopped.")
            return
        time.sleep(300)


def main() -> int:
    if "--check" in sys.argv:
        return check()
    if "--worker" in sys.argv:
        try:
            return worker()
        except Exception as exc:  # 何であれ記録して VM は残す
            try:
                return fail(f"{type(exc).__name__}: {exc}")
            except (
                Exception
            ) as eexc:  # 退避の失敗で原因を隠さない
                print(
                    f"evacuation failed too: {eexc}", flush=True
                )
                return 1
    if ensure_worker():
        monitor()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
