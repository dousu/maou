#!/usr/bin/env python3
"""前処理済みデータで学習 (`maou learn-model`) だけを Colab で回す 1 ファイル driver．

前処理 (`scripts/colab_preprocess_job.py`，CPU ランタイム) とは分けてある．この driver は
前処理済みデータを Drive から取り，**G4** で学習だけを回す．

## 人間の操作

### セル A — 置く (最初の 1 回だけ)

```python
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/shogi/scripts
!curl -sL https://raw.githubusercontent.com/dousu/maou/main/scripts/colab_learn_job.py \\
   -o /content/drive/MyDrive/shogi/scripts/colab_learn_job.py
```

### セル B — 点検 (投入の前に)

学習は起こさない．前処理の判定 (`verdict: ok`)・入力・出力先が空か
(または再開できるか)・wheel (`maou[cuda]`)・torch から GPU が見えるかを
見て PASS / FAIL を出す．**ALL PASS でなければ投入しない**
(学習は約 20 時間かかる)．

```python
from google.colab import drive; drive.mount("/content/drive")
%run /content/drive/MyDrive/shogi/scripts/colab_learn_job.py --check
```

### セル C — 投入 (これで走り出す)

```python
from google.colab import drive; drive.mount("/content/drive")
%run /content/drive/MyDrive/shogi/scripts/colab_learn_job.py
```

セル C はそのまま keep-alive 兼モニタとして走り続ける．切断されたら同じ
セルを貼り直せばよい (ワーカーが生きていれば再接続してモニタするだけ)．

## 何が起きるか

1. wheel (`maou[cuda]`) を入れ，Drive から前処理済み (学習 / 検証) と
   backbone をローカルへ取る
2. `learn-model` を **nohup の別プロセス**で起こす
3. `SYNC_EVERY_MIN` ごとにモデル / TensorBoard ログ / 要約を Drive へ逃がす．
   **24 時間の壁で VM が消えても，そこまでに保存された epoch は残る**
4. 終わったら最終同期し，`Early stopping:` 行と最後に保存された epoch を
   STATUS に書いてから，猶予のあと VM を unassign する

## 落ちたら同じ TAG のまま流し直す (epoch の区切りから再開)

`learn-model` は epoch の終わりごとに `training_state.pt` (モデル /
optimizer / LR スケジューラ / early stopping の状態) をモデルのフォルダへ
上書きし，それも `SYNC_EVERY_MIN` ごとに Drive へ逃がす．VM が消えたり
コンピューティングユニットが尽きたりしたら，**`TAG` を変えずに**
セル B → セル C を流し直す．ワーカーは Drive のモデル / ログを取り戻し，
`--resume-training-from` で最後に Drive へ逃がした epoch の次から続ける．
失うのは最後の同期より後の分だけ (最大で 1 epoch + `SYNC_EVERY_MIN`)．

`training_state.pt` が無いのにモデルのフォルダが空でない (古い wheel の
学習の残り) ときは再開できないので，**`TAG` を新しくする**．
`--epoch` を減らして時間を稼ぐことはしない (Cosine の LR スケジュールが
変わり，基準 run と比べられなくなる)．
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

#: 学習側の前処理済み．`scripts/colab_preprocess_job.py` の `OUT_REL`．
TRAIN_REL = "preprocess/preprocess_20261205"
#: その前処理のジョブ名 (`maou_test/jobs/<名前>/STATUS` の判定を点検で読む)．
PREPROCESS_JOB_NAME = "preprocess_20261205"
#: 検証側の前処理済み．**探索値なしで前処理したもの．変えない**
#: (検証側の教師を変えると held-out 以外の指標も比べられなくなる)．
VAL_REL = "preprocess/preprocess_20260901/val"
#: stage 3 の起点にする stage 2 の backbone．
BACKBONE_REL = (
    "maou_test/parameters/"
    "large_test_parameters_stage2_backbone_20260228_084742.pt"
)
#: モデル / ログの出力名．`maou_test/models/models_<TAG>` /
#: `maou_test/logs/logs_<TAG>` / `maou_test/jobs/learn_<TAG>`．
#: **新しい学習ごとに新しくする**．落ちた学習を続けるときは変えない
#: (同じ TAG で流し直すと `training_state.pt` から再開する)．
TAG = "20261205"
#: learn-model の引数 (入出力パスと backbone 以外)．基準 run レシピ
#: (Arm 1 の A / B と同一．`maou_test/jobs/arm1b_20261026_1539/diag/driver_log.txt`)．
LEARN_ARGS: tuple[str, ...] = (
    "--stage", "3",
    "--early-stopping-patience", "5",
    "--early-stopping-metric", "value",
    "--batch-size", "2048",
    "--epoch", "100",
    "--gpu", "cuda:0",
    "--compilation", "true",
    "--dataloader-workers", "5",
    "--prefetch-factor", "1",
    "--pin-memory",
    "--model-architecture", "vit",
    "--vit-embed-dim", "512",
    "--vit-num-layers", "6",
    "--vit-num-heads", "8",
    "--lr-scheduler", "Warmup+CosineDecay",
    "--learning-ratio", "0.00005",
    "--optimizer", "adamw",
    "--policy-loss-ratio", "1.0",
    "--value-loss-ratio", "1.0",
    "--policy-target-mode", "weighted",
)  # fmt: skip

#: learn-model が epoch の終わりごとに書く学習状態 (再開に使う)．
TRAINING_STATE_NAME = "training_state.pt"
#: 学習中にモデル / ログ / 要約を Drive へ送る間隔 (分)．
SYNC_EVERY_MIN = 30.0
#: 学習プロセスの生存を見る間隔 (秒)．
POLL_S = 20.0
#: 最終同期のあと VM を手放すまでの猶予 (分)．この間に小物を colab download できる．
UNASSIGN_GRACE_MIN = 60.0
#: pip の受信待ち・再試行 (docs/colab-cli-notes.md §10.1)．
PIP_TIMEOUT_S = 60
PIP_RETRIES = 10
PIP_ATTEMPTS = 3
#: 入力を Drive から取り直す回数．
FETCH_ATTEMPTS = 3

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
        "| grep -iE '^(maou|torch|onnx|onnxruntime-gpu|polars|numpy) ' ; "
        f"{shlex.quote(sys.executable)} -V",
    ),
)

#: 学習ログから要約 (`learn_summary.txt`) へ抜き出す行．
#: learn.log は tqdm で数十 MB になり Drive コネクタで読めないので，
#: 判定に要る行だけを小さいファイルにして逃がす．
SUMMARY_PATTERNS: tuple[str, ...] = (
    "EPOCH ",
    "LOSS train",
    "Stage 3 Epoch",
    "Early stopping",
    "Resuming training from",
    "Saving model to",
    "Error occurred",
    "Traceback",
)
_EPOCH_RE = re.compile(r"EPOCH (\d+):")
_SAVED_EPOCH_RE = re.compile(r"_(\d+)_fp16\.onnx$")


# =====================================================================
# パス (DRIVE / WORK から都度作る — テストで差し替えられるように)
# =====================================================================
def job_name() -> str:
    return f"learn_{TAG}"


def job_dir() -> Path:
    """VM 上のジョブ記録ディレクトリ．"""
    return WORK / "maou_test" / "jobs" / job_name()


def job_drive_dir() -> Path:
    """Drive 上のジョブ記録ディレクトリ (退避先)．"""
    return DRIVE / "maou_test" / "jobs" / job_name()


def model_rel() -> str:
    return f"maou_test/models/models_{TAG}"


def log_rel() -> str:
    return f"maou_test/logs/logs_{TAG}"


def state_rel() -> str:
    return f"{model_rel()}/{TRAINING_STATE_NAME}"


def status_path() -> Path:
    return job_dir() / "STATUS"


def job_log() -> Path:
    return job_dir() / "job.log"


def learn_log() -> Path:
    return job_dir() / "learn.log"


def summary_path() -> Path:
    return job_dir() / "learn_summary.txt"


def earlier_summary_path() -> Path:
    """再開前の試行の要約 (Drive の `learn_summary.txt` を取り戻したもの)．"""
    return job_dir() / "learn_summary_before_resume.txt"


def pidfile() -> Path:
    return job_dir() / "worker.pid"


def hold_file() -> Path:
    return job_dir() / "KEEP_VM"


def diag_dir() -> Path:
    return job_dir() / "diag"


def pip_lock() -> Path:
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
    """人間とモニタが読む JSON を書く．"""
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


def fetch(rel: str) -> bool:
    """Drive の `rel` (ディレクトリかファイル) をローカルへ取る．"""
    src, dst = DRIVE / rel, WORK / rel
    if not src.exists():
        log(f"  input missing on Drive: {src}")
        return False
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        if src.is_dir():
            if rsync(src, dst, rel):
                return True
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            rc = run(
                ["rsync", "-a", str(src), str(dst)], job_log()
            )
            same = (
                dst.is_file()
                and dst.stat().st_size == src.stat().st_size
            )
            log(
                f"  fetched {rel}: rc={rc} {dst.stat().st_size if dst.is_file() else 0} B "
                f"{'OK' if rc == 0 and same else 'MISMATCH'}"
            )
            if rc == 0 and same:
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


def write_summary() -> None:
    """learn.log から判定に要る行だけを `learn_summary.txt` に書く．

    再開した学習では，再開前の試行の要約を先頭に残す (learn.log は
    VM ごとに消えるので，前の試行の行は Drive の要約にしか無い)．
    """
    if not learn_log().exists():
        return
    earlier = (
        earlier_summary_path()
        .read_text(errors="replace")
        .splitlines()
        if earlier_summary_path().exists()
        else []
    )
    lines = [
        line
        for line in learn_log()
        .read_text(errors="replace")
        .splitlines()
        if any(p in line for p in SUMMARY_PATTERNS)
    ]
    summary_path().write_text("\n".join(earlier + lines) + "\n")


def sync_job_dir(final: bool = False) -> bool:
    """STATUS・要約・ログを Drive へ逃がす．

    書き込み中のログ (`job.log` / 学習中の `learn.log`) は件数照合が必ず
    ずれるので本体は除き，`job.log` は別名の snapshot を送る．学習が
    終わったあと (`final`) は `learn.log` も止まっているので snapshot を送る．
    **VM を手放すと記録は消える**ので，成否を問わず unassign の前に通す．

    Returns:
        rsync が成功したか．
    """
    dst = job_drive_dir()
    dst.mkdir(parents=True, exist_ok=True)
    write_summary()
    if job_log().exists():
        shutil.copyfile(
            job_log(), job_dir() / "job_log_snapshot.txt"
        )
    if final and learn_log().exists():
        shutil.copyfile(
            learn_log(), job_dir() / "learn_log_snapshot.txt"
        )
    rc = subprocess.call(
        [
            "rsync",
            "-a",
            "--exclude",
            job_log().name,
            "--exclude",
            learn_log().name,
            "--exclude",
            pidfile().name,
            f"{job_dir()}/",
            f"{dst}/",
        ]
    )
    log(f"  rsync job dir -> Drive: rc={rc}")
    return rc == 0


def sync_outputs(label: str) -> bool:
    """モデルと TensorBoard ログを Drive へ逃がす．"""
    ok = True
    for rel in (model_rel(), log_rel()):
        src = WORK / rel
        if src.exists():
            ok &= rsync(src, DRIVE / rel, f"{rel} ({label})")
    return ok


def saved_epochs(model_dir: Path) -> list[int]:
    """保存済みモデル (`*_<epoch>_fp16.onnx`) の epoch を昇順で返す．

    learn-model は監視指標が改善した epoch だけを保存するので，
    最後の要素が底 (best) の epoch になる．
    """
    epochs = []
    for p in model_dir.glob("*_fp16.onnx"):
        m = _SAVED_EPOCH_RE.search(p.name)
        if m:
            epochs.append(int(m.group(1)))
    return sorted(set(epochs))


def last_epoch_started(logfile: Path) -> int | None:
    """learn.log の末尾から，最後に始まった epoch 番号を拾う．"""
    if not logfile.exists():
        return None
    with logfile.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - (1 << 20)))
        tail = fh.read().decode(errors="replace")
    found = _EPOCH_RE.findall(tail)
    return int(found[-1]) if found else None


def early_stopping_line(logfile: Path) -> str | None:
    """`Early stopping:` 行 (無ければ None — epoch 上限まで走った / 落ちた)．"""
    if not logfile.exists():
        return None
    found = None
    for line in logfile.read_text(
        errors="replace"
    ).splitlines():
        if "Early stopping:" in line:
            found = line.strip()
    return found


def install_wheel() -> None:
    """Release `latest` から実行中の Python 版に合う wheel を `[cuda]` で入れる．

    手順は docs/colab-cli-notes.md §6 / §10.1 が正 (タグ固定の
    `releases/tags/latest`，`cp{major}{minor}` で 1 枚に絞る，pip の
    受信待ちと丸ごとの再試行，点検とワーカーの排他)．学習は torch と，
    モデル書き出しの onnx / onnxslim / onnxruntime を使うので `[cuda]`．
    ONNX の GPU 推論はしないので `ldconfig` の手順は要らない．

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
        f"maou[cuda] @ {wheels[0]}",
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


def fail(error: str) -> int:
    """失敗を記録し，diag と保存済みモデルを Drive へ逃がしてから VM を手放す．

    docs/colab-cli-notes.md §10 の MUST: 退避が rsync で確かめられたときだけ
    猶予のあと unassign する．退避できなければ VM を残す．
    """
    log(f"FATAL {error}")
    set_status(phase="failed", error=error)
    collect_diag()
    ok = sync_outputs("evacuate")
    ok &= sync_job_dir(final=True)
    if ok:
        unassign(UNASSIGN_GRACE_MIN)
    else:
        log(
            "UNASSIGN_SKIPPED reason=evacuation failed; VM kept"
        )
    return 1


# =====================================================================
# ワーカー (nohup の別プロセスで走る本体)
# =====================================================================
def learn_cmd(resume: bool = False) -> list[str]:
    """learn-model のコマンドライン (入出力パス + `LEARN_ARGS`)．

    Args:
        resume: `training_state.pt` から再開するか．
    """
    resume_args = (
        ["--resume-training-from", str(WORK / state_rel())]
        if resume
        else []
    )
    return [
        *MAOU_CMD,
        "learn-model",
        "--stage3-data-path",
        str(WORK / TRAIN_REL),
        "--stage3-validation-data-path",
        str(WORK / VAL_REL),
        "--model-dir",
        str(WORK / model_rel()),
        "--log-dir",
        str(WORK / log_rel()),
        "--resume-backbone-from",
        str(WORK / BACKBONE_REL),
        *resume_args,
        *LEARN_ARGS,
    ]


def worker() -> int:
    """fetch → learn (定期退避) → 最終同期 → unassign を通しでやる．"""
    set_status(
        phase="fetch",
        started=now(),
        pid=os.getpid(),
        train=TRAIN_REL,
        val=VAL_REL,
        models=model_rel(),
        logs=log_rel(),
    )
    log(f"=== learn job start (tag {TAG}) on {TRAIN_REL}")

    # この TAG の出力が Drive にあれば，学習状態から続ける．学習状態の
    # 無い出力 (古い wheel の学習の残り) とは混ぜない
    n_prev, _ = tree_size(DRIVE / model_rel())
    resume = n_prev > 0
    if resume:
        if not (DRIVE / state_rel()).is_file():
            return fail(
                f"{model_rel()} on Drive already has {n_prev} file(s) "
                f"but no {TRAINING_STATE_NAME} to resume from; "
                "set a new TAG"
            )
        log(f"  resuming from {state_rel()} on Drive")
        set_status(resumed=True)

    install_wheel()

    for rel in (TRAIN_REL, VAL_REL, BACKBONE_REL):
        if not fetch(rel):
            return fail(f"fetch failed: {rel}")

    if resume:
        # モデル / ログを取り戻す (以後の同期は --delete なので，取り戻さずに
        # 始めると Drive の保存済み epoch を消してしまう)
        for rel in (model_rel(), log_rel()):
            if (DRIVE / rel).exists() and not fetch(rel):
                return fail(f"fetch failed: {rel}")
        drive_summary = job_drive_dir() / summary_path().name
        if drive_summary.is_file():
            shutil.copyfile(
                drive_summary, earlier_summary_path()
            )

    for rel in (model_rel(), log_rel()):
        (WORK / rel).mkdir(parents=True, exist_ok=True)
    cmd = learn_cmd(resume=resume)
    log("$ " + shlex.join(cmd))
    set_status(phase="learn", learn_started=now())
    t0 = time.monotonic()
    with learn_log().open("a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT
        )
    next_sync = time.monotonic() + SYNC_EVERY_MIN * 60
    while proc.poll() is None:
        time.sleep(POLL_S)
        if time.monotonic() >= next_sync:
            log("  periodic sync of models / logs to Drive")
            sync_outputs("periodic")
            epochs = saved_epochs(WORK / model_rel())
            set_status(
                phase="learn",
                epoch=last_epoch_started(learn_log()),
                saved_epochs=epochs,
                elapsed_h=round(
                    (time.monotonic() - t0) / 3600, 2
                ),
            )
            sync_job_dir()
            next_sync = time.monotonic() + SYNC_EVERY_MIN * 60
    rc = proc.returncode
    elapsed = int(time.monotonic() - t0)
    log(f"  learn rc={rc} elapsed={elapsed}s")

    epochs = saved_epochs(WORK / model_rel())
    stop_line = early_stopping_line(learn_log())
    common: dict[str, object] = {
        "exit": rc,
        "elapsed_s": elapsed,
        "epoch": last_epoch_started(learn_log()),
        "saved_epochs": epochs,
        "best_epoch": epochs[-1] if epochs else None,
        "early_stopping": stop_line,
    }
    if rc != 0:
        set_status(**common)
        return fail(
            f"learn-model rc={rc} (see learn_summary.txt)"
        )
    if not epochs:
        set_status(**common)
        return fail("learn-model saved no model")

    set_status(phase="sync", **common)
    ok = sync_outputs("final")
    set_status(phase="done" if ok else "failed", evacuated=ok)
    ok_job = sync_job_dir(final=True)
    log(
        f"JOB_DONE exit={rc} best_epoch={epochs[-1]} "
        f"saved={epochs} early_stopping={'yes' if stop_line else 'no'} "
        f"EVACUATED={'OK' if ok and ok_job else 'FAILED'}"
    )
    if not (ok and ok_job):
        collect_diag()
        sync_job_dir(final=True)
        log(
            "UNASSIGN_SKIPPED reason=evacuation incomplete; VM kept"
        )
        return 1
    unassign(UNASSIGN_GRACE_MIN)
    return 0


# =====================================================================
# セル側 (ブラウザの kernel で走る)
# =====================================================================
def check() -> int:
    """投入前の点検．学習は起こさず，各項目に PASS / FAIL を出す．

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

    print(f"=== preflight (learn-model, tag {TAG}) {now()} ===")
    item(DRIVE.exists(), "Drive mounted", str(DRIVE))

    prev = read_status(job_drive_dir() / "STATUS")
    if prev:
        print(
            f"[INFO] 前回 ({prev.get('updated', '?')}): "
            f"phase={prev.get('phase')} best_epoch={prev.get('best_epoch')} "
            f"early_stopping={prev.get('early_stopping')}"
        )
        if (
            prev.get("phase") == "done"
            and prev.get("exit") == 0
        ):
            print(
                "[DONE] **この TAG の学習は完了しています．セル C は不要です．**"
            )

    # 前処理の判定を引き継ぐ (置換件数の非空性と被覆率，出力の照合)
    pre = read_status(
        DRIVE
        / "maou_test"
        / "jobs"
        / PREPROCESS_JOB_NAME
        / "STATUS"
    )
    item(
        pre.get("phase") == "done" and pre.get("exit") == 0,
        "preprocess done",
        f"phase={pre.get('phase')} exit={pre.get('exit')}",
    )
    item(
        pre.get("verdict") == "ok",
        "preprocess verdict",
        f"verdict={pre.get('verdict')} applied={pre.get('search_values_applied')} "
        f"loaded={pre.get('search_values_loaded')} ratio={pre.get('applied_ratio')}",
    )
    n_tr, b_tr = tree_size(DRIVE / TRAIN_REL)
    item(
        n_tr > 0
        and (n_tr, b_tr)
        == (pre.get("files"), pre.get("bytes")),
        "train data matches preprocess record",
        f"{TRAIN_REL}: {n_tr} files / {b_tr} B "
        f"(record {pre.get('files')} / {pre.get('bytes')})",
    )
    n_val, _ = tree_size(DRIVE / VAL_REL)
    item(n_val > 0, "val data", f"{VAL_REL}: {n_val} files")
    item(
        (DRIVE / BACKBONE_REL).is_file(),
        "backbone",
        BACKBONE_REL,
    )
    n_prev, _ = tree_size(DRIVE / model_rel())
    resumable = (DRIVE / state_rel()).is_file()
    item(
        n_prev == 0 or resumable,
        "model dir is new or resumable",
        f"{model_rel()}: {n_prev} files"
        + (
            ""
            if n_prev == 0
            else f" — {TRAINING_STATE_NAME} から再開する"
            if resumable
            else f" — {TRAINING_STATE_NAME} が無い．TAG を新しくする"
        ),
    )

    try:
        install_wheel()
        item(True, "wheel", "maou[cuda] installed")
    except Exception as exc:
        item(False, "wheel", f"{type(exc).__name__}: {exc}")
    help_out = subprocess.run(
        [*MAOU_CMD, "learn-model", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    missing = [
        opt
        for opt in LEARN_ARGS
        + ("--resume-backbone-from", "--resume-training-from")
        if opt.startswith("--") and opt not in help_out.stdout
    ]
    item(
        help_out.returncode == 0 and not missing,
        "learn-model accepts LEARN_ARGS",
        f"rc={help_out.returncode} missing={missing}",
    )
    torch_out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; print(torch.__version__, torch.cuda.is_available(),"
            " torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    item(
        torch_out.returncode == 0
        and " True " in f" {torch_out.stdout.strip()} ",
        "torch sees the GPU",
        (torch_out.stdout or torch_out.stderr).strip()[-200:],
    )

    mem = subprocess.run(
        ["free", "-g"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"[INFO] memory:\n{mem.stdout.strip()}")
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
        モニタすべきワーカーがいるか．この TAG が完了済みなら起こさない．
    """
    if worker_alive():
        log(
            f"worker already running (pid {pidfile().read_text().strip()}); attaching"
        )
        return True
    prev = read_status(job_drive_dir() / "STATUS")
    if prev.get("phase") == "done" and prev.get("exit") == 0:
        print(
            f"learn {TAG} already done ({prev.get('updated')}); "
            f"best_epoch={prev.get('best_epoch')}. Not starting."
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
        print(
            f"=== learn-model monitor (tag {TAG})  {now()} ==="
        )
        print(f"worker alive: {worker_alive()}")
        if status_path().exists():
            print(status_path().read_text())
        print(
            f"epoch started: {last_epoch_started(learn_log())}  "
            f"saved: {saved_epochs(WORK / model_rel())}"
        )
        if job_log().exists():
            lines = (
                job_log()
                .read_text(errors="replace")
                .splitlines()
            )
            print("\n--- job.log (last 10) ---")
            print("\n".join(lines[-10:]))
        if not worker_alive():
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
        except Exception as exc:  # 何であれ記録して退避する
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
