"""``scripts/colab_learn_job.py`` (学習だけの Colab driver) のテスト．

Drive / VM は tmp_path で代替し，maou CLI は偽のスクリプトに差し替える．
コマンドラインの組み立て・出力先の衝突防止・底 epoch と早期終了の記録・
失敗時の退避を固定する．
"""

from __future__ import annotations

import json
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts")
)

import colab_learn_job as job_mod

pytestmark = pytest.mark.skipif(
    shutil.which("rsync") is None, reason="rsync is required"
)

# 偽の `maou learn-model`．epoch 1 と 3 で「改善」してモデルを保存し，
# epoch 4 で早期終了の行を出す．epoch ごとに training_state.pt を書く．
# --resume-training-from があれば，その状態に書かれた epoch の次から走る．
# FAKE_RC で exit code を変える．
FAKE_LEARN = textwrap.dedent(
    """
    import json, os, sys
    from pathlib import Path
    args = sys.argv[1:]
    assert args[0] == "learn-model", args
    Path(os.environ["FAKE_ARGV"]).write_text(json.dumps(args))
    models = Path(args[args.index("--model-dir") + 1])
    logs = Path(args[args.index("--log-dir") + 1])
    (logs / "vit_training_log_x").mkdir(parents=True, exist_ok=True)
    (logs / "vit_training_log_x" / "events.out").write_bytes(b"ev")
    first = 1
    if "--resume-training-from" in args:
        state = Path(args[args.index("--resume-training-from") + 1])
        first = int(state.read_text()) + 1
        print(f"INFO Resuming training from {state}: next epoch {first}")
    for epoch in range(first, 5):
        print(f"INFO EPOCH {epoch}:")
        print("progress " * 50)
        print(f"INFO LOSS train 0.5 valid 0.4 gap +0.1000")
        if epoch in (1, 3):
            for suffix in ("", "_fp16"):
                p = models / f"model_20261205_000000_vit-19.8m_{epoch}{suffix}.onnx"
                p.write_bytes(b"onnx")
                print(f"INFO Saving model to {p}")
        # 中身の長さを変える (rsync は大きさと秒単位の時刻が同じなら飛ばす)
        (models / "training_state.pt").write_text(f"{epoch}\\n")
    rc = int(os.environ.get("FAKE_RC", "0"))
    if rc:
        print("ERROR Error occurred")
        sys.exit(rc)
    print("INFO Early stopping: monitored metric (value) did not improve "
          "for 1 consecutive epochs (patience=1). Stopping at epoch 4 of 100.")
    """
)


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """Drive / WORK / 偽 CLI を用意し，driver の設定を差し替える．"""
    drive, work = tmp_path / "drive", tmp_path / "work"
    for rel in (job_mod.TRAIN_REL, job_mod.VAL_REL):
        d = drive / rel
        d.mkdir(parents=True)
        (d / "part.feather").write_bytes(b"data")
    backbone = drive / job_mod.BACKBONE_REL
    backbone.parent.mkdir(parents=True)
    backbone.write_bytes(b"pt")
    fake = tmp_path / "fake_maou.py"
    fake.write_text(FAKE_LEARN)
    argv_file = tmp_path / "argv.json"
    monkeypatch.setenv("FAKE_ARGV", str(argv_file))
    monkeypatch.delenv("TBE_RUNTIME_ADDR", raising=False)
    monkeypatch.setattr(job_mod, "DRIVE", drive)
    monkeypatch.setattr(job_mod, "WORK", work)
    monkeypatch.setattr(
        job_mod, "MAOU_CMD", (sys.executable, str(fake))
    )
    monkeypatch.setattr(job_mod, "install_wheel", lambda: None)
    monkeypatch.setattr(job_mod, "UNASSIGN_GRACE_MIN", 0.0)
    monkeypatch.setattr(job_mod, "POLL_S", 0.05)
    return {"drive": drive, "work": work, "argv": argv_file}


def _drive_job(drive: Path) -> Path:
    return drive / "maou_test" / "jobs" / job_mod.job_name()


def _drive_status(drive: Path) -> dict[str, object]:
    return json.loads(
        (_drive_job(drive) / "STATUS").read_text()
    )


class TestWorker:
    def test_success_records_best_epoch_and_syncs(
        self, env: dict[str, Path]
    ) -> None:
        assert job_mod.worker() == 0
        status = _drive_status(env["drive"])
        assert status["phase"] == "done"
        assert status["exit"] == 0
        assert status["saved_epochs"] == [1, 3]
        assert status["best_epoch"] == 3
        assert status["epoch"] == 4
        assert "Early stopping:" in str(
            status["early_stopping"]
        )
        models = env["drive"] / job_mod.model_rel()
        assert len(list(models.glob("*_fp16.onnx"))) == 2
        assert (
            env["drive"]
            / job_mod.log_rel()
            / "vit_training_log_x"
            / "events.out"
        ).is_file()
        job = _drive_job(env["drive"])
        summary = (job / "learn_summary.txt").read_text()
        assert "EPOCH 4:" in summary
        assert "Early stopping" in summary
        assert "progress" not in summary
        assert (job / "learn_log_snapshot.txt").is_file()
        assert not (job / "learn.log").exists()

    def test_command_line(self, env: dict[str, Path]) -> None:
        job_mod.worker()
        args = json.loads(env["argv"].read_text())
        work = env["work"]
        assert args[
            args.index("--stage3-data-path") + 1
        ] == str(work / job_mod.TRAIN_REL)
        assert args[
            args.index("--stage3-validation-data-path") + 1
        ] == str(work / job_mod.VAL_REL)
        assert args[
            args.index("--resume-backbone-from") + 1
        ] == str(work / job_mod.BACKBONE_REL)
        assert args[-len(job_mod.LEARN_ARGS) :] == list(
            job_mod.LEARN_ARGS
        )

    def test_refuses_a_used_model_dir(
        self, env: dict[str, Path]
    ) -> None:
        used = env["drive"] / job_mod.model_rel()
        used.mkdir(parents=True)
        (used / "model_old_5_fp16.onnx").write_bytes(b"old")
        assert job_mod.worker() == 1
        assert not env["argv"].exists()
        assert "set a new TAG" in str(
            _drive_status(env["drive"])["error"]
        )

    def test_resumes_from_the_training_state_on_drive(
        self, env: dict[str, Path]
    ) -> None:
        """同じ TAG で流し直すと，Drive の学習状態から続ける．"""
        drive = env["drive"]
        models = drive / job_mod.model_rel()
        models.mkdir(parents=True)
        for suffix in ("", "_fp16"):
            (
                models
                / f"model_20261205_000000_vit-19.8m_1{suffix}.onnx"
            ).write_bytes(b"onnx")
        (models / job_mod.TRAINING_STATE_NAME).write_text("2")
        logs = drive / job_mod.log_rel() / "vit_training_log_x"
        logs.mkdir(parents=True)
        (logs / "events.0").write_bytes(b"ev0")
        job = _drive_job(drive)
        job.mkdir(parents=True)
        (job / "learn_summary.txt").write_text(
            "INFO EPOCH 1:\nINFO EPOCH 2:\nINFO EPOCH 3:\n"
        )

        assert job_mod.worker() == 0

        args = json.loads(env["argv"].read_text())
        assert args[
            args.index("--resume-training-from") + 1
        ] == str(env["work"] / job_mod.state_rel())
        status = _drive_status(drive)
        assert status["phase"] == "done"
        assert status["resumed"] is True
        # 再開前に保存した epoch 1 も Drive に残る
        assert status["saved_epochs"] == [1, 3]
        assert (
            models / job_mod.TRAINING_STATE_NAME
        ).read_text() == "4\n"
        assert (logs / "events.0").is_file()
        summary = (
            (job / "learn_summary.txt").read_text().splitlines()
        )
        assert summary[:3] == [
            "INFO EPOCH 1:",
            "INFO EPOCH 2:",
            "INFO EPOCH 3:",
        ]
        assert any(
            "Resuming training from" in x for x in summary
        )
        assert summary.count("INFO EPOCH 3:") == 2

    def test_failure_evacuates_saved_models(
        self,
        env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FAKE_RC", "1")
        assert job_mod.worker() == 1
        status = _drive_status(env["drive"])
        assert status["phase"] == "failed"
        assert "rc=1" in str(status["error"])
        assert status["best_epoch"] == 3
        models = env["drive"] / job_mod.model_rel()
        assert len(list(models.glob("*_fp16.onnx"))) == 2
        assert (
            _drive_job(env["drive"]) / "diag" / "free.txt"
        ).is_file()

    def test_periodic_sync_runs_during_learning(
        self,
        env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[str] = []
        real = job_mod.sync_outputs

        def spy(label: str) -> bool:
            calls.append(label)
            return real(label)

        monkeypatch.setattr(job_mod, "sync_outputs", spy)
        monkeypatch.setattr(job_mod, "SYNC_EVERY_MIN", 0.0)
        fake = Path(job_mod.MAOU_CMD[1])
        fake.write_text(
            "import time\n"
            + fake.read_text().replace(
                'print(f"INFO EPOCH {epoch}:")',
                'print(f"INFO EPOCH {epoch}:", flush=True); time.sleep(0.2)',
            )
        )
        assert job_mod.worker() == 0
        assert "periodic" in calls
        assert calls[-1] == "final"


class TestHelpers:
    def test_saved_epochs(self, tmp_path: Path) -> None:
        for name in (
            "model_a_vit-19.8m_11_fp16.onnx",
            "model_a_vit-19.8m_11.onnx",
            "model_a_vit-19.8m_2_fp16.onnx",
            "other.txt",
        ):
            (tmp_path / name).write_bytes(b"")
        assert job_mod.saved_epochs(tmp_path) == [2, 11]

    def test_last_epoch_started(self, tmp_path: Path) -> None:
        log = tmp_path / "learn.log"
        log.write_text("EPOCH 9:\nx\nEPOCH 10:\nLOSS train 1\n")
        assert job_mod.last_epoch_started(log) == 10
        assert (
            job_mod.last_epoch_started(tmp_path / "none")
            is None
        )

    def test_does_not_restart_a_finished_job(
        self, env: dict[str, Path]
    ) -> None:
        status = _drive_job(env["drive"]) / "STATUS"
        status.parent.mkdir(parents=True)
        status.write_text(
            json.dumps({"phase": "done", "exit": 0})
        )
        assert job_mod.ensure_worker() is False
        assert not job_mod.pidfile().exists()


class TestCheck:
    def test_preprocess_verdict_gates_the_launch(
        self,
        env: dict[str, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        pre = (
            env["drive"]
            / "maou_test"
            / "jobs"
            / job_mod.PREPROCESS_JOB_NAME
            / "STATUS"
        )
        pre.parent.mkdir(parents=True)
        n, b = job_mod.tree_size(
            env["drive"] / job_mod.TRAIN_REL
        )
        pre.write_text(
            json.dumps(
                {
                    "phase": "done",
                    "exit": 0,
                    "verdict": "suspect",
                    "files": n,
                    "bytes": b,
                }
            )
        )
        assert job_mod.check() == 1
        out = capsys.readouterr().out
        assert "[PASS] preprocess done" in out
        assert "[FAIL] preprocess verdict" in out
        assert (
            "[PASS] train data matches preprocess record" in out
        )
        assert "[PASS] model dir is new or resumable" in out

    def test_used_model_dir_passes_only_with_a_training_state(
        self,
        env: dict[str, Path],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        models = env["drive"] / job_mod.model_rel()
        models.mkdir(parents=True)
        (models / "model_old_5_fp16.onnx").write_bytes(b"old")
        job_mod.check()
        assert (
            "[FAIL] model dir is new or resumable"
            in capsys.readouterr().out
        )

        (models / job_mod.TRAINING_STATE_NAME).write_bytes(
            b"st"
        )
        job_mod.check()
        assert (
            "[PASS] model dir is new or resumable"
            in capsys.readouterr().out
        )
