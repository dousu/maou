"""``scripts/colab_preprocess_job.py`` (前処理だけの Colab driver) のテスト．

Drive / VM は tmp_path で代替し，maou CLI は偽のスクリプトに差し替える．
探索値の渡し順・前回出力の掃除・置換件数の判定・失敗時の退避を固定する．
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

import colab_preprocess_job as job_mod

pytestmark = pytest.mark.skipif(
    shutil.which("rsync") is None, reason="rsync is required"
)

# 偽の `maou pre-process`．環境変数で振る舞いを変える:
#   FAKE_RC      exit code
#   FAKE_LOADED  "Loaded N search values" の N
#   FAKE_APPLIED search_values_applied
#   FAKE_BATCH_ERROR 結果 JSON にバッチの例外を混ぜる
FAKE_PREPROCESS = textwrap.dedent(
    """
    import json, os, sys
    from pathlib import Path
    args = sys.argv[1:]
    assert args[0] == "pre-process", args
    out = Path(args[args.index("--output-dir") + 1])
    Path(os.environ["FAKE_ARGV"]).write_text(json.dumps(args))
    rc = int(os.environ.get("FAKE_RC", "0"))
    if rc:
        print("boom", file=sys.stderr)
        sys.exit(rc)
    out.mkdir(parents=True, exist_ok=True)
    (out / "transformed_chunk0000.feather").write_bytes(b"x" * 10)
    loaded = os.environ.get("FAKE_LOADED", "100")
    print(f"INFO Loaded {loaded} search values from 3 file(s) under a, b, c: ...")
    result = {
        "aggregated": "success 1000 rows (chunked)",
        "fallback_positions": "0",
        "search_values_applied": os.environ.get("FAKE_APPLIED", "100"),
    }
    if os.environ.get("FAKE_BATCH_ERROR"):
        result["part3"] = "Dataname part3 generated an exception: oops"
    print(json.dumps(result))
    """
)


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    """Drive / WORK / 偽 CLI を用意し，driver の設定を差し替える．"""
    drive, work = tmp_path / "drive", tmp_path / "work"
    for rel in (
        job_mod.HCPE_REL,
        *job_mod.SEARCH_VALUE_RELS,
    ):
        d = drive / rel
        d.mkdir(parents=True)
        (d / "part.feather").write_bytes(b"data")
    fake = tmp_path / "fake_maou.py"
    fake.write_text(FAKE_PREPROCESS)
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
    return {"drive": drive, "work": work, "argv": argv_file}


def _drive_status(drive: Path) -> dict[str, object]:
    return json.loads(
        (
            drive
            / "maou_test"
            / "jobs"
            / job_mod.JOB_NAME
            / "STATUS"
        ).read_text()
    )


class TestWorker:
    def test_success_records_counts_and_syncs(
        self, env: dict[str, Path]
    ) -> None:
        assert job_mod.worker() == 0
        status = _drive_status(env["drive"])
        assert status["phase"] == "done"
        assert status["exit"] == 0
        assert status["verdict"] == "ok"
        assert status["search_values_loaded"] == 100
        assert status["search_values_applied"] == 100
        assert status["evacuated"] is True
        out = env["drive"] / job_mod.OUT_REL
        assert (out / "transformed_chunk0000.feather").is_file()
        assert status["files"] == 1
        # CPU ランタイムの大きさを決めるための実測が残る
        assert isinstance(status["mem_used_peak_gib"], float)
        assert isinstance(status["mem_total_gib"], float)
        assert isinstance(status["cpu_count"], int)

    def test_search_values_are_passed_in_order(
        self, env: dict[str, Path]
    ) -> None:
        job_mod.worker()
        args = json.loads(env["argv"].read_text())
        passed = [
            args[i + 1]
            for i, a in enumerate(args)
            if a == "--search-value-path"
        ]
        assert passed == [
            str(env["work"] / rel)
            for rel in job_mod.SEARCH_VALUE_RELS
        ]
        assert args[args.index("--input-path") + 1] == str(
            env["work"] / job_mod.HCPE_REL
        )

    def test_previous_local_output_is_cleared(
        self, env: dict[str, Path]
    ) -> None:
        stale = env["work"] / job_mod.OUT_REL / "stale.feather"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")
        assert job_mod.worker() == 0
        assert not stale.exists()
        assert not (
            env["drive"] / job_mod.OUT_REL / "stale.feather"
        ).exists()

    def test_low_coverage_is_suspect(
        self,
        env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FAKE_APPLIED", "50")
        assert job_mod.worker() == 0
        status = _drive_status(env["drive"])
        assert status["phase"] == "done"
        assert status["verdict"] == "suspect"

    def test_batch_error_fails(
        self,
        env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FAKE_BATCH_ERROR", "1")
        assert job_mod.worker() == 1
        status = _drive_status(env["drive"])
        assert status["phase"] == "failed"
        assert "batch error" in str(status["error"])

    def test_nonzero_rc_fails_with_diag(
        self,
        env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FAKE_RC", "3")
        assert job_mod.worker() == 1
        status = _drive_status(env["drive"])
        assert status["phase"] == "failed"
        assert "rc=3" in str(status["error"])
        diag = (
            env["drive"]
            / "maou_test"
            / "jobs"
            / job_mod.JOB_NAME
            / "diag"
        )
        assert (diag / "free.txt").is_file()
        assert not (env["drive"] / job_mod.OUT_REL).exists()

    def test_missing_input_fails_before_preprocess(
        self, env: dict[str, Path]
    ) -> None:
        shutil.rmtree(
            env["drive"] / job_mod.SEARCH_VALUE_RELS[-1]
        )
        assert job_mod.worker() == 1
        assert not env["argv"].exists()
        assert "fetch failed" in str(
            _drive_status(env["drive"])["error"]
        )


class TestParsing:
    def test_parse_result_takes_last_json(
        self, tmp_path: Path
    ) -> None:
        log = tmp_path / "preprocess.log"
        log.write_text(
            '{"aggregated": "first"}\n'
            "noise {not json\n"
            '{"aggregated": "second", "search_values_applied": "7"}\n'
            "INFO trailing line\n"
        )
        result = job_mod.parse_result(log)
        assert result is not None
        assert result["aggregated"] == "second"

    def test_parse_loaded(self, tmp_path: Path) -> None:
        log = tmp_path / "preprocess.log"
        log.write_text(
            "2026 INFO Loaded 24518 search values from 42 file(s) under x: y\n"
        )
        assert job_mod.parse_loaded(log) == 24518

    @pytest.mark.parametrize(
        ("loaded", "applied", "expected"),
        [
            (100, 100, "ok"),
            (100, 99, "ok"),
            (100, 98, "suspect"),
            (None, 100, "suspect"),
            (0, 0, "suspect"),
            (100, None, "suspect"),
        ],
    )
    def test_judge(
        self,
        loaded: int | None,
        applied: int | None,
        expected: str,
    ) -> None:
        assert job_mod.judge(loaded, applied)[0] == expected


class TestEnsureWorker:
    def test_does_not_restart_a_finished_job(
        self, env: dict[str, Path]
    ) -> None:
        status = (
            env["drive"]
            / "maou_test"
            / "jobs"
            / job_mod.JOB_NAME
            / "STATUS"
        )
        status.parent.mkdir(parents=True)
        status.write_text(
            json.dumps({"phase": "done", "exit": 0})
        )
        assert job_mod.ensure_worker() is False
        assert not job_mod.pidfile().exists()


class TestProvenance:
    def test_teachers_from_provenance(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "provenance.json").write_text(
            json.dumps(
                {
                    "runs": [
                        {"model_sha256": "a"},
                        {"model_sha256": "a"},
                    ]
                }
            )
        )
        assert job_mod.provenance_teachers(tmp_path) == {"a"}

    def test_missing_provenance_is_none(
        self, tmp_path: Path
    ) -> None:
        assert job_mod.provenance_teachers(tmp_path) is None


def test_meminfo_gib() -> None:
    mem = job_mod.meminfo_gib()
    assert mem is not None
    total, used = mem
    assert 0 < used < total
