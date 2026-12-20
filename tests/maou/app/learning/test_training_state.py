"""Stage 3 学習をエポック境界から再開する機能のテスト．"""

from __future__ import annotations

import random
import shutil
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from maou.app.learning import dl as dl_module
from maou.app.learning.dl import Learning
from maou.app.learning.policy_targets import PolicyTargetMode
from maou.app.learning.training_state import (
    TRAINING_STATE_FILENAME,
    EarlyStoppingState,
    TrainingState,
    capture_rng_state,
    fingerprint_mismatches,
    load_training_state,
    restore_rng_state,
    save_training_state,
)
from maou.domain.data.columnar_batch import ColumnarBatch
from maou.domain.move.label import MOVE_LABELS_NUM


class FakePreprocessingSource:
    """前処理済みデータの streaming source (毎回同じ中身を返す)．"""

    def __init__(
        self, *, n_files: int, rows_per_file: int
    ) -> None:
        self._n_files = n_files
        self._rows_per_file = rows_per_file

    @property
    def file_paths(self) -> list[Path]:
        return [
            Path(f"/fake/file_{i}.feather")
            for i in range(self._n_files)
        ]

    @property
    def total_rows(self) -> int:
        return self._n_files * self._rows_per_file

    @property
    def row_counts(self) -> list[int]:
        return [self._rows_per_file] * self._n_files

    def _batch(self, index: int) -> ColumnarBatch:
        rng = np.random.default_rng(123 + index)
        n = self._rows_per_file
        return ColumnarBatch(
            board_positions=rng.integers(
                0, 30, size=(n, 9, 9), dtype=np.uint8
            ),
            pieces_in_hand=rng.integers(
                0, 5, size=(n, 14), dtype=np.uint8
            ),
            move_label=rng.random((n, MOVE_LABELS_NUM)).astype(
                np.float16
            ),
            result_value=rng.random(n).astype(np.float16),
        )

    def iter_files_columnar(
        self,
    ) -> Generator[ColumnarBatch, None, None]:
        for i in range(self._n_files):
            yield self._batch(i)

    def iter_files_columnar_subset(
        self,
        file_paths: list[Path],
    ) -> Generator[ColumnarBatch, None, None]:
        index = {p: i for i, p in enumerate(self.file_paths)}
        for fp in file_paths:
            yield self._batch(index[fp])


def _draw() -> tuple[float, float, float]:
    return (
        float(torch.rand(1).item()),
        float(np.random.rand()),
        random.random(),
    )


class TestRngState:
    def test_restore_replays_the_same_draws(self) -> None:
        state = capture_rng_state()
        first = _draw()
        restore_rng_state(state)
        assert _draw() == first

    def test_survives_a_save_load_roundtrip(
        self, tmp_path: Path
    ) -> None:
        """weights_only で読めて，乱数状態も戻る．"""
        model = torch.nn.Linear(2, 1)
        path = tmp_path / TRAINING_STATE_FILENAME
        save_training_state(
            TrainingState(
                next_epoch=3,
                run_id="20261220_120000",
                early_stopping=EarlyStoppingState(
                    best_vloss=0.5,
                    best_monitored=0.25,
                    epochs_without_improvement=2,
                ),
                fingerprint={"epoch": 10, "lr": 0.1},
                model=model.state_dict(),
                optimizer=torch.optim.AdamW(
                    model.parameters()
                ).state_dict(),
                lr_scheduler=None,
                rng=capture_rng_state(),
            ),
            path,
        )
        first = _draw()

        loaded = load_training_state(path)

        assert loaded.next_epoch == 3
        assert loaded.run_id == "20261220_120000"
        assert loaded.early_stopping == EarlyStoppingState(
            best_vloss=0.5,
            best_monitored=0.25,
            epochs_without_improvement=2,
        )
        assert loaded.fingerprint == {"epoch": 10, "lr": 0.1}
        restore_rng_state(loaded.rng)
        assert _draw() == first
        assert not (
            tmp_path / f".{TRAINING_STATE_FILENAME}.tmp"
        ).exists()


class TestFingerprintMismatches:
    def test_empty_when_equal(self) -> None:
        assert fingerprint_mismatches({"a": 1}, {"a": 1}) == []

    def test_lists_changed_and_missing_keys(self) -> None:
        assert fingerprint_mismatches(
            {"a": 1, "b": 2}, {"a": 1, "b": 3, "c": 4}
        ) == ["b: 2 -> 3", "c: None -> 4"]


def _option(
    tmp_path: Path, name: str, **overrides: Any
) -> Learning.LearningOption:
    kwargs: dict[str, Any] = {
        "datasource": MagicMock(),
        "gpu": "cpu",
        "compilation": False,
        "test_ratio": 0.2,
        "epoch": 3,
        "batch_size": 4,
        "dataloader_workers": 0,
        "pin_memory": False,
        "prefetch_factor": 2,
        "policy_loss_ratio": 1.0,
        "value_loss_ratio": 1.0,
        "learning_ratio": 0.01,
        "momentum": 0.9,
        "optimizer_name": "adamw",
        "optimizer_beta1": 0.9,
        "optimizer_beta2": 0.999,
        "optimizer_eps": 1e-8,
        "lr_scheduler_name": "warmup_cosine_decay",
        "policy_target_mode": PolicyTargetMode.MOVE_LABEL,
        "log_dir": tmp_path / name / "logs",
        "model_dir": tmp_path / name / "models",
        "streaming": True,
        "streaming_train_source": FakePreprocessingSource(
            n_files=2, rows_per_file=8
        ),
        "streaming_val_source": FakePreprocessingSource(
            n_files=1, rows_per_file=8
        ),
    }
    kwargs.update(overrides)
    return Learning.LearningOption(**kwargs)


@pytest.fixture
def no_onnx_export(
    monkeypatch: pytest.MonkeyPatch,
) -> list[int]:
    """ONNX 書き出しを止め，保存された epoch だけを記録する．"""
    saved: list[int] = []

    def fake_save_model(**kwargs: Any) -> None:
        saved.append(int(kwargs["epoch"]))

    monkeypatch.setattr(
        dl_module.ModelIO, "save_model", fake_save_model
    )
    return saved


def _assert_same_state(
    a: TrainingState, b: TrainingState
) -> None:
    assert a.next_epoch == b.next_epoch
    assert a.run_id == b.run_id
    assert a.early_stopping == b.early_stopping
    assert a.model.keys() == b.model.keys()
    for key in a.model:
        torch.testing.assert_close(
            a.model[key], b.model[key], rtol=0, atol=0
        )
    assert a.lr_scheduler == b.lr_scheduler
    assert (
        a.optimizer["param_groups"]
        == b.optimizer["param_groups"]
    )
    for idx, st in a.optimizer["state"].items():
        for name, value in st.items():
            torch.testing.assert_close(
                value,
                b.optimizer["state"][idx][name],
                rtol=0,
                atol=0,
            )


class TestResumeMatchesUninterruptedRun:
    """1 epoch で落ちた run を再開すると，通しの run と同じ状態に着く．"""

    def test_resume_after_first_epoch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        no_onnx_export: list[int],
    ) -> None:
        # 通しの run．epoch 1 の終わりの学習状態を退避しておく
        after_epoch1 = tmp_path / "after_epoch1.pt"
        real_save = dl_module.save_training_state

        def save_and_keep(
            state: TrainingState, path: Path
        ) -> None:
            real_save(state, path)
            if state.next_epoch == 1:
                shutil.copyfile(path, after_epoch1)

        monkeypatch.setattr(
            dl_module, "save_training_state", save_and_keep
        )
        torch.manual_seed(0)
        Learning().learn(_option(tmp_path, "full"))
        full = load_training_state(
            tmp_path
            / "full"
            / "models"
            / TRAINING_STATE_FILENAME
        )
        saved_full = list(no_onnx_export)
        assert full.next_epoch == 3

        # 再開する run (初期化の乱数をわざと変えても，状態ファイルが上書きする)
        no_onnx_export.clear()
        resume_dir = tmp_path / "resumed" / "models"
        resume_dir.mkdir(parents=True)
        shutil.copyfile(
            after_epoch1, resume_dir / TRAINING_STATE_FILENAME
        )
        torch.manual_seed(1)
        Learning().learn(
            _option(
                tmp_path,
                "resumed",
                resume_training_from=resume_dir
                / TRAINING_STATE_FILENAME,
            )
        )
        resumed = load_training_state(
            resume_dir / TRAINING_STATE_FILENAME
        )

        _assert_same_state(full, resumed)
        # 再開後は epoch 2 から走り，通しの run と同じ epoch を保存する
        assert no_onnx_export == [
            e for e in saved_full if e >= 2
        ]

    def test_rejects_changed_settings(
        self,
        tmp_path: Path,
        no_onnx_export: list[int],
    ) -> None:
        torch.manual_seed(0)
        Learning().learn(_option(tmp_path, "full", epoch=1))
        state_path = (
            tmp_path
            / "full"
            / "models"
            / TRAINING_STATE_FILENAME
        )

        with pytest.raises(ValueError, match="learning_ratio"):
            Learning().learn(
                _option(
                    tmp_path,
                    "resumed",
                    epoch=1,
                    learning_ratio=0.02,
                    resume_training_from=state_path,
                )
            )

    def test_finished_state_runs_no_epoch(
        self,
        tmp_path: Path,
        no_onnx_export: list[int],
    ) -> None:
        torch.manual_seed(0)
        Learning().learn(_option(tmp_path, "full", epoch=1))
        state_path = (
            tmp_path
            / "full"
            / "models"
            / TRAINING_STATE_FILENAME
        )
        before = load_training_state(state_path)
        no_onnx_export.clear()

        Learning().learn(
            _option(
                tmp_path,
                "full",
                epoch=1,
                resume_training_from=state_path,
            )
        )

        assert no_onnx_export == []
        _assert_same_state(
            before, load_training_state(state_path)
        )
