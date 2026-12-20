"""Stage 3 学習をエポック境界から再開するための学習状態．

`learn-model` は監視指標が改善した epoch の ONNX しか保存しないので，
プロセスが落ちると optimizer / LR スケジューラ / early stopping の状態が
失われ，最初からやり直すしかなかった．ここでは epoch の終わりごとに
それらを 1 ファイル (:data:`TRAINING_STATE_FILENAME`) へ上書き保存し，
``--resume-training-from`` で次の epoch から続きを走らせる．

再開で一致させるもの:

- モデル / optimizer / LR スケジューラの状態 (LR はバッチ単位で進むので
  スケジューラの ``state_dict`` をそのまま戻す)
- early stopping の状態 (ベスト値，改善しなかった連続エポック数)
- 次に走る epoch 番号と run id (モデル / TensorBoard の出力名を引き継ぐ)
- torch / CUDA / numpy / random の乱数状態 (エポック境界の時点)

一致しないもの: persistent worker の streaming DataLoader は worker の
シードがプロセスの起動時に決まるので，再開後のデータの並びは通しの run と
同じにならない．GradScaler は通しの run でも epoch ごとに作り直している
ので保存しない．
"""

from __future__ import annotations

import logging
import os
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

logger: logging.Logger = logging.getLogger(__name__)

#: model_dir に置く学習状態のファイル名．
TRAINING_STATE_FILENAME = "training_state.pt"

#: 学習状態ファイルの形式の版．中身を変えたら上げる．
TRAINING_STATE_FORMAT = 1


@dataclass(frozen=True)
class EarlyStoppingState:
    """early stopping とチェックポイント保存の判定に使う状態．

    Attributes:
        best_vloss: 検証損失 (合算) のベスト．HParams に残す記録用．
        best_monitored: 監視指標のベスト．
        epochs_without_improvement: 監視指標が改善しなかった連続エポック数．
    """

    best_vloss: float
    best_monitored: float
    epochs_without_improvement: int


@dataclass(frozen=True)
class TrainingState:
    """エポック境界での学習状態．

    Attributes:
        next_epoch: 次に走る epoch 番号 (0 始まり)．完了した epoch 数と同じ．
        run_id: モデルファイル名と TensorBoard ディレクトリに使う run の時刻．
        early_stopping: early stopping の状態．
        fingerprint: 再開してよいかを判定する学習設定．
        model: モデルの ``state_dict``．
        optimizer: optimizer の ``state_dict``．
        lr_scheduler: LR スケジューラの ``state_dict`` (無ければ None)．
        rng: 乱数状態 (:func:`capture_rng_state` の戻り値)．
    """

    next_epoch: int
    run_id: str
    early_stopping: EarlyStoppingState
    fingerprint: dict[str, Any]
    model: Mapping[str, torch.Tensor]
    optimizer: dict[str, Any]
    lr_scheduler: dict[str, Any] | None
    rng: dict[str, Any]


def capture_rng_state() -> dict[str, Any]:
    """torch / CUDA / numpy / random の乱数状態を取る．

    ``torch.load(weights_only=True)`` で読めるように，numpy の状態配列は
    list にしておく．

    Returns:
        :func:`restore_rng_state` に渡せる dict．
    """
    np_state = cast(
        tuple[str, np.ndarray, int, int, float],
        np.random.get_state(legacy=True),
    )
    return {
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
        "numpy": [
            np_state[0],
            np_state[1].tolist(),
            int(np_state[2]),
            int(np_state[3]),
            float(np_state[4]),
        ],
        "python": random.getstate(),
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """:func:`capture_rng_state` で取った乱数状態を戻す．

    CUDA の状態は保存時と同じデバイス数が見えるときだけ戻す
    (GPU の台数が変わった再開では警告して捨てる)．

    Args:
        state: :func:`capture_rng_state` の戻り値．
    """
    torch.set_rng_state(state["torch"])
    cuda_states = list(state.get("cuda", []))
    if torch.cuda.is_available() and cuda_states:
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            logger.warning(
                "CUDA RNG state not restored: saved for %d "
                "device(s), %d visible",
                len(cuda_states),
                torch.cuda.device_count(),
            )
    np_state = state["numpy"]
    np.random.set_state(
        (
            np_state[0],
            np.asarray(np_state[1], dtype=np.uint32),
            np_state[2],
            np_state[3],
            np_state[4],
        )
    )
    py_state = state["python"]
    random.setstate(
        (py_state[0], tuple(py_state[1]), py_state[2])
    )


def save_training_state(
    state: TrainingState, path: Path
) -> None:
    """学習状態を ``path`` へ上書き保存する．

    書きかけのファイルが残らないよう，同じディレクトリの一時ファイルに
    書いてから :func:`os.replace` で置き換える．

    Args:
        state: 保存する学習状態．
        path: 保存先．
    """
    payload = {
        "format": TRAINING_STATE_FORMAT,
        "next_epoch": state.next_epoch,
        "run_id": state.run_id,
        "early_stopping": {
            "best_vloss": state.early_stopping.best_vloss,
            "best_monitored": state.early_stopping.best_monitored,
            "epochs_without_improvement": (
                state.early_stopping.epochs_without_improvement
            ),
        },
        "fingerprint": state.fingerprint,
        "model": dict(state.model),
        "optimizer": state.optimizer,
        "lr_scheduler": state.lr_scheduler,
        "rng": state.rng,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_training_state(path: Path) -> TrainingState:
    """:func:`save_training_state` で保存した学習状態を読む．

    テンソルは CPU に読む (``load_state_dict`` が各デバイスへ移す)．

    Args:
        path: 学習状態ファイル．

    Returns:
        読み込んだ学習状態．

    Raises:
        ValueError: 形式の版が合わないとき．
    """
    payload = torch.load(
        path, map_location="cpu", weights_only=True
    )
    fmt = payload.get("format")
    if fmt != TRAINING_STATE_FORMAT:
        raise ValueError(
            f"Unsupported training state format {fmt!r} in "
            f"{path} (expected {TRAINING_STATE_FORMAT})"
        )
    es = payload["early_stopping"]
    return TrainingState(
        next_epoch=int(payload["next_epoch"]),
        run_id=str(payload["run_id"]),
        early_stopping=EarlyStoppingState(
            best_vloss=float(es["best_vloss"]),
            best_monitored=float(es["best_monitored"]),
            epochs_without_improvement=int(
                es["epochs_without_improvement"]
            ),
        ),
        fingerprint=dict(payload["fingerprint"]),
        model=payload["model"],
        optimizer=payload["optimizer"],
        lr_scheduler=payload["lr_scheduler"],
        rng=payload["rng"],
    )


def fingerprint_mismatches(
    saved: Mapping[str, Any], current: Mapping[str, Any]
) -> list[str]:
    """保存時と現在の学習設定の食い違いを列挙する．

    Args:
        saved: 学習状態に保存された設定．
        current: 再開しようとしている run の設定．

    Returns:
        ``key: saved -> current`` 形式の食い違い (一致すれば空)．
    """
    keys = sorted(set(saved) | set(current))
    return [
        f"{key}: {saved.get(key)!r} -> {current.get(key)!r}"
        for key in keys
        if saved.get(key) != current.get(key)
    ]
