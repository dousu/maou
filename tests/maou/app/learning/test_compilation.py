"""Tests for the torch.compile helper utilities."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from maou.app.learning import compilation
from maou.app.learning.compilation import compile_module
from maou.domain.model.vision_transformer import (
    VisionTransformer,
    VisionTransformerConfig,
)


class _DummyModule(torch.nn.Module):
    def forward(
        self, *inputs: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, ...]:
        return tuple(inputs)


def test_compile_module_uses_static_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``compile_module`` should disable dynamic shape support."""

    module = _DummyModule()
    compiled_module = torch.nn.Sequential(torch.nn.Identity())

    def _fake_compile(
        target: torch.nn.Module, *, dynamic: bool
    ) -> torch.nn.Module:
        assert target is module
        assert dynamic is False
        return compiled_module

    monkeypatch.setattr(torch, "compile", _fake_compile)

    result = compile_module(module)

    assert result is compiled_module


def test_compile_module_allows_dynamic_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Callers can opt into dynamic shape compilation when required."""

    module = _DummyModule()
    compiled_module = torch.nn.Sequential(torch.nn.Identity())

    def _fake_compile(
        target: torch.nn.Module, *, dynamic: bool
    ) -> torch.nn.Module:
        assert target is module
        assert dynamic is True
        return compiled_module

    monkeypatch.setattr(torch, "compile", _fake_compile)

    result = compile_module(module, dynamic=True)

    assert result is compiled_module


def test_compile_module_falls_back_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Errors from ``torch.compile`` should trigger a safe fallback."""

    module = _DummyModule()
    warnings: list[str] = []

    def _raise_compile(
        *args: Any, **kwargs: Any
    ) -> torch.nn.Module:
        raise RuntimeError("compilation failure")

    def _collect_warning(
        message: str, *args: Any, **kwargs: Any
    ) -> None:
        formatted = message % args if args else message
        warnings.append(formatted)

    monkeypatch.setattr(torch, "compile", _raise_compile)

    monkeypatch.setattr(
        compilation.logger, "warning", _collect_warning
    )

    result = compile_module(module)

    assert result is module
    assert warnings
    assert "falling back to eager execution" in warnings[0]


class _SimpleLinear(torch.nn.Module):
    """ウォームアップテスト用のシンプルなモジュール．"""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def test_warmup_compiled_model_triggers_forward() -> None:
    """warmup がフォワードパスを実行し学習モードを復元すること．"""
    from maou.app.learning.compilation import (
        warmup_compiled_model,
    )

    model = _SimpleLinear()
    model.train()

    dummy = torch.randn(2, 4)
    warmup_compiled_model(model, dummy)

    # 学習モードが復元されていること
    assert model.training


def test_warmup_compiled_model_restores_eval_mode() -> None:
    """warmup 前に eval だったモデルは eval のまま復元されること．"""
    from maou.app.learning.compilation import (
        warmup_compiled_model,
    )

    model = _SimpleLinear()
    model.eval()

    dummy = torch.randn(2, 4)
    warmup_compiled_model(model, dummy)

    assert not model.training


def test_warmup_compiled_model_handles_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """warmup のフォワードパスが失敗してもモードが復元されること．"""
    from maou.app.learning.compilation import (
        warmup_compiled_model,
    )

    model = _SimpleLinear()
    model.train()

    def _raise_forward(
        self: torch.nn.Module, *args: Any, **kwargs: Any
    ) -> torch.Tensor:
        raise RuntimeError("forward failed")

    monkeypatch.setattr(
        _SimpleLinear, "forward", _raise_forward
    )

    dummy = torch.randn(2, 4)
    # RuntimeError は _FALLBACK_EXCEPTIONS に含まれるため，
    # 例外は捕捉されて警告ログが出力される
    warmup_compiled_model(model, dummy)

    assert model.training


def test_compile_module_disables_inductor_4x_random(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compile より前に inductor の 4x 乱数経路が無効になる．"""
    config = pytest.importorskip("torch._inductor.config")
    if not hasattr(config, "align_random_eager"):
        pytest.skip("this torch has no 4x random path")
    monkeypatch.setattr(config, "align_random_eager", False)
    seen: list[bool] = []

    def _fake_compile(
        target: torch.nn.Module, *, dynamic: bool
    ) -> torch.nn.Module:
        seen.append(config.align_random_eager)
        return target

    monkeypatch.setattr(torch, "compile", _fake_compile)

    compile_module(_DummyModule())

    assert seen == [True]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)
def test_checkpointed_dropout_gradients_match_when_compiled() -> (
    None
):
    """compile + gradient checkpointing + dropout で勾配がずれない．

    回帰: pytorch/pytorch#198333．バッチが小さい (64 以下) と
    再現しないため，再現する大きさで確かめる．
    """
    batch_size = 192

    def _gradients(
        gradient_checkpointing: bool,
    ) -> torch.Tensor:
        torch.manual_seed(0)
        model = VisionTransformer(
            VisionTransformerConfig(
                num_layers=2,
                dropout=0.1,
                gradient_checkpointing=gradient_checkpointing,
            )
        ).cuda()
        model.train()
        generator = torch.Generator().manual_seed(1)
        inputs = torch.randn(
            batch_size,
            model.config.input_channels,
            model.config.board_size,
            model.config.board_size,
            generator=generator,
        ).cuda()
        compiled = compile_module(model)
        torch.cuda.manual_seed_all(2)
        with torch.autocast("cuda"):
            outputs = compiled(inputs)
        # 学習本体の GradScaler と同じく loss を拡大する．
        # 拡大しないと fp16 の桁落ちが比較に混ざる．
        loss = outputs.float().square().mean() * 4096.0
        loss.backward()
        return torch.cat(
            [
                parameter.grad.flatten().float()
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
        )

    expected = _gradients(gradient_checkpointing=False)
    actual = _gradients(gradient_checkpointing=True)

    relative_error = (
        actual - expected
    ).norm() / expected.norm()
    assert relative_error < 5e-3
