import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from maou.app.learning.network import (
    BackboneArchitecture,
    Network,
)
from maou.app.learning.setup import ModelFactory
from maou.domain.cloud_storage import CloudStorage
from maou.domain.data.schema import (
    create_empty_preprocessing_array,
)

logger: logging.Logger = logging.getLogger(__name__)


def _dedupe_identical_nodes(onnx_model: Any) -> int:
    """完全に同一なノードの重複を取り除き，除いた数を返す．

    ``convert_float_to_float16`` は，ある fp16 テンソルが複数の
    block 済みノードへ流れるとき，同じ Cast ノードを 2 回吐くこと
    がある．結果は ``name`` / ``op_type`` / ``input`` / ``output``
    がすべて一致する重複で，onnxruntime は
    ``two nodes with same node name`` として**読み込みを拒否する**．

    ノード名はエッジから参照されない (エッジはテンソル名で結ばれる)
    ので，同一入力から同一出力を作る片方を落としてもグラフの計算は
    変わらない．名前だけを付け替える対処では，同じ出力テンソルを 2 つ
    のノードが生成する別の不正グラフになるため採らない．
    """
    graph = onnx_model.graph
    seen: set[
        tuple[str, str, tuple[str, ...], tuple[str, ...]]
    ] = set()
    kept = []
    for node in graph.node:
        key = (
            node.name,
            node.op_type,
            tuple(node.input),
            tuple(node.output),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(node)
    removed = len(graph.node) - len(kept)
    if removed:
        del graph.node[:]
        graph.node.extend(kept)
    return removed


def _assert_onnx_loadable(onnx_path: Path) -> None:
    """保存した ONNX が onnxruntime で読めることを確認する．

    読めないモデルをクラウドへ上げると，学習が完走したのに成果物が
    使えないという形で後段の測定まで壊れる．アップロード前にここで
    落とす．
    """
    import onnxruntime as ort

    try:
        ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
    except Exception as exc:
        raise RuntimeError(
            f"Exported ONNX model is not loadable by onnxruntime: "
            f"{onnx_path}. Refusing to publish it. Original error: {exc}"
        ) from exc


# 出力した ONNX を実際に読む最古の onnxruntime が受け付ける opset の上限．
# 本番の Rust エンジン (maou_search) は ort crate 経由で onnxruntime 1.31 を
# 静的リンクしており (pyproject.toml の onnxruntime-gpu==1.31.* 固定と同じ理由)，
# 1.31 が読めるのは opset 26 まで (27 以上は読み込みを拒否する．実測)．
# さらに TensorRT EP の ONNX パーサ (tensorrt-cu13 10.16) が受け付けるのは
# opset 9-24 なので，両者の小さい方の 24 を上限とする．
# Python 側の onnxruntime は版が固定されていないため，こちらを基準にすると
# ``_assert_onnx_loadable`` は通るのにエンジンで読めないモデルが出荷されうる．
_ONNX_RUNTIME_MAX_OPSET = 24


def _torch_exporter_max_opset() -> int:
    """TorchScript エクスポーター (``dynamo=False``) が生成できる最大 opset．

    PyTorch は公開 API でこの値を出していないため ``torch.onnx._constants``
    から読む．名前が無い PyTorch では，TorchScript エクスポーターが
    長く上限としてきた 20 を返す．
    """
    from torch.onnx import _constants

    return int(
        getattr(
            _constants,
            "ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET",
            20,
        )
    )


def _export_opset() -> int:
    """ONNX 出力に使う opset を返す．

    エクスポーターが生成できる上限と，本番 runtime が読める上限の
    うち小さい方．どちらの上限も超えない範囲で最も新しい opset になる．
    """
    return min(
        _torch_exporter_max_opset(), _ONNX_RUNTIME_MAX_OPSET
    )


class ModelIO:
    @staticmethod
    def _strip_orig_mod_prefix(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Strip ``_orig_mod.`` prefix from state_dict keys.

        ``torch.compile()`` wraps modules and adds an ``_orig_mod.`` prefix
        to every key in :meth:`state_dict`.  This helper removes the prefix
        so that the dict is compatible with uncompiled models.

        Args:
            state_dict: State dict that may contain ``_orig_mod.`` prefixed keys.

        Returns:
            State dict with clean keys.  Returned as-is when no prefix is found.
        """
        if not any(
            key.startswith("_orig_mod.") for key in state_dict
        ):
            return state_dict

        prefix_len = len("_orig_mod.")
        return {
            key[prefix_len:]
            if key.startswith("_orig_mod.")
            else key: value
            for key, value in state_dict.items()
        }

    @staticmethod
    def format_parameter_count(parameter_count: int) -> str:
        """Return a compact，human-friendly parameter count label.

        Args:
            parameter_count: Total number of parameters

        Returns:
            Formatted parameter count (e.g.，"1.2m"，"45k"，"123")

        Examples:
            >>> ModelIO.format_parameter_count(1_234_567)
            '1.2m'
            >>> ModelIO.format_parameter_count(45_000)
            '45k'
            >>> ModelIO.format_parameter_count(123)
            '123'
        """

        def _format(value: float) -> str:
            formatted = f"{value:.1f}"
            if formatted.endswith(".0"):
                return formatted[:-2]
            return formatted

        if parameter_count >= 1_000_000:
            return f"{_format(parameter_count / 1_000_000)}m"
        if parameter_count >= 1_000:
            return f"{_format(parameter_count / 1_000)}k"
        return str(parameter_count)

    @staticmethod
    def generate_model_tag(
        model: Network,
        architecture: BackboneArchitecture,
        *,
        trainable_layers: int | None = None,
    ) -> str:
        """Generate model tag from architecture and parameter count.

        Args:
            model: The neural network model
            architecture: Backbone architecture name
            trainable_layers: Number of trainable backbone groups.
                If specified，appends '-tlN' suffix.

        Returns:
            Model tag (e.g.，"resnet-1.2m"，"vit-19m-tl2")
        """
        parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )
        parameter_label = ModelIO.format_parameter_count(
            parameter_count
        )
        tag = f"{architecture}-{parameter_label}"
        if trainable_layers is not None:
            tag += f"-tl{trainable_layers}"
        return tag

    @staticmethod
    def split_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        """Split state_dict into all head components.

        Splits a full model state_dict into backbone and all head components，
        including the new multi-stage training heads.

        Args:
            state_dict: Complete model state_dict (may include _orig_mod. prefix)

        Returns:
            Tuple of (backbone_dict，policy_head_dict，value_head_dict，
                     reachable_head_dict，legal_moves_head_dict)

        Examples:
            >>> full_dict = model.state_dict()
            >>> backbone，policy，value，reachable，legal = ModelIO.split_state_dict(full_dict)
        """
        backbone_dict: dict[str, torch.Tensor] = {}
        policy_head_dict: dict[str, torch.Tensor] = {}
        value_head_dict: dict[str, torch.Tensor] = {}
        reachable_head_dict: dict[str, torch.Tensor] = {}
        legal_moves_head_dict: dict[str, torch.Tensor] = {}

        # _orig_mod.プレフィックスを除去してから分類・保存する
        clean_state_dict = ModelIO._strip_orig_mod_prefix(
            state_dict
        )

        for key, value in clean_state_dict.items():
            # コンポーネントごとに分類
            if key.startswith("policy_head."):
                policy_head_dict[key] = value
            elif key.startswith("value_head."):
                value_head_dict[key] = value
            elif key.startswith("reachable_head."):
                reachable_head_dict[key] = value
            elif key.startswith("legal_moves_head."):
                legal_moves_head_dict[key] = value
            else:
                # embedding.*, backbone.*, pool.*, _hand_projection.*はすべてbackbone
                backbone_dict[key] = value

        return (
            backbone_dict,
            policy_head_dict,
            value_head_dict,
            reachable_head_dict,
            legal_moves_head_dict,
        )

    @staticmethod
    def _load_component(
        file_path: Path,
        device: torch.device,
        *,
        label: str,
    ) -> dict[str, torch.Tensor]:
        """コンポーネントの state_dict をファイルから読み込む．

        5 つの公開ローダはログ文言以外が同一だったため，読み込み
        セマンティクス (``weights_only``，``map_location``，
        ``_orig_mod.`` プレフィックス除去) をここ 1 箇所に集約する．

        Args:
            file_path: パラメータファイルのパス
            device: パラメータを載せるデバイス
            label: ログに出すコンポーネント名

        Returns:
            プレフィックス除去済みの state_dict
        """
        logger.info(
            f"Loading {label} parameters from {file_path}"
        )
        state_dict: dict[str, torch.Tensor] = torch.load(
            file_path, weights_only=True, map_location=device
        )
        return ModelIO._strip_orig_mod_prefix(state_dict)

    @staticmethod
    def load_backbone(
        file_path: Path, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Load backbone parameters from file.

        Args:
            file_path: Path to backbone parameter file
            device: Device to load parameters to

        Returns:
            Backbone state_dict
        """
        return ModelIO._load_component(
            file_path, device, label="backbone"
        )

    @staticmethod
    def load_policy_head(
        file_path: Path, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Load policy head parameters from file.

        Args:
            file_path: Path to policy head parameter file
            device: Device to load parameters to

        Returns:
            Policy head state_dict
        """
        return ModelIO._load_component(
            file_path, device, label="policy head"
        )

    @staticmethod
    def load_value_head(
        file_path: Path, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Load value head parameters from file.

        Args:
            file_path: Path to value head parameter file
            device: Device to load parameters to

        Returns:
            Value head state_dict
        """
        return ModelIO._load_component(
            file_path, device, label="value head"
        )

    @staticmethod
    def load_reachable_head(
        file_path: Path, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Load reachable squares head parameters from file.

        Used for Stage 1 multi-stage training.

        Args:
            file_path: Path to reachable head parameter file
            device: Device to load parameters to

        Returns:
            Reachable head state_dict
        """
        return ModelIO._load_component(
            file_path,
            device,
            label="reachable squares head",
        )

    @staticmethod
    def load_legal_moves_head(
        file_path: Path, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Load legal moves head parameters from file.

        Used for Stage 2 multi-stage training.

        Args:
            file_path: Path to legal moves head parameter file
            device: Device to load parameters to

        Returns:
            Legal moves head state_dict
        """
        return ModelIO._load_component(
            file_path, device, label="legal moves head"
        )

    @staticmethod
    def save_model(
        *,
        trained_model: Network,
        dir: Path,
        id: str,
        epoch: int,
        device: torch.device,
        architecture: BackboneArchitecture,
        cloud_storage: CloudStorage | None = None,
        verify_export: bool = False,
        architecture_config: dict[str, Any] | None = None,
        hand_projection_dim: int | None = None,
        save_split_params: bool = False,
    ) -> None:
        try:
            import onnx
            import onnxslim
            from onnxruntime.transformers import float16
        except ImportError as exc:
            raise ModuleNotFoundError(
                "ONNX export dependencies are missing. "
                "Install with `uv sync --extra cpu` or "
                "`uv sync --extra cpu-infer` to enable model export."
            ) from exc

        model = ModelFactory.create_shogi_model(
            device,
            architecture=architecture,
            architecture_config=architecture_config,
            hand_projection_dim=hand_projection_dim,
        )

        # torch.compile()で生成されたモデルのstate_dictは_orig_mod.プレフィックス付き
        # そのプレフィックスを除去して通常のモデルと互換性を保つ
        state_dict = ModelIO._strip_orig_mod_prefix(
            trained_model.state_dict()
        )

        model.load_state_dict(state_dict)

        # パラメータ転送の検証
        if verify_export:
            from maou.app.learning.onnx_verifier import (
                ONNXExportVerifier,
            )

            logger.info(
                "Verifying parameter transfer from trained model..."
            )
            param_report = (
                ONNXExportVerifier.verify_parameter_transfer(
                    trained_model=trained_model,
                    fresh_model=model,
                    cleaned_state_dict=state_dict,
                )
            )
            logger.info(param_report.summary())

            if not param_report.success:
                logger.error(
                    "Parameter transfer verification failed!"
                )
                if param_report.missing_parameters:
                    logger.error(
                        f"Missing parameters: {param_report.missing_parameters}"
                    )
                if param_report.value_mismatches:
                    logger.error(
                        f"Value mismatches: {param_report.value_mismatches}"
                    )
                raise RuntimeError(
                    "Parameter transfer verification failed: "
                    "output head parameters may be lost"
                )

            # 出力ヘッドの検証
            head_report = ONNXExportVerifier.verify_output_head_parameters(
                model
            )
            logger.info(head_report.summary())

            if not head_report.success:
                raise RuntimeError(
                    "Output head verification failed: "
                    "policy or value head parameters are invalid"
                )

        # Training modeを確実に解除しておく
        model.train(False)

        # モデルタグの生成 (architecture-parameterCount)
        model_tag = ModelIO.generate_model_tag(
            model, architecture
        )

        if save_split_params:
            # state_dictを3つのコンポーネントに分割
            full_state_dict = model.state_dict()
            (
                backbone_dict,
                policy_head_dict,
                value_head_dict,
                _reachable_head_dict,
                _legal_moves_head_dict,
            ) = ModelIO.split_state_dict(full_state_dict)

            # 3つの別ファイルに保存
            backbone_path = (
                dir
                / f"model_{id}_{model_tag}_{epoch}_backbone.pt"
            )
            policy_head_path = (
                dir
                / f"model_{id}_{model_tag}_{epoch}_policy_head.pt"
            )
            value_head_path = (
                dir
                / f"model_{id}_{model_tag}_{epoch}_value_head.pt"
            )

            logger.info(
                f"Saving model components (tag: {model_tag}):\n"
                f"  Backbone: {backbone_path}\n"
                f"  Policy Head: {policy_head_path}\n"
                f"  Value Head: {value_head_path}"
            )

            torch.save(backbone_dict, backbone_path)
            torch.save(policy_head_dict, policy_head_path)
            torch.save(value_head_dict, value_head_path)

            # クラウドストレージに3つのファイルをアップロード
            if cloud_storage is not None:
                for component_path in [
                    backbone_path,
                    policy_head_path,
                    value_head_path,
                ]:
                    logger.info(
                        f"Uploading model component to cloud storage ({component_path})"
                    )
                    cloud_storage.upload_from_local(
                        local_path=component_path,
                        cloud_path=str(component_path),
                    )
        else:
            logger.info(
                "Split parameter files not saved. "
                "Use --save-split-params to enable."
            )
        # AMPのような高速化をしたいので一部FP16にする
        # TensorRTに変換するときはONNXのFP32を利用してBuilderFlag.FP16を指定する

        # torch.onnx.export (統合モデルとしてエクスポート)
        # TorchScriptエクスポーターを使用（PyTorch 2.10でデフォルト変更のため）
        onnx_model_path = (
            dir / f"model_{id}_{model_tag}_{epoch}.onnx"
        )
        logger.info(f"Saving model to {onnx_model_path}")
        dummy_data = create_empty_preprocessing_array(1)
        dummy_board = (
            torch.from_numpy(
                np.asarray(
                    dummy_data[0]["boardIdPositions"],
                    dtype=np.uint8,
                ).astype(np.int32)
            )
            .unsqueeze(0)
            .to(device)
        )
        dummy_hand = (
            torch.from_numpy(
                np.asarray(
                    dummy_data[0]["piecesInHand"],
                    dtype=np.uint8,
                ).astype(np.float32)
            )
            .unsqueeze(0)
            .to(device)
        )
        torch.onnx.export(
            model=model,
            args=((dummy_board, dummy_hand),),
            f=onnx_model_path,
            export_params=True,
            input_names=["board", "hand"],
            output_names=["policy", "value"],
            opset_version=_export_opset(),
            dynamic_axes={
                "board": {0: "batch_size"},
                "hand": {0: "batch_size"},
                "policy": {0: "batch_size"},
                "value": {0: "batch_size"},
            },
            dynamo=False,
        )

        # ONNX最適化
        onnx_model = onnx.load(f=onnx_model_path)
        onnx_model = onnx.shape_inference.infer_shapes(
            onnx_model
        )
        onnx_model_simp = onnxslim.slim(onnx_model)
        onnx.save(onnx_model_simp, onnx_model_path)
        _assert_onnx_loadable(onnx_model_path)

        # ONNX FP32の検証
        if verify_export:
            from maou.app.learning.onnx_verifier import (
                ONNXExportVerifier,
            )

            logger.info("Verifying ONNX FP32 export...")

            # グラフ構造の検証
            graph_report = (
                ONNXExportVerifier.verify_onnx_graph_structure(
                    onnx_model_path=onnx_model_path
                )
            )
            logger.info(graph_report.summary())

            if not graph_report.success:
                logger.warning(
                    f"ONNX graph structure verification failed: {graph_report.summary()}"
                )

            # 機能的等価性の検証
            func_report = ONNXExportVerifier.verify_onnx_functional_equivalence(
                pytorch_model=model,
                onnx_model_path=onnx_model_path,
                device=device,
                num_test_samples=10,
                fp16=False,
            )
            logger.info(func_report.summary())

            if not func_report.success:
                logger.warning(
                    f"ONNX FP32 functional equivalence check failed: {func_report.summary()}"
                )

        if cloud_storage is not None:
            logger.info(
                f"Uploading model to cloud storage ({onnx_model_path})"
            )
            cloud_storage.upload_from_local(
                local_path=onnx_model_path,
                cloud_path=str(onnx_model_path),
            )

        # ONNX FP16バージョン作成
        onnx_model_fp16_path = (
            dir / f"model_{id}_{model_tag}_{epoch}_fp16.onnx"
        )
        logger.info(f"Saving model to {onnx_model_fp16_path}")
        onnx_model_fp16 = float16.convert_float_to_float16(
            model=onnx_model_simp,
            keep_io_types=True,
            op_block_list=[
                "Gemm",
                "GlobalAveragePool",
                "Flatten",
            ],  # FP16にしたくない演算 (出力層とか)
        )
        removed = _dedupe_identical_nodes(onnx_model_fp16)
        if removed:
            logger.info(
                f"Removed {removed} duplicate node(s) emitted by "
                "the FP16 converter"
            )
        onnx.save(onnx_model_fp16, onnx_model_fp16_path)
        _assert_onnx_loadable(onnx_model_fp16_path)

        # ONNX FP16の検証
        if verify_export:
            from maou.app.learning.onnx_verifier import (
                ONNXExportVerifier,
            )

            logger.info("Verifying ONNX FP16 export...")

            # 機能的等価性の検証（FP16用の緩い許容誤差）
            func_report_fp16 = ONNXExportVerifier.verify_onnx_functional_equivalence(
                pytorch_model=model,
                onnx_model_path=onnx_model_fp16_path,
                device=device,
                num_test_samples=10,
                fp16=True,
            )
            logger.info(func_report_fp16.summary())

            if not func_report_fp16.success:
                logger.warning(
                    f"ONNX FP16 functional equivalence check failed: {func_report_fp16.summary()}"
                )

        if cloud_storage is not None:
            logger.info(
                f"Uploading model to cloud storage ({onnx_model_fp16_path})"
            )
            cloud_storage.upload_from_local(
                local_path=onnx_model_fp16_path,
                cloud_path=str(onnx_model_fp16_path),
            )
