from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import click

from maou.infra.console import common
from maou.interface import learn
from maou.interface.learn import (
    AdaptiveBatchConfig,
    EarlyStoppingMetric,
    PolicyTargetMode,
    StageDataConfig,
)

if TYPE_CHECKING:
    from maou.infra.console.common import GCS as GCSType
    from maou.infra.console.common import S3 as S3Type
    from maou.infra.console.common import (
        FileDataSource as FileDataSourceType,
    )
    from maou.infra.console.common import (
        FileSystem as FileSystemType,
    )
else:
    FileDataSourceType = Any
    FileSystemType = Any
    GCSType = Any
    S3Type = Any

app_logger = common.app_logger
FileDataSource = common.FileDataSource
FileSystem = common.FileSystem
HAS_GCS = common.HAS_GCS
HAS_AWS = common.HAS_AWS
GCS: GCSType | None = getattr(common, "GCS", None)
S3: S3Type | None = getattr(common, "S3", None)


def _build_adaptive_batch_config(
    *,
    adaptive_batch: bool,
    min_steps: int,
    max_steps: int,
    interval: int,
    smoothing: float,
    measurement_interval: int,
) -> AdaptiveBatchConfig | None:
    """CLI引数から AdaptiveBatchConfig を構築する．"""
    if not adaptive_batch:
        return None
    if min_steps > max_steps:
        raise click.BadParameter(
            f"--adaptive-batch-min-steps ({min_steps}) must be "
            f"<= --adaptive-batch-max-steps ({max_steps})"
        )
    return AdaptiveBatchConfig(
        min_accumulation_steps=min_steps,
        max_accumulation_steps=max_steps,
        adjustment_interval=interval,
        smoothing_factor=smoothing,
        measurement_interval=measurement_interval,
    )


@click.command("learn-model")
@click.option(
    "--gpu",
    type=str,
    help="PyTorch device (e.g., 'cuda:0' or 'cpu').",
    required=False,
)
@click.option(
    "--model-architecture",
    type=click.Choice(
        list(learn.SUPPORTED_MODEL_ARCHITECTURES),
        case_sensitive=False,
    ),
    help=(
        "Backbone architecture to use. Supported values: "
        + ", ".join(learn.SUPPORTED_MODEL_ARCHITECTURES)
    ),
    required=False,
    default="resnet",
    show_default=True,
)
@click.option(
    "--vit-embed-dim",
    type=int,
    default=None,
    help="ViT: embedding dimension (default: 512).",
)
@click.option(
    "--vit-num-layers",
    type=int,
    default=None,
    help="ViT: number of encoder layers (default: 6).",
)
@click.option(
    "--vit-num-heads",
    type=int,
    default=None,
    help="ViT: number of attention heads (default: 8).",
)
@click.option(
    "--vit-mlp-ratio",
    type=float,
    default=None,
    help="ViT: MLP hidden dimension ratio (default: 4.0).",
)
@click.option(
    "--vit-dropout",
    type=float,
    default=None,
    help="ViT: dropout rate (default: 0.1).",
)
@click.option(
    "--gradient-checkpointing",
    is_flag=True,
    default=False,
    help="Enable gradient checkpointing to reduce activation memory. Recommended for large batch sizes with ViT.",
)
@click.option(
    "--compilation",
    type=bool,
    help="Enable PyTorch compilation.",
    required=False,
    default=False,
)
@click.option(
    "--detect-anomaly",
    type=bool,
    is_flag=True,
    help="Enable torch.autograd anomaly detection (default: disabled).",
    required=False,
    default=False,
)
@click.option(
    "--test-ratio",
    type=float,
    help="Test set ratio.",
    required=False,
)
@click.option(
    "--epoch",
    type=int,
    help="Number of training epochs.",
    required=False,
)
@click.option(
    "--batch-size",
    type=int,
    help=(
        "Training batch size."
        " Recommended by GPU memory: 512 (8GB), 1024 (16GB),"
        " 2048 (24GB), 4096 (40-80GB)."
        " Use --gradient-accumulation-steps to simulate larger batches."
    ),
    required=False,
)
@click.option(
    "--gradient-accumulation-steps",
    type=click.IntRange(min=1),
    help=(
        "Number of gradient accumulation steps."
        " Effective batch size = batch_size × gradient_accumulation_steps."
        " Consider scaling learning rate proportionally"
        " (linear scaling rule) when using large accumulation steps."
        " Ignored when --adaptive-batch is enabled."
    ),
    required=False,
    default=1,
    show_default=True,
)
@click.option(
    "--adaptive-batch",
    is_flag=True,
    default=False,
    help=(
        "Enable adaptive batch size based on Gradient Noise Scale (GNS)."
        " Dynamically adjusts gradient accumulation steps during training."
        " Requires accumulation_steps >= 2 for GNS estimation."
        " Only applies to Stage 3 (policy+value) training;"
        " Stage 1/2 use fixed accumulation steps."
    ),
)
@click.option(
    "--adaptive-batch-min-steps",
    type=click.IntRange(min=2),
    default=2,
    show_default=True,
    help="Minimum gradient accumulation steps for adaptive batch.",
)
@click.option(
    "--adaptive-batch-max-steps",
    type=click.IntRange(min=2),
    default=8,
    show_default=True,
    help="Maximum gradient accumulation steps for adaptive batch. Power of 2 recommended.",
)
@click.option(
    "--adaptive-batch-interval",
    type=click.IntRange(min=1),
    default=50,
    show_default=True,
    help="Optimizer steps between adaptive batch adjustments.",
)
@click.option(
    "--adaptive-batch-smoothing",
    type=click.FloatRange(min=0.01, max=1.0),
    default=0.1,
    show_default=True,
    help="EMA smoothing factor for GNS estimates (0=smooth, 1=reactive).",
)
@click.option(
    "--adaptive-batch-measurement-interval",
    type=click.IntRange(min=1),
    default=5,
    show_default=True,
    help=(
        "Optimizer steps between GNS measurements."
        " Higher values reduce memory overhead (gradient snapshot)"
        " and host-device syncs."
        " Recommended: 5-10 for large models (100M+ params)."
    ),
)
@click.option(
    "--dataloader-workers",
    type=int,
    help="Number of DataLoader workers.",
    required=False,
)
@click.option(
    "--pin-memory",
    type=bool,
    is_flag=True,
    help="Enable pinned memory for faster GPU transfers.",
    required=False,
)
@click.option(
    "--prefetch-factor",
    type=int,
    help="Number of batches loaded in advance by each worker (default: 4).",
    required=False,
)
@click.option(
    "--policy-loss-ratio",
    type=float,
    help="Policy loss weight.",
    required=False,
    default=1.0,
)
@click.option(
    "--value-loss-ratio",
    type=float,
    help="Value loss weight.",
    required=False,
    default=1.0,
)
@click.option(
    "--learning-ratio",
    type=float,
    help="Learning rate.",
    required=False,
    default=0.01,
)
@click.option(
    "--lr-scheduler",
    type=click.Choice(
        list(learn.SUPPORTED_LR_SCHEDULERS.values()),
        case_sensitive=False,
    ),
    help="Learning rate scheduler to apply.",
    required=False,
    default=learn.SUPPORTED_LR_SCHEDULERS[
        "warmup_cosine_decay"
    ],
    show_default=True,
)
@click.option(
    "--momentum",
    type=float,
    help="Optimizer momentum.",
    required=False,
)
@click.option(
    "--optimizer",
    type=click.Choice(["adamw", "sgd"], case_sensitive=False),
    help="Optimizer to use (default: adamw).",
    required=False,
    default="adamw",
    show_default=True,
)
@click.option(
    "--optimizer-beta1",
    type=float,
    help="AdamW beta1 parameter.",
    required=False,
    default=0.9,
    show_default=True,
)
@click.option(
    "--optimizer-beta2",
    type=float,
    help="AdamW beta2 parameter.",
    required=False,
    default=0.999,
    show_default=True,
)
@click.option(
    "--optimizer-eps",
    type=float,
    help="AdamW epsilon parameter.",
    required=False,
    default=1e-8,
    show_default=True,
)
@click.option(
    "--resume-backbone-from",
    type=click.Path(exists=True, path_type=Path),
    help="Backbone parameter file to resume training.",
    required=False,
)
@click.option(
    "--resume-training-from",
    type=click.Path(
        exists=True, dir_okay=False, path_type=Path
    ),
    help="Stage 3 training state file (training_state.pt in "
    "--model-dir, overwritten at the end of every epoch). Resumes "
    "from the next epoch with the saved model, optimizer, LR "
    "scheduler and early-stopping state. Requires --stage 3 and "
    "the same training settings.",
    required=False,
)
@click.option(
    "--save-split-params",
    is_flag=True,
    default=False,
    help="Save backbone and head parameters as separate files "
    "(for mix-and-match loading via --resume-backbone-from etc.).",
)
@click.option(
    "--freeze-backbone",
    is_flag=True,
    default=False,
    help="Freeze backbone parameters (embedding, backbone, pool, hand projection).",
)
@click.option(
    "--trainable-layers",
    type=int,
    default=None,
    help=(
        "Number of trailing backbone layer groups to keep trainable. "
        "0 = freeze all backbone layers. "
        "Unset = no freezing (all layers trainable)."
    ),
)
@click.option(
    "--stage",
    type=click.Choice(
        ["1", "2", "3", "all"], case_sensitive=False
    ),
    default="3",
    help="Training stage: 1=Reachable Squares, 2=Legal Moves, 3=Policy+Value, all=Sequential",
    show_default=True,
)
@click.option(
    "--stage1-data-path",
    type=click.Path(exists=True, path_type=Path),
    help="File or directory path for Stage 1 (reachable squares) training data.",
    required=False,
)
@click.option(
    "--stage2-data-path",
    type=click.Path(exists=True, path_type=Path),
    help="File or directory path for Stage 2 (legal moves) training data.",
    required=False,
)
@click.option(
    "--stage3-data-path",
    type=click.Path(exists=True, path_type=Path),
    help="File or directory path for Stage 3 (policy+value) training data.",
    required=False,
)
@click.option(
    "--stage3-validation-data-path",
    type=click.Path(exists=True, path_type=Path),
    help="Separate validation data for Stage 3. When given, --stage3-data-path "
    "is used entirely for training and --test-ratio is ignored. Use this to "
    "hold out whole games: split the kifu (or HCPE) into two sets first, run "
    "pre-process on each, then point this at the validation output. The "
    "default chunk-file split mixes positions of the same game into both "
    "sides, which makes the validation loss optimistic.",
    required=False,
)
@click.option(
    "--early-stopping-patience",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Stop training after this many consecutive epochs without a new best "
    "monitored metric. 0 disables early stopping (runs all --epoch epochs).",
)
@click.option(
    "--early-stopping-metric",
    type=click.Choice(["total", "value", "policy"]),
    default="value",
    show_default=True,
    help="Validation metric that early stopping and checkpoint saving track. "
    "'total' is the combined loss, 'value' the Brier score and 'policy' the "
    "cross entropy. The two heads overfit at different speeds, so the "
    "combined minimum matches neither head's own minimum -- and 'total' is "
    "dominated by policy, so it lands well past the value head's own best.",
)
@click.option(
    "--stage1-threshold",
    type=float,
    default=0.99,
    help="Accuracy threshold for Stage 1 (default: 0.99 = 99%%).",
    show_default=True,
)
@click.option(
    "--stage2-threshold",
    type=float,
    default=0.85,
    help="F1 threshold for Stage 2 (default: 0.85 = 85%%).",
    show_default=True,
)
@click.option(
    "--stage1-max-epochs",
    type=int,
    default=10,
    help="Maximum epochs for Stage 1.",
    show_default=True,
)
@click.option(
    "--stage2-max-epochs",
    type=int,
    default=10,
    help="Maximum epochs for Stage 2.",
    show_default=True,
)
@click.option(
    "--stage1-batch-size",
    type=int,
    default=None,
    help="Batch size for Stage 1 (default: inherits --batch-size).",
    required=False,
)
@click.option(
    "--stage2-batch-size",
    type=int,
    default=None,
    help="Batch size for Stage 2 (default: inherits --batch-size).",
    required=False,
)
@click.option(
    "--stage3-batch-size",
    type=int,
    default=None,
    help=(
        "Batch size for Stage 3 (default: inherits --batch-size)."
        " Lower this if Stage 3 DataLoader workers are OOM-killed."
    ),
    required=False,
)
@click.option(
    "--stage1-learning-rate",
    type=float,
    default=None,
    help="Learning rate for Stage 1 (default: inherits --learning-ratio).",
    required=False,
)
@click.option(
    "--stage2-learning-rate",
    type=float,
    default=None,
    help="Learning rate for Stage 2 (default: inherits --learning-ratio).",
    required=False,
)
@click.option(
    "--stage12-lr-scheduler",
    type=click.Choice(
        ["auto", "none"]
        + list(learn.SUPPORTED_LR_SCHEDULERS.values()),
        case_sensitive=False,
    ),
    help=(
        "Learning rate scheduler for Stage 1/2."
        " 'auto' enables Warmup+CosineDecay when batch_size > 256."
        " 'none' disables the scheduler (fixed LR)."
    ),
    required=False,
    default="auto",
    show_default=True,
)
@click.option(
    "--stage12-compilation/--no-stage12-compilation",
    default=False,
    help=(
        "Enable torch.compile for Stage 1/2 backbone model."
        " Provides 10-30%% speedup on A100."
    ),
    show_default=True,
)
@click.option(
    "--stage1-pos-weight",
    type=float,
    default=1.0,
    show_default=True,
    help="Positive class weight for Stage 1 loss.",
)
@click.option(
    "--stage2-pos-weight",
    type=float,
    default=1.0,
    show_default=True,
    help="Positive class weight for Stage 2 BCE loss. Usually 1.0 when ASL is enabled.",
)
@click.option(
    "--stage2-gamma-pos",
    type=float,
    default=0.0,
    show_default=True,
    help=(
        "ASL positive focusing parameter for Stage 2."
        " 0.0 = no down-weighting of positive loss (recommended)."
    ),
)
@click.option(
    "--stage2-gamma-neg",
    type=float,
    default=0.0,
    show_default=True,
    help=(
        "ASL negative focusing parameter for Stage 2."
        " 0.0 = standard BCE, 2.0 = recommended for imbalanced data."
    ),
)
@click.option(
    "--stage2-clip",
    type=float,
    default=0.0,
    show_default=True,
    help=(
        "ASL negative probability clipping margin for Stage 2."
        " 0.0 = disabled, 0.02 = recommended."
    ),
)
@click.option(
    "--stage2-hidden-dim",
    type=int,
    default=None,
    show_default=True,
    help="Hidden layer dimension for Stage 2 head. None = single linear layer.",
)
@click.option(
    "--stage2-head-dropout",
    type=float,
    default=0.0,
    show_default=True,
    help="Dropout rate for Stage 2 head (requires --stage2-hidden-dim).",
)
@click.option(
    "--stage2-test-ratio",
    type=float,
    default=0.0,
    show_default=True,
    help="Validation split ratio for Stage 2 (0.0 = no split, e.g. 0.1 = 10%% validation).",
)
@click.option(
    "--no-streaming",
    is_flag=True,
    default=False,
    help="Disable streaming mode for file input (use map-style dataset instead).",
)
@click.option(
    "--policy-target-mode",
    type=click.Choice(
        [m.value for m in PolicyTargetMode],
        case_sensitive=False,
    ),
    default=PolicyTargetMode.WIN_RATE.value,
    show_default=True,
    help="Policy教師信号モード．move-label=棋譜頻度，win-rate=勝率正規化，weighted=頻度×勝率．",
)
@click.option(
    "--log-dir",
    type=click.Path(path_type=Path),
    help="Log directory for SummaryWriter.",
    required=False,
)
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    help="Model output directory.",
    required=False,
)
@click.option(
    "--output-gcs",
    type=bool,
    is_flag=True,
    help="Upload output to Google Cloud Storage.",
    required=False,
)
@click.option(
    "--gcs-bucket-name",
    help="GCS bucket name.",
    type=str,
    required=False,
)
@click.option(
    "--gcs-base-path",
    help="Base path in GCS bucket.",
    type=str,
    required=False,
)
@click.option(
    "--output-s3",
    type=bool,
    is_flag=True,
    help="Upload output to AWS S3.",
    required=False,
)
@click.option(
    "--s3-bucket-name",
    help="S3 bucket name.",
    type=str,
    required=False,
)
@click.option(
    "--s3-base-path",
    help="Base path in S3 bucket.",
    type=str,
    required=False,
)
@common.handle_exception
def learn_model(
    gpu: str | None,
    model_architecture: str,
    vit_embed_dim: int | None,
    vit_num_layers: int | None,
    vit_num_heads: int | None,
    vit_mlp_ratio: float | None,
    vit_dropout: float | None,
    gradient_checkpointing: bool,
    compilation: bool,
    detect_anomaly: bool,
    test_ratio: float | None,
    epoch: int | None,
    batch_size: int | None,
    gradient_accumulation_steps: int,
    adaptive_batch: bool,
    adaptive_batch_min_steps: int,
    adaptive_batch_max_steps: int,
    adaptive_batch_interval: int,
    adaptive_batch_smoothing: float,
    adaptive_batch_measurement_interval: int,
    dataloader_workers: int | None,
    pin_memory: bool | None,
    prefetch_factor: int | None,
    policy_loss_ratio: float | None,
    value_loss_ratio: float | None,
    learning_ratio: float | None,
    lr_scheduler: str,
    momentum: float | None,
    optimizer: str,
    optimizer_beta1: float,
    optimizer_beta2: float,
    optimizer_eps: float,
    resume_backbone_from: Path | None,
    resume_training_from: Path | None,
    save_split_params: bool,
    freeze_backbone: bool,
    trainable_layers: int | None,
    stage: str,
    stage1_data_path: Path | None,
    stage2_data_path: Path | None,
    stage3_data_path: Path | None,
    stage3_validation_data_path: Path | None,
    early_stopping_patience: int,
    early_stopping_metric: str,
    stage1_threshold: float,
    stage2_threshold: float,
    stage1_max_epochs: int,
    stage2_max_epochs: int,
    stage1_batch_size: int | None,
    stage2_batch_size: int | None,
    stage3_batch_size: int | None,
    stage1_learning_rate: float | None,
    stage2_learning_rate: float | None,
    stage12_lr_scheduler: str | None,
    stage12_compilation: bool,
    stage1_pos_weight: float,
    stage2_pos_weight: float,
    stage2_gamma_pos: float,
    stage2_gamma_neg: float,
    stage2_clip: float,
    stage2_hidden_dim: int | None,
    stage2_head_dropout: float,
    stage2_test_ratio: float,
    no_streaming: bool,
    policy_target_mode: str,
    log_dir: Path | None,
    model_dir: Path | None,
    output_gcs: bool | None,
    gcs_bucket_name: str | None,
    gcs_base_path: str | None,
    output_s3: bool | None,
    s3_bucket_name: str | None,
    s3_base_path: str | None,
) -> None:
    # Check for mixing cloud providers for output
    if output_gcs and output_s3:
        error_msg = (
            "Cannot use both GCS and S3 as cloud storage simultaneously. "
            "Please choose only one cloud provider for output."
        )
        app_logger.error(error_msg)
        raise ValueError(error_msg)

    # Initialize cloud storage
    cloud_storage = None
    if (
        output_gcs
        and gcs_bucket_name is not None
        and gcs_base_path is not None
    ):
        if HAS_GCS and GCS is not None:
            try:
                cloud_storage = GCS(
                    bucket_name=gcs_bucket_name,
                    base_path=gcs_base_path,
                )
            except Exception as e:
                app_logger.error(
                    f"Failed to initialize GCS: {e}"
                )
        else:
            app_logger.warning(
                "GCS output requested but required packages are not installed. "
                "Install with 'uv sync --extra gcp'"
            )
    elif (
        output_s3
        and s3_bucket_name is not None
        and s3_base_path is not None
    ):
        if HAS_AWS and S3 is not None:
            try:
                cloud_storage = S3(
                    bucket_name=s3_bucket_name,
                    base_path=s3_base_path,
                )
            except Exception as e:
                app_logger.error(
                    f"Failed to initialize S3: {e}"
                )
        else:
            app_logger.warning(
                "S3 output requested but required packages are not installed. "
                "Install with 'uv sync --extra aws'"
            )

    architecture_key = model_architecture.lower()

    # Build architecture_config from ViT-specific options
    architecture_config: dict[str, Any] | None = None
    if architecture_key == "vit":
        vit_overrides: dict[str, Any] = {}
        if vit_embed_dim is not None:
            vit_overrides["embed_dim"] = vit_embed_dim
        if vit_num_layers is not None:
            vit_overrides["num_layers"] = vit_num_layers
        if vit_num_heads is not None:
            vit_overrides["num_heads"] = vit_num_heads
        if vit_mlp_ratio is not None:
            vit_overrides["mlp_ratio"] = vit_mlp_ratio
        if vit_dropout is not None:
            vit_overrides["dropout"] = vit_dropout
        if gradient_checkpointing:
            vit_overrides["gradient_checkpointing"] = True
        if vit_overrides:
            architecture_config = vit_overrides

    # Route to multi-stage training
    app_logger.info(
        f"Multi-stage training requested: stage={stage}"
    )

    # 遅延初期化用のStageDataConfigを生成(この時点ではI/O/メモリ消費なし)
    stage1_data_config: StageDataConfig | None = None
    stage2_data_config: StageDataConfig | None = None
    stage3_data_config: StageDataConfig | None = None

    # Streaming source variables for multi-stage
    use_multi_streaming = False
    s1_streaming_source = None
    s2_streaming_source = None
    s3_streaming_train_source = None
    s3_streaming_val_source = None

    if stage1_data_path is not None:
        _s1_paths = FileSystem.collect_files(stage1_data_path)
        stage1_data_config = StageDataConfig(
            create_datasource=lambda _paths=_s1_paths: (
                FileDataSource.FileDataSourceSpliter(
                    file_paths=_paths,
                    array_type="stage1",
                    bit_pack=False,
                )
            ),
            array_type="stage1",
        )
        if not no_streaming:
            from maou.infra.file_system.streaming_file_source import (
                StreamingFileSource,
            )

            s1_streaming_source = StreamingFileSource(
                file_paths=_s1_paths,
                array_type="stage1",
            )
            use_multi_streaming = True

    if stage2_data_path is not None:
        _s2_paths = FileSystem.collect_files(stage2_data_path)
        stage2_data_config = StageDataConfig(
            create_datasource=lambda _paths=_s2_paths: (
                FileDataSource.FileDataSourceSpliter(
                    file_paths=_paths,
                    array_type="stage2",
                    bit_pack=False,
                )
            ),
            array_type="stage2",
        )
        if not no_streaming:
            from maou.infra.file_system.streaming_file_source import (
                StreamingFileSource,
            )

            s2_streaming_source = StreamingFileSource(
                file_paths=_s2_paths,
                array_type="stage2",
            )
            use_multi_streaming = True

    if stage3_data_path is not None:
        _s3_paths = FileSystem.collect_files(stage3_data_path)
        _s3_at = "preprocessing"
        _s3_bp = False
        stage3_data_config = StageDataConfig(
            create_datasource=lambda _p=_s3_paths, _a=_s3_at, _b=_s3_bp: (
                FileDataSource.FileDataSourceSpliter(
                    file_paths=_p,
                    array_type=_a,
                    bit_pack=_b,
                )
            ),
            array_type=_s3_at,
        )
        if not no_streaming and (
            len(_s3_paths) >= 2
            or stage3_validation_data_path is not None
        ):
            import random

            from maou.infra.file_system.streaming_file_source import (
                StreamingFileSource,
            )

            if stage3_validation_data_path is not None:
                # 別ディレクトリを検証集合にする．対局単位で分けた
                # データを渡せば，同一対局の局面が train と val の
                # 両方に入る問題 (val loss が楽観的になる) を避けられる．
                _val_paths = FileSystem.collect_files(
                    stage3_validation_data_path
                )
                if not _val_paths:
                    raise ValueError(
                        "--stage3-validation-data-path contains no files: "
                        f"{stage3_validation_data_path}"
                    )
                app_logger.info(
                    f"Stage 3: using {len(_val_paths)} separate validation "
                    f"file(s); --test-ratio is ignored"
                )
                train_paths = list(_s3_paths)
                val_paths = _val_paths
            else:
                rng = random.Random(42)
                shuffled = list(_s3_paths)
                rng.shuffle(shuffled)
                effective_ratio = (
                    test_ratio
                    if test_ratio is not None
                    else learn.DEFAULT_TEST_RATIO
                )
                n_val = max(
                    1, int(len(shuffled) * effective_ratio)
                )
                n_train = len(shuffled) - n_val
                if n_train < 1:
                    n_train = 1
                    n_val = len(shuffled) - 1
                train_paths = shuffled[:n_train]
                val_paths = shuffled[n_train:]
            s3_streaming_train_source = StreamingFileSource(
                file_paths=train_paths,
                array_type=_s3_at,
            )
            s3_streaming_val_source = StreamingFileSource(
                file_paths=val_paths,
                array_type=_s3_at,
            )
            use_multi_streaming = True
        elif not no_streaming:
            app_logger.info(
                "Stage 3: Single file detected; falling back to map-style dataset."
            )

    if use_multi_streaming:
        app_logger.info(
            "Using streaming mode for multi-stage training."
        )

    click.echo(
        learn.learn_multi_stage(
            stage=stage,
            stage1_data_config=stage1_data_config,
            stage2_data_config=stage2_data_config,
            stage3_data_config=stage3_data_config,
            stage1_threshold=stage1_threshold,
            stage2_threshold=stage2_threshold,
            stage1_max_epochs=stage1_max_epochs,
            stage2_max_epochs=stage2_max_epochs,
            gpu=gpu,
            model_architecture=architecture_key,
            batch_size=batch_size or 4096,
            stage1_batch_size=stage1_batch_size,
            stage2_batch_size=stage2_batch_size,
            stage3_batch_size=stage3_batch_size,
            stage1_learning_rate=stage1_learning_rate,
            stage2_learning_rate=stage2_learning_rate,
            stage12_lr_scheduler=stage12_lr_scheduler,
            stage12_compilation=stage12_compilation,
            stage1_pos_weight=stage1_pos_weight,
            stage2_pos_weight=stage2_pos_weight,
            stage2_gamma_pos=stage2_gamma_pos,
            stage2_gamma_neg=stage2_gamma_neg,
            stage2_clip=stage2_clip,
            stage2_head_hidden_dim=stage2_hidden_dim,
            stage2_head_dropout=stage2_head_dropout,
            stage2_test_ratio=stage2_test_ratio,
            learning_rate=learning_ratio or 0.001,
            model_dir=model_dir,
            resume_backbone_from=resume_backbone_from,
            compilation=compilation,
            detect_anomaly=detect_anomaly,
            test_ratio=test_ratio,
            epoch=epoch,
            early_stopping_patience=early_stopping_patience,
            early_stopping_metric=cast(
                EarlyStoppingMetric, early_stopping_metric
            ),
            dataloader_workers=dataloader_workers,
            pin_memory=pin_memory,
            prefetch_factor=prefetch_factor,
            policy_loss_ratio=policy_loss_ratio,
            value_loss_ratio=value_loss_ratio,
            lr_scheduler=lr_scheduler,
            momentum=momentum,
            optimizer_name=optimizer,
            optimizer_beta1=optimizer_beta1,
            optimizer_beta2=optimizer_beta2,
            optimizer_eps=optimizer_eps,
            freeze_backbone=freeze_backbone,
            trainable_layers=trainable_layers,
            log_dir=log_dir,
            cloud_storage=cloud_storage,
            architecture_config=architecture_config,
            streaming=use_multi_streaming,
            stage1_streaming_source=s1_streaming_source,
            stage2_streaming_source=s2_streaming_source,
            stage3_streaming_train_source=s3_streaming_train_source,
            stage3_streaming_val_source=s3_streaming_val_source,
            save_split_params=save_split_params,
            policy_target_mode=PolicyTargetMode(
                policy_target_mode
            ),
            gradient_accumulation_steps=gradient_accumulation_steps,
            adaptive_batch_config=_build_adaptive_batch_config(
                adaptive_batch=adaptive_batch,
                min_steps=adaptive_batch_min_steps,
                max_steps=adaptive_batch_max_steps,
                interval=adaptive_batch_interval,
                smoothing=adaptive_batch_smoothing,
                measurement_interval=adaptive_batch_measurement_interval,
            ),
            resume_training_from=resume_training_from,
        )
    )
