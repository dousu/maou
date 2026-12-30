import abc
import fnmatch
import json
import logging
from collections.abc import MutableMapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import torch
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import (
    SummaryWriter,  # type: ignore
)
from torchinfo import summary

from maou.app.learning.adaptive_batch import (
    AdaptiveBatchConfig,
    AdaptiveBatchController,
)
from maou.app.learning.callbacks import (
    AdaptiveBatchCallback,
    LoggingCallback,
    LRSchedulerStepCallback,
    Stage3LossCallback,
    ValidationCallback,
    ValidationMetrics,
)
from maou.app.learning.compilation import (
    compile_module,
    warmup_compiled_model,
)
from maou.app.learning.dataset import DataSource
from maou.app.learning.gradient_noise_scale import (
    GradientNoiseScaleEstimator,
)
from maou.app.learning.model_io import ModelIO
from maou.app.learning.network import (
    BackboneArchitecture,
    Network,
)
from maou.app.learning.policy_targets import PolicyTargetMode
from maou.app.learning.setup import (
    DataLoaderFactory,
    DeviceConfig,
    DeviceSetup,
    LossOptimizerFactory,
    ModelComponents,
    ModelFactory,
    SchedulerFactory,
    TrainingSetup,
)
from maou.app.learning.streaming_dataset import (
    StreamingDataSource,
    StreamingKifDataset,
)
from maou.app.learning.training_loop import TrainingLoop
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
from maou.domain.cloud_storage import CloudStorage

try:
    from torch.optim.lr_scheduler import LRScheduler
except (
    ImportError
):  # pragma: no cover - PyTorch < 2.0 compatibility
    from torch.optim.lr_scheduler import (
        _LRScheduler as LRScheduler,  # type: ignore
    )


class LearningDataSource(DataSource):
    class DataSourceSpliter(metaclass=abc.ABCMeta):
        @abc.abstractmethod
        def train_test_split(
            self, test_ratio: float
        ) -> tuple[DataSource, DataSource]:
            pass


EarlyStoppingMetric = Literal["total", "value", "policy"]
"""early stopping とチェックポイント保存が監視する検証指標．

既定は ``value``．``total`` は policy と value を足した検証損失．

2 つの head は**過学習の速さが違う**ため，合算値の最小点はどちらの head の
最小点とも一致しない．value 教師は 1 対局につき 1 つの勝敗ビットを全局面へ
複製したものなので「どの対局か」を思い出せば当たり，先に過学習へ向かう．
policy 教師は局面ごとに異なるラベルを持つのでその近道が効かない．

較正 (ECE) を見ているときは ``value``，指し手予測を見ているときは
``policy`` を選ぶと，合算値が黙って行う折衷を避けられる．

``total`` を既定から外したのは，**合算損失が policy に支配される**ため．
実測 (vit-19.8m / 38.5M 行) では検証 total 2.5680 のうち policy CE が
2.0609 (約 8 割) を占め，policy は単調改善を続けるので合算の最小点は
value の最小点より 7 epoch 後ろへずれた．その 2 点を held-out 較正で
測ると ECE 0.0285 (value の底) 対 0.0513 (合算の底) で，**監視指標の
取り違えによる差のほうが，教師信号そのものを変えて得られた差より
大きかった**．
"""


def should_stop_early(
    epochs_without_improvement: int, patience: int
) -> bool:
    """Early stopping の停止判定．

    Args:
        epochs_without_improvement: 検証損失がベストを更新しなかった連続エポック数．
        patience: 許容する連続未更新エポック数．0 以下で無効．

    Returns:
        学習を打ち切るべきなら True．
    """
    return (
        patience > 0 and epochs_without_improvement >= patience
    )


def monitored_value(
    metric: EarlyStoppingMetric,
    avg_vloss: float,
    metrics: ValidationMetrics,
) -> float:
    """監視対象の検証指標を 1 つの数値として返す．

    いずれも**小さいほど良い**向きに揃えてあるので，呼び出し側は
    値の比較だけで改善を判定できる．

    Args:
        metric: 監視する指標．
        avg_vloss: 検証損失 (policy + value の合算)．
        metrics: エポック終了時の検証メトリクス．

    Returns:
        監視値．``total`` なら ``avg_vloss``，``value`` なら Brier score，
        ``policy`` なら交差エントロピー．
    """
    if metric == "value":
        return metrics.value_brier_score
    if metric == "policy":
        return metrics.policy_cross_entropy
    return avg_vloss


class Learning:
    """Learning.
    機械学習のトレーニングを行うユースケースを表現する．
    損失関数の設計では，
    レーティングにより重みづけしたり，
    ラベルノイズに強い損失関数を選ぶといった工夫が必要かも．
    """

    logger: logging.Logger = logging.getLogger(__name__)
    device: torch.device
    model: Network
    _train_model: torch.nn.Module
    scaler: GradScaler | None
    model_architecture: BackboneArchitecture

    @dataclass(kw_only=True, frozen=True)
    class LearningOption:
        datasource: LearningDataSource.DataSourceSpliter | None
        gpu: str | None = None
        model_architecture: BackboneArchitecture = "resnet"
        compilation: bool
        test_ratio: float
        epoch: int
        batch_size: int
        dataloader_workers: int
        pin_memory: bool
        prefetch_factor: int
        policy_loss_ratio: float
        value_loss_ratio: float
        learning_ratio: float
        momentum: float
        optimizer_name: str
        optimizer_beta1: float
        optimizer_beta2: float
        optimizer_eps: float
        detect_anomaly: bool = False
        early_stopping_patience: int = 0
        early_stopping_metric: EarlyStoppingMetric = "value"
        resume_backbone_from: Path | None = None
        resume_policy_head_from: Path | None = None
        resume_value_head_from: Path | None = None
        freeze_backbone: bool = False
        trainable_layers: int | None = None
        start_epoch: int = 0
        log_dir: Path
        model_dir: Path
        lr_scheduler_name: str | None = None
        streaming: bool = False
        streaming_train_source: StreamingDataSource | None = (
            None
        )
        streaming_val_source: StreamingDataSource | None = None
        tensorboard_histogram_frequency: int = 0
        tensorboard_histogram_modules: (
            tuple[str, ...] | None
        ) = None
        save_split_params: bool = False
        policy_target_mode: PolicyTargetMode = (
            PolicyTargetMode.WIN_RATE
        )
        gradient_accumulation_steps: int = 1
        adaptive_batch_config: AdaptiveBatchConfig | None = None
        resume_training_from: Path | None = None

    def __init__(
        self,
        *,
        cloud_storage: CloudStorage | None = None,
    ):
        self.__cloud_storage = cloud_storage
        # _resolve_trainable_layers() の結果を保持するセル．
        # None は「未解決」，1要素タプルは解決済み (中身が None
        # でありうるため素の値では未解決と区別できない)．
        self._trainable_layers_cell: (
            tuple[int | None] | None
        ) = None
        # --resume-training-from で読んだ学習状態 (__train が引き継ぐ)
        self._resume_state: TrainingState | None = None

    def learn(
        self,
        config: LearningOption,
        *,
        architecture_config: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        """機械学習を行う.

        Args:
            config: 学習設定．
            architecture_config: アーキテクチャ固有の設定dict．
                ModelFactoryに渡される．
        """
        self.logger.info("start learning")
        learning_result: dict[str, str] = {}

        if config.streaming:
            device_config, dataloaders, model_components = (
                self._setup_streaming_components(
                    config, architecture_config
                )
            )
        else:
            # 入力とテスト用のデータソース取得
            if config.datasource is None:
                raise ValueError(
                    "datasource is required when streaming=False"
                )
            training_datasource, validation_datasource = (
                config.datasource.train_test_split(
                    test_ratio=config.test_ratio
                )
            )

            device_config, dataloaders, model_components = (
                TrainingSetup.setup_training_components(
                    training_datasource=training_datasource,
                    validation_datasource=validation_datasource,
                    gpu=config.gpu,
                    model_architecture=config.model_architecture,
                    batch_size=config.batch_size,
                    dataloader_workers=config.dataloader_workers,
                    pin_memory=config.pin_memory,
                    prefetch_factor=config.prefetch_factor,
                    learning_ratio=config.learning_ratio,
                    momentum=config.momentum,
                    optimizer_name=config.optimizer_name,
                    optimizer_beta1=config.optimizer_beta1,
                    optimizer_beta2=config.optimizer_beta2,
                    optimizer_eps=config.optimizer_eps,
                    lr_scheduler_name=config.lr_scheduler_name,
                    max_epochs=config.epoch,
                    detect_anomaly=config.detect_anomaly,
                    architecture_config=architecture_config,
                )
            )

        self.device = device_config.device
        self.training_loader, self.validation_loader = (
            dataloaders
        )
        self.model = model_components.model
        self._train_model = self.model
        self.model_architecture = config.model_architecture
        self.loss_fn_policy = model_components.loss_fn_policy
        self.loss_fn_value = model_components.loss_fn_value
        self.policy_loss_ratio = config.policy_loss_ratio
        self.value_loss_ratio = config.value_loss_ratio
        self.log_dir = config.log_dir
        self.epoch = config.epoch
        self.model_dir = config.model_dir
        self.start_epoch = config.start_epoch
        self.freeze_backbone = config.freeze_backbone
        self.trainable_layers = config.trainable_layers
        self.tensorboard_histogram_frequency = (
            config.tensorboard_histogram_frequency
        )
        self.tensorboard_histogram_modules = (
            config.tensorboard_histogram_modules
        )
        self.architecture_config = architecture_config
        self.config = config

        # Load checkpoints before freeze (moved from __train)
        self._load_checkpoints(config)

        # Apply freeze if requested, then recreate optimizer
        trainable_layers = self._resolve_trainable_layers()
        if trainable_layers is not None:
            self._freeze_backbone(trainable_layers)
            # Recreate optimizer with only trainable parameters
            self.optimizer = (
                LossOptimizerFactory.create_optimizer(
                    self.model,
                    config.learning_ratio,
                    config.momentum,
                    optimizer_name=config.optimizer_name,
                    betas=(
                        config.optimizer_beta1,
                        config.optimizer_beta2,
                    ),
                    eps=config.optimizer_eps,
                )
            )
            self.lr_scheduler: LRScheduler | None = (
                SchedulerFactory.create_scheduler(
                    self.optimizer,
                    lr_scheduler_name=config.lr_scheduler_name,
                    max_epochs=config.epoch,
                    steps_per_epoch=len(self.training_loader),
                )
            )
        else:
            self.optimizer = model_components.optimizer
            self.lr_scheduler = model_components.lr_scheduler

        # epoch 境界の学習状態から再開する (compile の前に重みを戻す)
        self._resume_state = None
        if config.resume_training_from is not None:
            self._resume_state = self._load_resume_state(
                config.resume_training_from,
                config,
                trainable_layers,
            )

        # Generate model tag (includes -tlN suffix when freezing)
        self.model_tag = ModelIO.generate_model_tag(
            self.model,
            self.model_architecture,
            trainable_layers=trainable_layers,
        )

        # Log training configuration summary
        self._log_training_config(
            config, architecture_config, self.model_tag
        )

        summary(
            self.model,
            input_size=(
                config.batch_size,
                9,
                9,
            ),
            dtypes=[torch.int32],
            # 省略すると，モデルが CPU にあっても CUDA が見える環境では
            # torchinfo がモデルを CUDA へ移してしまう
            device=self.device,
        )

        # Compile after freeze + optimizer setup
        # Stage 3 アダプターパターン: Network 本体ではなくアダプターを
        # コンパイルすることで，state_dict() に _orig_mod. プレフィックスが
        # 付かないようにする (Stage 1/2 と同じ戦略)
        if config.compilation:
            from maou.app.learning.multi_stage_training import (
                Stage3ModelAdapter,
            )

            self.logger.info(
                "Compiling model with torch.compile "
                "(dynamic shapes disabled)"
            )
            adapter = Stage3ModelAdapter(self.model)
            self._train_model = compile_module(adapter)
            dummy = torch.zeros(
                config.batch_size,
                9,
                9,
                dtype=torch.int32,
                device=self.device,
            )
            warmup_compiled_model(self._train_model, dummy)
        self.__train()

        train_ds = self.training_loader.dataset
        val_ds = self.validation_loader.dataset
        train_count = (
            len(train_ds)  # type: ignore[arg-type]
            if hasattr(train_ds, "__len__")
            else "streaming"
        )
        val_count = (
            len(val_ds)  # type: ignore[arg-type]
            if hasattr(val_ds, "__len__")
            else "streaming"
        )
        learning_result["Data Samples"] = (
            f"Training: {train_count}, Test: {val_count}"
        )
        learning_result["Option"] = str(config)
        learning_result["Result"] = "Finish"

        return learning_result

    def _setup_streaming_components(
        self,
        config: LearningOption,
        architecture_config: dict[str, Any] | None,
    ) -> tuple[
        DeviceConfig,
        tuple[DataLoader, DataLoader],
        ModelComponents,
    ]:
        """Streaming用の学習コンポーネントをセットアップする．

        Map-style TrainingSetup.setup_training_components() の代わりに，
        StreamingKifDataset + create_streaming_dataloaders() を使用する．

        Args:
            config: 学習設定
            architecture_config: アーキテクチャ固有の設定dict

        Returns:
            (DeviceConfig, (train_loader, val_loader), ModelComponents)

        Raises:
            ValueError: streaming_train_source / streaming_val_source が未設定
        """
        if config.streaming_train_source is None:
            raise ValueError(
                "streaming_train_source is required "
                "when streaming=True"
            )
        if config.streaming_val_source is None:
            raise ValueError(
                "streaming_val_source is required "
                "when streaming=True"
            )

        # Torch config
        if config.detect_anomaly:
            torch.autograd.set_detect_anomaly(
                mode=True, check_nan=True
            )

        # Device setup
        device_config = DeviceSetup.setup_device(
            config.gpu, config.pin_memory
        )

        # Create streaming datasets
        train_dataset = StreamingKifDataset(
            streaming_source=config.streaming_train_source,
            batch_size=config.batch_size,
            shuffle=True,
        )
        val_dataset = StreamingKifDataset(
            streaming_source=config.streaming_val_source,
            batch_size=config.batch_size,
            shuffle=False,
        )

        # Create streaming dataloaders
        n_train_files = len(
            config.streaming_train_source.file_paths
        )
        n_val_files = len(
            config.streaming_val_source.file_paths
        )

        training_loader, validation_loader = (
            DataLoaderFactory.create_streaming_dataloaders(
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                dataloader_workers=config.dataloader_workers,
                pin_memory=device_config.pin_memory,
                prefetch_factor=config.prefetch_factor,
                n_train_files=n_train_files,
                n_val_files=n_val_files,
                file_paths=config.streaming_train_source.file_paths,
                batch_size=config.batch_size,
            )
        )

        # Model creation
        model = ModelFactory.create_shogi_model(
            device_config.device,
            architecture=config.model_architecture,
            architecture_config=architecture_config,
        )

        # Loss functions and optimizer
        loss_fn_policy, loss_fn_value = (
            LossOptimizerFactory.create_loss_functions()
        )
        optimizer = LossOptimizerFactory.create_optimizer(
            model,
            config.learning_ratio,
            config.momentum,
            optimizer_name=config.optimizer_name,
            betas=(
                config.optimizer_beta1,
                config.optimizer_beta2,
            ),
            eps=config.optimizer_eps,
        )
        lr_scheduler = SchedulerFactory.create_scheduler(
            optimizer,
            lr_scheduler_name=config.lr_scheduler_name,
            max_epochs=config.epoch,
            steps_per_epoch=len(training_loader),
        )

        model_components = ModelComponents(
            model=model,
            loss_fn_policy=loss_fn_policy,
            loss_fn_value=loss_fn_value,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
        )

        self.logger.info(
            "Streaming training components setup completed"
        )

        return (
            device_config,
            (training_loader, validation_loader),
            model_components,
        )

    def __train_one_epoch(
        self,
        epoch_index: int,
        tb_writer: SummaryWriter,
        *,
        adaptive_controller: AdaptiveBatchController
        | None = None,
        gns_estimator: GradientNoiseScaleEstimator
        | None = None,
    ) -> float:
        # Create logging callback
        logging_callback = LoggingCallback(
            writer=tb_writer,
            dataloader_length=len(self.training_loader),
            logger=self.logger,
        )
        loss_callback = Stage3LossCallback()

        # Build callback list
        callbacks: list[
            LoggingCallback
            | LRSchedulerStepCallback
            | Stage3LossCallback
            | AdaptiveBatchCallback
        ] = [logging_callback, loss_callback]
        if self.lr_scheduler is not None:
            callbacks.append(
                LRSchedulerStepCallback(self.lr_scheduler)
            )

        # Adaptive batch config
        adaptive_batch_config = (
            self.config.adaptive_batch_config
        )
        physical_batch_size: int | None = None
        adaptive_cb: AdaptiveBatchCallback | None = None
        if adaptive_batch_config is not None:
            physical_batch_size = self.config.batch_size
            adaptive_cb = AdaptiveBatchCallback()
            # callbacks への追加は TrainingLoop が自動で行う

        # Create training loop
        # adaptive_controller/gns_estimator が渡された場合は
        # エポック間の EMA 状態と accumulation_steps を引き継ぐ
        training_loop = TrainingLoop(
            model=self._train_model,
            device=self.device,
            optimizer=self.optimizer,
            loss_fn_policy=self.loss_fn_policy,
            loss_fn_value=self.loss_fn_value,
            policy_loss_ratio=self.policy_loss_ratio,
            value_loss_ratio=self.value_loss_ratio,
            callbacks=callbacks,
            logger=self.logger,
            policy_target_mode=self.config.policy_target_mode,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            adaptive_batch_config=adaptive_batch_config,
            physical_batch_size=physical_batch_size,
            adaptive_batch_callback=adaptive_cb,
            adaptive_controller=adaptive_controller,
            gns_estimator=gns_estimator,
        )

        # Run training epoch
        training_loop.run_epoch(
            dataloader=self.training_loader,
            epoch_idx=epoch_index,
            progress_bar=True,
            train_mode=True,
        )

        return float(logging_callback.last_loss)

    def __train(self) -> None:
        resume = self._resume_state
        # 再開時は run id を引き継ぎ，モデル名と TensorBoard の出力先を揃える
        timestamp = (
            resume.run_id
            if resume is not None
            else datetime.now()
            .astimezone()
            .strftime("%Y%m%d_%H%M%S")
        )
        model_tag = self.model_tag
        summary_writer_log_dir = (
            self.log_dir
            / f"{model_tag}_training_log_{timestamp}"
        )
        self.logger.info(
            "TensorBoard log directory: %s (model: %s)",
            summary_writer_log_dir,
            model_tag,
        )
        writer = SummaryWriter(summary_writer_log_dir)

        EPOCHS = self.epoch

        best_vloss = 1_000_000.0
        # 監視指標のベスト．early stopping とチェックポイント保存はこちらで
        # 判定する (best_vloss は HParams へ残す合算値の記録用)．
        best_monitored = 1_000_000.0
        last_metrics: ValidationMetrics | None = None
        # early stopping: 監視指標がベストを更新しなかった連続エポック数
        patience = self.config.early_stopping_patience
        monitor = self.config.early_stopping_metric
        epochs_without_improvement = 0

        # Checkpoint loading and freeze are handled in learn()
        # before optimizer creation.

        # start epoch設定
        epoch_number = self.start_epoch
        if resume is not None:
            best_vloss = resume.early_stopping.best_vloss
            best_monitored = (
                resume.early_stopping.best_monitored
            )
            epochs_without_improvement = (
                resume.early_stopping.epochs_without_improvement
            )
            epoch_number = resume.next_epoch

        # Adaptive batch: controller/estimator はエポック間で
        # EMA 状態と current_steps を維持するためここで生成する
        adaptive_batch_config = (
            self.config.adaptive_batch_config
        )
        adaptive_controller: AdaptiveBatchController | None = (
            None
        )
        gns_estimator: GradientNoiseScaleEstimator | None = None
        if adaptive_batch_config is not None:
            adaptive_controller = AdaptiveBatchController(
                config=adaptive_batch_config,
                physical_batch_size=self.config.batch_size,
            )
            gns_estimator = GradientNoiseScaleEstimator(
                physical_batch_size=self.config.batch_size,
                measurement_interval=adaptive_batch_config.measurement_interval,
            )
            if self.start_epoch > 0:
                self.logger.warning(
                    "Adaptive batch state (EMA, accumulation_steps) は "
                    "チェックポイント再開時にリセットされます "
                    "(start_epoch=%d)．min_accumulation_steps=%d "
                    "から再開します",
                    self.start_epoch,
                    adaptive_batch_config.min_accumulation_steps,
                )

        # 学習率スケジューラをstart_epochのステップ分だけ進める
        if (
            self.lr_scheduler is not None
            and self.start_epoch > 0
        ):
            steps_to_advance = self.start_epoch * len(
                self.training_loader
            )
            self.logger.info(
                "Advancing LR scheduler by %d steps (epoch %d)",
                steps_to_advance,
                self.start_epoch,
            )
            for _ in range(steps_to_advance):
                self.lr_scheduler.step()
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                f"LR scheduler advanced: current learning rate = {current_lr}"
            )

        if resume is not None:
            # エポック境界の乱数状態に戻す (DataLoader の iterator を
            # 作る前に戻さないと map-style の並びが変わる)
            restore_rng_state(resume.rng)
            self._resume_state = None
            if (
                should_stop_early(
                    epochs_without_improvement, patience
                )
                or epoch_number >= EPOCHS
            ):
                self.logger.info(
                    "Training already finished in the resumed state "
                    "(next_epoch=%d of %d, "
                    "epochs_without_improvement=%d, patience=%d); "
                    "nothing to do",
                    epoch_number,
                    EPOCHS,
                    epochs_without_improvement,
                    patience,
                )
                EPOCHS = epoch_number

        for _ in range(epoch_number, EPOCHS):
            self.logger.info(f"EPOCH {epoch_number + 1}:")

            # Streaming IterableDatasetのエポックシード更新
            for loader in (
                self.training_loader,
                self.validation_loader,
            ):
                ds = loader.dataset
                if hasattr(ds, "set_epoch"):
                    ds.set_epoch(epoch_number)

            avg_loss = self.__train_one_epoch(
                epoch_number,
                writer,
                adaptive_controller=adaptive_controller,
                gns_estimator=gns_estimator,
            )

            self._log_parameter_histograms(
                writer=writer, epoch_number=epoch_number
            )

            # Create validation callback
            validation_callback = ValidationCallback(
                logger=self.logger
            )
            validation_loss_callback = Stage3LossCallback()

            # Create validation training loop
            validation_loop = TrainingLoop(
                model=self._train_model,
                device=self.device,
                optimizer=self.optimizer,
                loss_fn_policy=self.loss_fn_policy,
                loss_fn_value=self.loss_fn_value,
                policy_loss_ratio=self.policy_loss_ratio,
                value_loss_ratio=self.value_loss_ratio,
                callbacks=[
                    validation_callback,
                    validation_loss_callback,
                ],
                logger=self.logger,
                policy_target_mode=self.config.policy_target_mode,
            )

            # Run validation epoch
            validation_loop.run_epoch(
                dataloader=self.validation_loader,
                epoch_idx=epoch_number,
                train_mode=False,
                progress_bar=True,
            )

            # Get validation metrics
            avg_vloss = validation_callback.get_average_loss()
            metrics = validation_callback.get_average_metrics()
            last_metrics = metrics

            # Reset callback for next epoch
            validation_callback.reset()

            # 乖離 (valid - train) は「学習側の当てはめのうち未知の対局へ
            # 移らなかった分」の目安．単調に増えるので停止条件には使えないが，
            # 監視指標の底と併せて過学習の進み方を読むのに使う．
            self.logger.info(
                f"LOSS train {avg_loss} valid {avg_vloss} "
                f"gap {avg_vloss - avg_loss:+.4f}"
            )
            self.logger.info(metrics.format_log_lines())
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                "Stage 3 Epoch %d: LR = %.6f",
                epoch_number + 1,
                current_lr,
            )
            self._log_epoch_metrics(
                writer=writer,
                metrics=metrics,
                avg_loss=avg_loss,
                avg_vloss=avg_vloss,
                epoch_number=epoch_number,
                learning_rate=current_lr,
            )

            # LR scheduler is stepped per-batch via LRSchedulerStepCallback

            writer.flush()

            # Track best performance, and save the model's state
            best_vloss = min(best_vloss, avg_vloss)
            current = monitored_value(
                monitor, avg_vloss, metrics
            )
            improved = current < best_monitored
            if improved:
                best_monitored = current
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if improved:
                ModelIO.save_model(
                    trained_model=self.model,
                    dir=self.model_dir,
                    id=timestamp,
                    epoch=epoch_number + 1,
                    device=self.device,
                    architecture=self.model_architecture,
                    cloud_storage=self.__cloud_storage,
                    architecture_config=self.architecture_config,
                    hand_projection_dim=self.model.hand_projection_dim,
                    save_split_params=self.config.save_split_params,
                )

            # SummaryWriterのイベントをGCSに保存する
            if self.__cloud_storage is not None:
                self.logger.info(
                    "Uploading tensorboard logs to cloud storage"
                )
                cloud_tensorboard_folder = (
                    f"tensorboard/{summary_writer_log_dir.name}"
                )
                self.__cloud_storage.upload_folder_from_local(
                    local_folder=summary_writer_log_dir,
                    cloud_folder=cloud_tensorboard_folder,
                )

            epoch_number += 1

            # epoch 境界の学習状態を上書き保存する (落ちたらここから再開)
            self._save_training_state(
                next_epoch=epoch_number,
                run_id=timestamp,
                early_stopping=EarlyStoppingState(
                    best_vloss=best_vloss,
                    best_monitored=best_monitored,
                    epochs_without_improvement=epochs_without_improvement,
                ),
            )

            if should_stop_early(
                epochs_without_improvement, patience
            ):
                self.logger.info(
                    f"Early stopping: monitored metric ({monitor}) did not "
                    f"improve for {epochs_without_improvement} consecutive "
                    f"epochs (patience={patience}). Stopping at epoch "
                    f"{epoch_number} of {EPOCHS}. "
                    f"best_{monitor}={best_monitored} "
                    f"best_vloss={best_vloss}"
                )
                break

        # Record hyperparameters for TensorBoard HParams dashboard
        if last_metrics is not None:
            self._log_hparams(
                writer=writer,
                model_tag=model_tag,
                best_vloss=best_vloss,
                final_metrics=last_metrics,
            )

        writer.close()

    def _training_fingerprint(
        self,
        config: LearningOption,
        trainable_layers: int | None,
    ) -> dict[str, Any]:
        """再開してよいかを判定する学習設定．

        optimizer / LR スケジューラ / early stopping の経過を変える設定と，
        LR スケジュールの総ステップ数を決める 1 epoch のバッチ数を含める．
        入出力パスや DataLoader の worker 数，compile の有無は含めない．

        Args:
            config: 学習設定．
            trainable_layers: 解決済みの学習可能層数．

        Returns:
            ``torch.load(weights_only=True)`` で読める値だけの dict．
        """
        fingerprint: dict[str, Any] = {
            "model_architecture": config.model_architecture,
            "architecture_config": json.loads(
                json.dumps(
                    self.architecture_config or {},
                    sort_keys=True,
                    default=str,
                )
            ),
            "epoch": config.epoch,
            "batch_size": config.batch_size,
            "steps_per_epoch": len(self.training_loader),
            "learning_ratio": config.learning_ratio,
            "momentum": config.momentum,
            "optimizer_name": config.optimizer_name,
            "optimizer_beta1": config.optimizer_beta1,
            "optimizer_beta2": config.optimizer_beta2,
            "optimizer_eps": config.optimizer_eps,
            "lr_scheduler_name": config.lr_scheduler_name,
            "policy_loss_ratio": config.policy_loss_ratio,
            "value_loss_ratio": config.value_loss_ratio,
            "policy_target_mode": str(
                config.policy_target_mode
            ),
            "gradient_accumulation_steps": (
                config.gradient_accumulation_steps
            ),
            "early_stopping_patience": (
                config.early_stopping_patience
            ),
            "early_stopping_metric": config.early_stopping_metric,
            "trainable_layers": trainable_layers,
        }
        return fingerprint

    def _load_resume_state(
        self,
        path: Path,
        config: LearningOption,
        trainable_layers: int | None,
    ) -> TrainingState:
        """学習状態を読み，モデル / optimizer / LR スケジューラへ戻す．

        Args:
            path: ``--resume-training-from`` の学習状態ファイル．
            config: 学習設定．
            trainable_layers: 解決済みの学習可能層数．

        Returns:
            __train が引き継ぐ学習状態．

        Raises:
            ValueError: 再開できない設定 (adaptive batch / start_epoch の
                併用，学習設定の食い違い) のとき．
        """
        if config.adaptive_batch_config is not None:
            raise ValueError(
                "--resume-training-from cannot be combined with "
                "adaptive batch (its state is not saved)"
            )
        if config.start_epoch > 0:
            raise ValueError(
                "--resume-training-from cannot be combined with "
                "start_epoch (the epoch comes from the state file)"
            )
        state = load_training_state(path)
        mismatches = fingerprint_mismatches(
            state.fingerprint,
            self._training_fingerprint(
                config, trainable_layers
            ),
        )
        if mismatches:
            raise ValueError(
                f"Training settings differ from {path}; "
                "resume with the same settings: "
                + "; ".join(mismatches)
            )
        self.model.load_state_dict(state.model)
        self.optimizer.load_state_dict(state.optimizer)
        if state.lr_scheduler is not None:
            if self.lr_scheduler is None:
                raise ValueError(
                    f"{path} has an LR scheduler state but "
                    "no scheduler is configured"
                )
            self.lr_scheduler.load_state_dict(
                state.lr_scheduler
            )
        self.logger.info(
            "Resuming training from %s: next epoch %d, run id %s, "
            "best_monitored=%s, epochs_without_improvement=%d, "
            "LR=%.6g",
            path,
            state.next_epoch + 1,
            state.run_id,
            state.early_stopping.best_monitored,
            state.early_stopping.epochs_without_improvement,
            self.optimizer.param_groups[0]["lr"],
        )
        return state

    def _save_training_state(
        self,
        *,
        next_epoch: int,
        run_id: str,
        early_stopping: EarlyStoppingState,
    ) -> None:
        """epoch 境界の学習状態を ``model_dir`` へ上書き保存する．

        Args:
            next_epoch: 次に走る epoch 番号 (0 始まり)．
            run_id: run の時刻 (モデル名と TensorBoard の出力先)．
            early_stopping: early stopping の状態．
        """
        path = self.model_dir / TRAINING_STATE_FILENAME
        save_training_state(
            TrainingState(
                next_epoch=next_epoch,
                run_id=run_id,
                early_stopping=early_stopping,
                fingerprint=self._training_fingerprint(
                    self.config,
                    self._resolve_trainable_layers(),
                ),
                model=self.model.state_dict(),
                optimizer=self.optimizer.state_dict(),
                lr_scheduler=(
                    self.lr_scheduler.state_dict()
                    if self.lr_scheduler is not None
                    else None
                ),
                rng=capture_rng_state(),
            ),
            path,
        )
        self.logger.info(
            "Saved training state to %s (next epoch %d)",
            path,
            next_epoch + 1,
        )

    def _log_parameter_histograms(
        self, writer: SummaryWriter, epoch_number: int
    ) -> None:
        """Optionally log model parameter and gradient histograms."""

        frequency = getattr(
            self, "tensorboard_histogram_frequency", 0
        )
        if frequency <= 0:
            return

        if (epoch_number + 1) % frequency != 0:
            return

        module_filters = getattr(
            self, "tensorboard_histogram_modules", None
        )

        for name, param in self.model.named_parameters():
            if module_filters is not None and not any(
                fnmatch.fnmatch(name, pattern)
                for pattern in module_filters
            ):
                continue

            try:
                param_np = param.detach().cpu().numpy()
                writer.add_histogram(
                    f"parameters/{name}",
                    param_np,
                    epoch_number + 1,
                )
                if param.grad is not None:
                    grad_np = param.grad.detach().cpu().numpy()
                    writer.add_histogram(
                        f"gradients/{name}",
                        grad_np,
                        epoch_number + 1,
                    )
            except (
                Exception
            ) as exc:  # pragma: no cover - log-only path
                self.logger.warning(
                    "Failed to log histogram for %s: %s",
                    name,
                    exc,
                )

    def _log_epoch_metrics(
        self,
        *,
        writer: SummaryWriter,
        metrics: ValidationMetrics,
        avg_loss: float,
        avg_vloss: float,
        epoch_number: int,
        learning_rate: float,
    ) -> None:
        """Log scalar metrics that should always be emitted."""

        writer.add_scalars(
            "Validation Loss Metrics",
            {
                "Policy Cross Entropy": metrics.policy_cross_entropy,
                "Value Brier Score": metrics.value_brier_score,
            },
            epoch_number + 1,
        )
        writer.add_scalars(
            "Validation Accuracy Metrics",
            {
                "Policy Top-5 Accuracy": metrics.policy_top5_accuracy,
                "Policy F1 Score": metrics.policy_f1_score,
                "Value ≥0.8 Precision": metrics.value_high_confidence_rate,
            },
            epoch_number + 1,
        )
        writer.add_scalars(
            "Training vs. Validation Loss",
            {"Training": avg_loss, "Validation": avg_vloss},
            epoch_number + 1,
        )
        writer.add_scalar(
            "Train-Validation Gap",
            avg_vloss - avg_loss,
            epoch_number + 1,
        )
        writer.add_scalar(
            "Learning Rate",
            learning_rate,
            epoch_number + 1,
        )

        # move_win_rate metrics (only when data has moveWinRate)
        win_rate_metrics: dict[str, float] = {}
        if metrics.policy_top1_win_rate is not None:
            win_rate_metrics["Policy Top-1 Win Rate"] = (
                metrics.policy_top1_win_rate
            )
        if metrics.policy_expected_win_rate is not None:
            win_rate_metrics["Policy Expected Win Rate"] = (
                metrics.policy_expected_win_rate
            )
        if metrics.policy_move_label_ce is not None:
            win_rate_metrics["Policy MoveLabel CE"] = (
                metrics.policy_move_label_ce
            )
        if win_rate_metrics:
            writer.add_scalars(
                "Win Rate Metrics",
                win_rate_metrics,
                epoch_number + 1,
            )

    def _log_hparams(
        self,
        *,
        writer: SummaryWriter,
        model_tag: str,
        best_vloss: float,
        final_metrics: ValidationMetrics,
    ) -> None:
        """Record hyperparameters and final metrics to TensorBoard."""
        config = self.config
        hparam_dict: dict[str, bool | int | float | str] = {
            # Freeze
            "trainable_layers": config.trainable_layers
            if config.trainable_layers is not None
            else -1,
            "freeze_backbone": config.freeze_backbone,
            # Model
            "model_architecture": config.model_architecture,
            "model_tag": model_tag,
            # Training
            "learning_ratio": config.learning_ratio,
            "optimizer_name": config.optimizer_name,
            "lr_scheduler_name": config.lr_scheduler_name
            or "none",
            "batch_size": config.batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "epoch": config.epoch,
            # Loss
            "policy_loss_ratio": config.policy_loss_ratio,
            "value_loss_ratio": config.value_loss_ratio,
            "policy_target_mode": config.policy_target_mode.value,
        }

        # Adaptive batch パラメータ
        if config.adaptive_batch_config is not None:
            abc = config.adaptive_batch_config
            hparam_dict["adaptive_batch_min_steps"] = (
                abc.min_accumulation_steps
            )
            hparam_dict["adaptive_batch_max_steps"] = (
                abc.max_accumulation_steps
            )

        # ViT固有パラメータ
        if (
            self.architecture_config
            and config.model_architecture == "vit"
        ):
            for key in ("embed_dim", "num_layers", "num_heads"):
                if key in self.architecture_config:
                    hparam_dict[f"vit_{key}"] = (
                        self.architecture_config[key]
                    )

        metric_dict: dict[str, float] = {
            "hparam/best_vloss": best_vloss,
            "hparam/policy_top5_accuracy": final_metrics.policy_top5_accuracy,
            "hparam/policy_cross_entropy": final_metrics.policy_cross_entropy,
            "hparam/value_brier_score": final_metrics.value_brier_score,
        }

        writer.add_hparams(
            hparam_dict,
            metric_dict,
            run_name=".",
        )

    def _log_training_config(
        self,
        config: LearningOption,
        architecture_config: dict[str, Any] | None,
        model_tag: str,
    ) -> None:
        """Log training configuration summary at learning start."""
        # Model description
        model_desc = model_tag
        if (
            architecture_config
            and config.model_architecture == "vit"
        ):
            vit_parts = []
            for key in ("embed_dim", "num_layers", "num_heads"):
                if key in architecture_config:
                    vit_parts.append(
                        f"{key}={architecture_config[key]}"
                    )
            if vit_parts:
                model_desc += f" ({', '.join(vit_parts)})"

        # Freeze description
        resolved = self._resolve_trainable_layers()
        if resolved is not None:
            freeze_desc = f"trainable_layers={resolved}"
        else:
            freeze_desc = "none"

        # Scheduler description
        scheduler_desc = config.lr_scheduler_name or "none"

        # Batch description
        if config.adaptive_batch_config is not None:
            abc = config.adaptive_batch_config
            batch_desc = (
                f"Batch: {config.batch_size} × "
                f"adaptive({abc.min_accumulation_steps}-"
                f"{abc.max_accumulation_steps}) "
                f"(effective: {config.batch_size * abc.min_accumulation_steps}"
                f"-{config.batch_size * abc.max_accumulation_steps})"
            )
        else:
            batch_desc = (
                f"Batch: {config.batch_size} × "
                f"{config.gradient_accumulation_steps} "
                f"= {config.batch_size * config.gradient_accumulation_steps} "
                f"(effective)"
            )

        lines = [
            "=== Training Configuration ===",
            f"Model: {model_desc}",
            f"Freeze: {freeze_desc}",
            f"Optimizer: {config.optimizer_name} "
            f"(lr={config.learning_ratio}, "
            f"beta1={config.optimizer_beta1}, "
            f"beta2={config.optimizer_beta2})",
            f"Scheduler: {scheduler_desc}",
            f"{batch_desc}, "
            f"Epoch: {config.epoch}, "
            f"Workers: {config.dataloader_workers}",
            f"Loss: KLDiv+BCE, "
            f"policy_ratio={config.policy_loss_ratio}, "
            f"value_ratio={config.value_loss_ratio}",
            f"Targets: policy={config.policy_target_mode.value}, "
            "value=result-value",
            "Data: preprocessing",
            "==============================",
        ]
        self.logger.info("\n".join(lines))

    def _load_component_state_dict(
        self,
        state_dict: MutableMapping[str, torch.Tensor],
        *,
        component: str = "component",
    ) -> None:
        """Load component state_dict with partial loading support.

        Args:
            state_dict: Component state_dict (backbone，policy head，or value head)
            component: コンポーネント名 (ログ出力用)．
                ``"backbone"``，``"policy_head"``，``"value_head"`` など．
        """
        is_compiled = hasattr(self.model, "_orig_mod")
        has_prefix = any(
            key.startswith("_orig_mod.") for key in state_dict
        )

        if is_compiled and not has_prefix:
            # モデルがコンパイル済みだがcheckpointにプレフィックスがない → 追加
            state_dict = {
                f"_orig_mod.{key}": value
                for key, value in state_dict.items()
            }
        elif not is_compiled and has_prefix:
            # モデルが非コンパイルだがcheckpointにプレフィックスがある → 除去
            from maou.app.learning.model_io import ModelIO

            state_dict = ModelIO._strip_orig_mod_prefix(
                dict(state_dict)
            )

        try:
            # strict=Falseで部分読み込みを許可
            # (backbone のみ / head のみのロードでは他コンポーネントのキーが
            # missing になるため strict=True は使用できない)
            incompatible_keys = self.model.load_state_dict(
                state_dict, strict=False
            )
            if incompatible_keys.missing_keys:
                self.logger.info(
                    "Missing keys when loading %s "
                    "(expected for partial load): %s",
                    component,
                    incompatible_keys.missing_keys,
                )
            if incompatible_keys.unexpected_keys:
                # unexpected_keys はモデルに存在しないキーを示す．
                # アーキテクチャ不一致や誤ったチェックポイントの可能性が高い．
                msg = (
                    f"Unexpected keys when loading {component} "
                    f"state_dict (possible architecture mismatch): "
                    f"{incompatible_keys.unexpected_keys}"
                )
                self.logger.error(msg)
                raise RuntimeError(msg)
        except RuntimeError as exc:
            self.logger.error(
                "Failed to load %s state_dict into model: %s",
                component,
                exc,
            )
            raise

    def _load_checkpoints(self, config: LearningOption) -> None:
        """Load model state from checkpoint or component files.

        Args:
            config: Learning configuration with resume paths.
        """
        if config.resume_backbone_from is not None:
            backbone_dict = ModelIO.load_backbone(
                config.resume_backbone_from, self.device
            )
            self._load_component_state_dict(
                backbone_dict, component="backbone"
            )

        if config.resume_policy_head_from is not None:
            policy_dict = ModelIO.load_policy_head(
                config.resume_policy_head_from, self.device
            )
            self._load_component_state_dict(
                policy_dict, component="policy_head"
            )

        if config.resume_value_head_from is not None:
            value_dict = ModelIO.load_value_head(
                config.resume_value_head_from, self.device
            )
            self._load_component_state_dict(
                value_dict, component="value_head"
            )

    def _resolve_trainable_layers(self) -> int | None:
        """Resolve effective trainable_layers from config options.

        解決結果はインスタンスにメモ化する．このメソッドは
        ``learn()`` の freeze 適用時とモデル設定ログの生成時の
        2箇所から呼ばれるため，メモ化しないと下の警告が1回の
        実行で2回出力される．

        Returns:
            int if freezing should be applied, None otherwise.
        """
        cell = self._trainable_layers_cell
        if cell is not None:
            return cell[0]

        resolved = self._compute_trainable_layers()
        self._trainable_layers_cell = (resolved,)
        return resolved

    def _compute_trainable_layers(self) -> int | None:
        """Compute effective trainable_layers without memoization."""
        if (
            self.trainable_layers is not None
            and self.freeze_backbone
        ):
            self.logger.warning(
                "Both freeze_backbone and trainable_layers specified. "
                "Using trainable_layers=%d.",
                self.trainable_layers,
            )
            return self.trainable_layers

        if self.trainable_layers is not None:
            return self.trainable_layers

        if self.freeze_backbone:
            return 0

        return None

    def _freeze_backbone(
        self, trainable_layers: int = 0
    ) -> None:
        """Freeze backbone parameters with optional partial unfreezing.

        Args:
            trainable_layers: Number of trailing backbone groups
                to keep trainable.
                0 = freeze all backbone groups (backward-compatible).
        """
        frozen_count = self.model.freeze_except_last_n(
            trainable_layers
        )

        # Also freeze _hand_projection (Network-level attribute)
        #
        # hand_projection_dim <= 0 のとき Network は属性そのものを
        # None で定義するため，hasattr は常に True になり
        # None.parameters() で AttributeError になっていた．
        hand_projection = getattr(
            self.model, "_hand_projection", None
        )
        if hand_projection is not None:
            for param in hand_projection.parameters():
                param.requires_grad = False
                frozen_count += 1

        self.logger.info(
            f"Frozen {frozen_count} backbone parameters "
            f"(trainable_layers={trainable_layers}). "
            f"Policy and value heads remain trainable."
        )
