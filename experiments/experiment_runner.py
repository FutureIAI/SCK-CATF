"""
Leave-one-out experiment runner.

Runs leave-one-out cross-validation over the XJTU-SY bearings:
one bearing is held out as the test set while the remaining bearings
are used for training. Features produced by STEP02 are used directly
(no dimensionality reduction).
"""

import torch
import torch.nn as nn
import numpy as np
import os
import random
from datetime import datetime

from configs import (
    EXCLUDED_BEARINGS,
    ModelConfig,
    ExperimentConfig,
    infer_condition_from_bearing,
    infer_femto_st_group,
    XJTU_CONDITION_BEARINGS,
    FEMTO_ST_GROUPS,
)
from models import ModelFactory
from trainers import ModelTrainer
from data_processing import (
    DataPipeline,
    FEATURE_NAMES,
    TIME_FEATURE_NAMES,
    FREQ_FEATURE_NAMES,
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class ExperimentRunner:
    _RANDOM_STREAM_OFFSETS = {
        "train_sampling": 104729,
        "model_initialization": 130363,
        "training": 155921,
    }
    _XJTU_OPERATING_POINTS = {
        "Bearing1": (35.0, 12.0),
        "Bearing2": (37.5, 11.0),
        "Bearing3": (40.0, 10.0),
    }

    def __init__(self, output_root="outputs"):
        self.output_root = output_root
        self.results = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {self.device}")

    @staticmethod
    def _build_optimizer(model, learning_rate, weight_decay):
        parameters = model.parameters()
        if hasattr(model, "optimizer_parameter_groups"):
            parameters = model.optimizer_parameter_groups(learning_rate)
        return torch.optim.Adam(
            parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    @staticmethod
    def _validate_study_population(config):
        """Reject excluded bearings outside an explicitly allowed train role."""

        allow_evaluation = bool(
            getattr(config, "allow_excluded_evaluation_bearings", False)
        )
        if allow_evaluation:
            features_dir = os.path.normpath(
                str(getattr(config, "features_dir", ""))
            ).lower()
            if "femto" not in features_dir:
                raise ValueError(
                    "Excluded evaluation bearings can only be enabled for "
                    "an explicitly identified FEMTO feature directory"
                )
            protected = []
        else:
            protected = [
                config.test_bearing,
                *list(getattr(config, "validation_bearings", []) or []),
            ]
        if not bool(
            getattr(config, "allow_excluded_training_bearings", False)
        ):
            protected.extend(
                list(getattr(config, "train_bearings", []) or [])
            )
        excluded = sorted(set(protected).intersection(EXCLUDED_BEARINGS))
        if excluded:
            raise ValueError(
                "Experiment contains bearing(s) excluded from the current "
                f"study population: {excluded}. Excluded bearings may remain "
                "in the raw-data inventory, but cannot be used in the "
                "configured validation/test role."
            )

    @staticmethod
    def _save_checkpoint_normalization_state(model_path, normalization_state):
        """Associate a fitted optimization-window scaler with its checkpoint."""
        if normalization_state is None:
            return None
        if not model_path:
            raise ValueError("Cannot save normalization state without a model checkpoint")
        return DataPipeline.save_normalization_state(
            normalization_state, model_path
        )

    @staticmethod
    def _normalize_one_bearing(features, config):
        mode = (getattr(config, "normalization_mode", "per_bearing") or "per_bearing").lower()
        if mode in {"per_bearing", "independent"}:
            return DataPipeline.normalize_feature_array(features)
        if mode == "online_expanding":
            return DataPipeline.normalize_feature_array_online_expanding(features)
        if mode in {"causal_prefix", "prefix_causal", "online_prefix"}:
            prefix_count = int(
                getattr(config, "causal_normalization_prefix_count", 5)
            )
            return DataPipeline.normalize_feature_array_causal_prefix(
                features, prefix_count=prefix_count
            )
        if mode in {"none", "no", "false"}:
            return features.astype(np.float32, copy=False), None
        raise ValueError(
            "Whole-bearing normalization must be per_bearing, causal_prefix, or none"
        )

    def run_all(self, configs):
        """
        Run all leave-one-out experiments.

        Args:
            configs: list of ExperimentConfig

        Returns:
            results: dict {bearing_name: result_dict}
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        for i, config in enumerate(configs):
            print(f"\n{'#' * 60}")
            print(f"# Experiment {i + 1}/{len(configs)}: {config.experiment_name}")
            print(f"# Test bearing: {config.test_bearing}")
            print(f"# Train bearings: {config.train_bearings}")
            print(f"{'#' * 60}")

            result = self.run_single(config, timestamp)
            self.results[config.test_bearing] = result

        return self.results

    def run_train_once_test_many(self, configs):
        """Train once with a train-bearing validation split, then test many bearings.

        This is intended for ``run_custom_experiments`` where every config has
        the same training bearings and only the held-out test bearing changes.
        """
        if not configs:
            return {}
        for item in configs:
            self._validate_study_population(item)
        config = configs[0]
        if any(item.train_bearings != config.train_bearings for item in configs):
            raise ValueError("Shared training requires identical train_bearings")
        data_protocol_signature = (
            os.path.abspath(os.fspath(config.features_dir)),
            str(getattr(config, "normalization_mode", "per_bearing")).lower(),
            getattr(config, "required_denoising_mode", None),
            getattr(config, "channel_selection", "both"),
            getattr(config, "feature_group", "full"),
        )
        if any(
            (
                os.path.abspath(os.fspath(item.features_dir)),
                str(getattr(item, "normalization_mode", "per_bearing")).lower(),
                getattr(item, "required_denoising_mode", None),
                getattr(item, "channel_selection", "both"),
                getattr(item, "feature_group", "full"),
            )
            != data_protocol_signature
            for item in configs
        ):
            raise ValueError(
                "Shared training requires identical preprocessing and normalization"
            )
        validation_signature = (
            self._validation_mode(config),
            tuple(getattr(config, "validation_bearings", []) or []),
            float(getattr(config, "val_ratio", 0.10)),
            getattr(config, "validation_gap", None),
        )
        if any(
            (
                self._validation_mode(item),
                tuple(getattr(item, "validation_bearings", []) or []),
                float(getattr(item, "val_ratio", 0.10)),
                getattr(item, "validation_gap", None),
            )
            != validation_signature
            for item in configs
        ):
            raise ValueError(
                "Shared training requires identical validation configuration"
            )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._seed_everything(config.seed)
        channel_selection = self._normalize_channel_selection(
            getattr(config, "channel_selection", "both")
        )
        print("\n[Shared training] Loading training bearings...")
        source_features_list, source_labels_list = [], []
        source_normalization_flags = []
        channel_names = None
        for bearing_name in config.train_bearings:
            record = self._load_prepared_bearing(
                bearing_name, config, channel_selection
            )
            features, labels = record["features"], record["labels"]
            source_features_list.append(features)
            source_labels_list.append(labels)
            source_normalization_flags.append(record["normalization_applied"])
            channel_names = channel_names or record["channel_names"]
            print(f"  {bearing_name}: samples={len(labels)}, shape={features.shape}")

        if len(set(source_normalization_flags)) != 1:
            raise ValueError(
                "Training bearings mix point-level and legacy normalization paths"
            )
        inputs_pre_normalized = source_normalization_flags[0]
        if inputs_pre_normalized:
            print(
                "  Normalization order: unique bearing points -> per-bearing "
                "channel scaling -> model windows"
            )

        split = self._partition_training_bearings(
            config.train_bearings,
            source_features_list,
            source_labels_list,
            config,
            inputs_pre_normalized=inputs_pre_normalized,
        )
        train_features_list = split["train_features"]
        validation_features_list = split["validation_features"]
        train_labels_list = split["train_labels"]
        validation_labels_list = split["validation_labels"]
        train_group_ids_list = split["train_group_ids"]

        X_train = np.vstack(train_features_list)
        X_validation = np.vstack(validation_features_list)
        y_train = np.hstack(train_labels_list)
        y_validation = np.hstack(validation_labels_list)
        train_group_ids = np.hstack(train_group_ids_list)
        train_conditions = None
        if (
            bool(getattr(config, "condition_context", False))
            or bool(getattr(config, "condition_balanced", False))
            or bool(getattr(config, "condition_mixup", False))
        ):
            train_conditions = np.vstack([
                np.tile(
                    self._condition_vector(bearing, config),
                    (len(features), 1),
                )
                for bearing, features in zip(
                    split["train_bearings"], train_features_list
                )
            ])
        (
            X_train,
            X_validation,
            input_format,
            n_features,
            channel_names,
        ) = self._format_shared_model_inputs(
            X_train, X_validation, channel_names, config
        )
        noise_std = float(getattr(config, "train_noise_std", 0.0) or 0.0)
        if noise_std > 0.0:
            noise_rng = np.random.default_rng(config.seed + 7919)
            noisy = X_train + noise_rng.normal(
                0.0, noise_std, size=X_train.shape
            ).astype(X_train.dtype)
            X_train = np.concatenate((X_train, noisy), axis=0)
            y_train = np.concatenate((y_train, y_train), axis=0)
            train_group_ids = np.concatenate(
                (train_group_ids, train_group_ids), axis=0
            )
            if train_conditions is not None:
                train_conditions = np.concatenate(
                    (train_conditions, train_conditions), axis=0
                )
            print(f"  Train noise augmentation: std={noise_std}, doubled data")
        if bool(getattr(config, "condition_mixup", False)):
            if train_conditions is None:
                raise ValueError("condition_mixup requires condition metadata")
            alpha = float(getattr(config, "condition_mixup_alpha", 0.4))
            ratio = float(getattr(config, "condition_mixup_ratio", 0.5))
            cond_ids = np.argmax(train_conditions, axis=1)
            rng = np.random.default_rng(config.seed + 104729)
            mixed_x, mixed_y = [], []
            for a in range(train_conditions.shape[1]):
                for b in range(a + 1, train_conditions.shape[1]):
                    ia = np.flatnonzero(cond_ids == a)
                    ib = np.flatnonzero(cond_ids == b)
                    n = int(min(len(ia), len(ib)) * ratio)
                    if n <= 0:
                        continue
                    xa = X_train[rng.choice(ia, n, replace=True)]
                    xb = X_train[rng.choice(ib, n, replace=True)]
                    lam = rng.beta(alpha, alpha, size=(n, 1, 1)).astype(X_train.dtype)
                    mixed_x.append(lam * xa + (1.0 - lam) * xb)
                    mixed_y.append(lam.reshape(n) * y_train[rng.choice(ia, n, replace=True)] + (1.0 - lam.reshape(n)) * y_train[rng.choice(ib, n, replace=True)])
            if mixed_x:
                extra_x = np.concatenate(mixed_x, axis=0)
                extra_y = np.concatenate(mixed_y, axis=0)
                X_train = np.concatenate((X_train, extra_x), axis=0)
                y_train = np.concatenate((y_train, extra_y), axis=0)
                next_group = int(train_group_ids.max()) + 1
                train_group_ids = np.concatenate(
                    (train_group_ids, np.full(len(extra_y), next_group, dtype=train_group_ids.dtype))
                )
                print(f"  Condition mixup: added {len(extra_y)} samples")
                # Mixed windows have no single condition; do not append the
                # pre-mixup condition matrix to the auxiliary context.
                train_conditions = None
        sample_weights = None
        if config.balanced_sampling:
            sample_weights = self._make_balanced_sample_weights(
                train_group_ids, y_train, config
            )
        if bool(getattr(config, "condition_balanced", False)):
            if train_conditions is None:
                raise ValueError("condition_balanced requires condition metadata")
            condition_ids = np.argmax(train_conditions, axis=1)
            counts = np.bincount(condition_ids, minlength=train_conditions.shape[1])
            per_window = 1.0 / (
                train_conditions.shape[1] * counts[condition_ids]
            )
            per_window = per_window / np.mean(per_window)
            if sample_weights is None:
                sample_weights = per_window.astype(np.float64)
            else:
                sample_weights = (
                    np.asarray(sample_weights, dtype=np.float64) * per_window
                )
            print(
                "  Condition-balanced sampling: counts="
                f"{counts.tolist()}"
            )
        auxiliary_extra = np.asarray(
            self._bearing_label_declines(source_labels_list, train_group_ids)
        ).reshape(-1, 1)
        if train_conditions is not None:
            auxiliary_extra = np.concatenate(
                (auxiliary_extra, train_conditions), axis=1
            )
        train_loader, validation_loader, _ = DataPipeline.create_dataloaders(
            X_train, y_train, X_validation, y_validation,
            batch_size=config.batch_size, normalize=False,
            sample_weights=sample_weights,
            sampling_generator=self._make_torch_generator(
                config.seed, "train_sampling"
            ),
            train_extra=auxiliary_extra,
        )
        if str(getattr(config, "validation_aggregation", "sample")).lower() == "macro_bearing":
            validation_loader = self._macro_validation_loader(
                X_validation,
                y_validation,
                validation_labels_list,
                config.batch_size,
            )
        first_batch = next(iter(train_loader))
        first_batch_X = first_batch[0]
        seq_len = first_batch_X.shape[1]
        enc_in = first_batch_X.shape[-1]

        model_config = ModelConfig(
            seq_len=seq_len, enc_in=enc_in, pred_len=1,
            model_type=config.model_type,
        )
        for key, value in getattr(config, "model_kwargs", {}).items():
            setattr(model_config, key, value)
        model_config.ck_seed = int(getattr(config, "seed", 0) or 0)
        learning_rate = (
            config.learning_rate if config.learning_rate is not None
            else getattr(model_config, "learning_rate", 5e-5)
        )
        model_seed = self._seed_random_stream(
            getattr(config, "model_init_seed", None) or config.seed,
            "model_initialization",
        )
        model = ModelFactory.create_model(config.model_type, model_config)
        if hasattr(model, "initialize_from_training_data"):
            model.initialize_from_training_data(X_train, y_train)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"\n[Shared training] {model.get_model_name()}, parameters={total_params:,}, "
            f"train={X_train.shape}, validation={X_validation.shape}"
        )
        # Primary RUL regression objective; Koopman-specific auxiliary
        # terms are added by ModelTrainer.
        loss_type = str(getattr(config, "loss_type", "mse")).lower()
        if loss_type == "huber":
            loss_function = nn.HuberLoss(delta=1.0)
        elif loss_type in {"smoothl1", "smooth_l1"}:
            loss_function = nn.SmoothL1Loss(beta=1.0)
        else:
            loss_function = nn.MSELoss()
        optimizer = self._build_optimizer(
            model, learning_rate, config.weight_decay
        )
        fixed_epoch_refit = (
            self._validation_mode(config) == "full_training_fixed_epoch"
        )
        select_last_checkpoint = (
            fixed_epoch_refit
            or bool(getattr(model, "select_last_epoch", False))
        )
        scheduler = None if fixed_epoch_refit else (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=config.scheduler_factor,
                patience=config.scheduler_patience, min_lr=1e-6,
            )
        )
        shared_dir = os.path.join(
            self.output_root, "prediction_results",
            f"{config.model_type}_shared_training_{timestamp}",
        )
        trainer = ModelTrainer(
            model, self.device, save_prefix=config.model_type,
            save_dir=os.path.join(shared_dir, "model"),
        )
        training_seed = self._seed_random_stream(config.seed, "training")
        print(
            "[Shared training] Reproducibility streams: "
            f"model={model_seed}, training={training_seed}"
        )
        best_model, min_validation_mse, model_path = trainer.train(
            config.epochs, loss_function, optimizer, train_loader,
            validation_loader, scheduler, saveModel=True,
            use_early_stopping=(
                config.early_stopping and not select_last_checkpoint
            ),
            early_stopping_patience=config.early_stopping_patience,
            selection_name=(
                "fixed_refit" if fixed_epoch_refit else "validation"
            ),
            select_last_epoch=select_last_checkpoint,
            checkpoint_min_fraction=float(
                getattr(model, "checkpoint_min_fraction", 0.0)
            ),
        )
        normalization_state_path = self._save_checkpoint_normalization_state(
            model_path, split["normalization_state"]
        )

        results = {}
        for item in configs:
            print(f"\n[Testing shared model] {item.test_bearing}")
            record = self._load_prepared_bearing(
                item.test_bearing, item, channel_selection
            )
            if record["normalization_applied"] != inputs_pre_normalized:
                raise ValueError(
                    "Test bearing uses a different feature normalization path "
                    "from the training bearings"
                )
            normalization_mode = str(
                getattr(item, "normalization_mode", "per_bearing")
                or "per_bearing"
            ).lower()
            if record["normalization_applied"]:
                test_features = record["features"]
            elif normalization_mode in {"train_only", "train"}:
                test_features = DataPipeline.transform_feature_array(
                    record["features"], split["normalization_state"]
                )
            else:
                test_features, _ = self._normalize_one_bearing(
                    record["features"], item
                )
            X_test = self._format_test_inputs(test_features, input_format, item)
            if X_test.shape[1:] != X_train.shape[1:]:
                raise ValueError(
                    f"Test shape {X_test.shape} does not match training shape "
                    f"{X_train.shape} for {item.test_bearing}"
                )
            test_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(
                    torch.as_tensor(X_test, dtype=torch.float32),
                    torch.as_tensor(record["labels"], dtype=torch.float32).unsqueeze(1),
                ), batch_size=item.batch_size, shuffle=False,
            )
            if hasattr(best_model, "set_auxiliary_context"):
                best_model.set_auxiliary_context(
                    self._condition_vector(item.test_bearing, item)
                )
            predictions, true_values, metrics, raw_predictions = self._evaluate_model(
                best_model, test_loader
            )
            exp_dir = os.path.join(
                self.output_root, "prediction_results",
                f"{item.experiment_name}_{timestamp}",
            )
            os.makedirs(exp_dir, exist_ok=True)
            np.savez(
                os.path.join(exp_dir, "predictions.npz"),
                predictions=predictions, raw_predictions=raw_predictions,
                true_values=true_values,
            )
            self._write_shared_metrics(
                exp_dir, item, metrics, total_params, n_features, input_format,
                channel_names, len(y_train), len(y_validation), len(true_values),
                min_validation_mse, model_path, split["validation_bearings"],
                X_train.shape[1],
            )
            self._plot_prediction(predictions, true_values, item, exp_dir)
            results[item.test_bearing] = {
                "metrics": metrics,
                "predictions": predictions,
                "raw_predictions": raw_predictions,
                "true_values": true_values,
                "model_path": model_path,
                "normalization_state_path": normalization_state_path,
                "parameters": total_params,
                "exp_dir": exp_dir,
            }
            print(f"  Test RMSE={metrics['RMSE']:.6f}, results={exp_dir}")
        self.results = results
        return results

    def run_grouped_train_once_test_many(self, configs):
        """Run shared training separately for every distinct training group.

        Ablation matrices contain several operating conditions.  Configs in
        one condition share training bearings and should share one checkpoint;
        configs from different conditions must be trained independently.
        """
        batches = {}
        for config in configs:
            key = (
                config.model_type,
                int(config.seed),
                tuple(config.train_bearings),
                str(getattr(config, "validation_mode", "whole_bearing")),
                tuple(getattr(config, "validation_bearings", []) or []),
                repr(sorted(getattr(config, "model_kwargs", {}).items())),
            )
            batches.setdefault(key, []).append(config)

        all_results = {}
        for batch_configs in batches.values():
            batch_results = self.run_train_once_test_many(batch_configs)
            overlap = set(all_results).intersection(batch_results)
            if overlap:
                raise ValueError(f"Duplicate test bearings across groups: {overlap}")
            all_results.update(batch_results)
        self.results = all_results
        return all_results

    @staticmethod
    def _seed_everything(seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        np.random.seed(seed)
        random.seed(seed)

    @classmethod
    def _random_stream_seed(cls, seed, stream):
        """Derive stable, independent seeds for ablation-critical RNG streams."""

        if stream not in cls._RANDOM_STREAM_OFFSETS:
            raise ValueError(f"Unknown random stream: {stream}")
        modulus = 2**63 - 1
        return (
            int(seed) * 1_000_003 + cls._RANDOM_STREAM_OFFSETS[stream]
        ) % modulus

    @classmethod
    def _make_torch_generator(cls, seed, stream="train_sampling"):
        generator = torch.Generator()
        generator.manual_seed(cls._random_stream_seed(seed, stream))
        return generator

    @classmethod
    def _seed_random_stream(cls, seed, stream):
        """Reset global RNGs for model initialization or stochastic training."""

        stream_seed = cls._random_stream_seed(seed, stream)
        torch.manual_seed(stream_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(stream_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        np.random.seed(stream_seed % (2**32 - 1))
        random.seed(stream_seed)
        return stream_seed

    def _load_prepared_bearing(self, bearing_name, config, channel_selection):
        feature_path = os.path.join(
            config.features_dir, f"{bearing_name}_features.pkl"
        )
        record = DataPipeline.load_bearing_feature_record(feature_path)
        required_denoising = getattr(
            config, "required_denoising_mode", None
        )
        if required_denoising is not None:
            required_denoising = str(required_denoising).lower()
            actual_denoising = str(
                record.get("denoising_mode", "unknown")
            ).lower()
            if actual_denoising != required_denoising:
                raise ValueError(
                    f"Feature provenance mismatch for {bearing_name}: "
                    f"required denoising_mode={required_denoising!r}, "
                    f"record contains {actual_denoising!r}. Re-run STEP2 with "
                    "--denoising-mode none or explicitly allow legacy features."
                )
        features = record["features"]
        labels = record["rul_labels"]
        feature_names = list(record.get("feature_names", FEATURE_NAMES))
        feature_group = str(
            getattr(config, "feature_group", "full") or "full"
        ).lower()
        if feature_group != "full":
            allowed_names = (
                set(TIME_FEATURE_NAMES)
                if feature_group == "time"
                else set(FREQ_FEATURE_NAMES)
                if feature_group == "frequency"
                else None
            )
            if allowed_names is None:
                raise ValueError(
                    "feature_group must be 'full', 'time', or 'frequency'"
                )
            selected = [
                index for index, name in enumerate(feature_names)
                if name in allowed_names
            ]
            expected = (
                len(TIME_FEATURE_NAMES)
                if feature_group == "time"
                else len(FREQ_FEATURE_NAMES)
            )
            if len(selected) != expected:
                raise ValueError(
                    f"Expected {expected} {feature_group} features, "
                    f"found {len(selected)}"
                )
            features = features[..., selected]
            feature_names = [feature_names[index] for index in selected]
        self._validate_feature_shape_for_model(
            features, bearing_name, config.model_type
        )
        stored_input_format = str(record.get("input_format", "")).lower()
        point_level_record = (
            stored_input_format == "point_dual_channel"
            and features.ndim == 3
            and features.shape[1] == 2
        )
        recovered_legacy_windows = False
        if (
            not point_level_record
            and stored_input_format == "dual_channel"
            and features.ndim == 4
            and features.shape[2] == 2
            and int(record.get("stride", 1)) == 1
        ):
            # Migration path for existing STEP2 caches. Stride-one overlapping
            # windows contain the original trajectory exactly, so recover each
            # physical point once before fitting the per-bearing scaler.
            features = self._recover_points_from_windows(features)
            labels = self._linear_rul_labels(len(features))
            point_level_record = True
            recovered_legacy_windows = True
        normalization_applied = False
        if point_level_record:
            features = self._select_input_channels(features, channel_selection)
            features = self._apply_baseline_correction(features, config)
            normalization_mode = str(
                getattr(config, "normalization_mode", "per_bearing")
                or "per_bearing"
            ).lower()
            if normalization_mode in {"per_bearing", "independent"}:
                features, _ = DataPipeline.normalize_point_feature_array(features)
                normalization_applied = True
            elif normalization_mode == "online_expanding":
                features, _ = (
                    DataPipeline.normalize_feature_array_online_expanding(features)
                )
                normalization_applied = True
            elif normalization_mode in {
                "causal_prefix", "prefix_causal", "online_prefix",
            }:
                features, _ = (
                    DataPipeline.normalize_point_feature_array_causal_prefix(
                        features,
                        prefix_count=int(getattr(
                            config, "causal_normalization_prefix_count", 5
                        )),
                    )
                )
                normalization_applied = True
            elif normalization_mode not in {
                "train_only", "train", "none", "no", "false",
            }:
                raise ValueError(
                    f"Unknown normalization_mode={normalization_mode!r}"
                )

            features, labels = DataPipeline.create_windows_from_points(
                features,
                labels,
                window_size=int(getattr(config, "window_size", 10)),
                stride=int(getattr(config, "stride", 1)),
            )
            segment_count = int(getattr(config, "segment_count", 1))
            if segment_count > 1:
                features, labels = DataPipeline.create_multi_segment_sequences(
                    features,
                    labels,
                    segment_count=segment_count,
                    segment_stride=int(getattr(config, "segment_stride", 1)),
                )
        else:
            features, labels = self._prepare_features_for_model(
                features, labels, config
            )
            features = self._select_input_channels(features, channel_selection)
        hold_steps = int(getattr(config, "forecast_hold_steps", 0) or 0)
        if hold_steps > 0:
            features = self._apply_forecast_hold(features, hold_steps)
        if bool(getattr(config, "condition_channels", False)):
            features = self._append_condition_channels(
                features, bearing_name, config
            )
        labels = self._apply_label_mode(labels, config)
        return {
            "features": features,
            "labels": labels,
            "feature_names": feature_names,
            "channel_names": self._selected_channel_names(
                record.get("channel_names"), channel_selection
            ),
            "point_level_record": point_level_record,
            "recovered_legacy_windows": recovered_legacy_windows,
            "normalization_applied": normalization_applied,
        }

    @staticmethod
    def _condition_vector(bearing_name, config):
        features_dir = str(getattr(config, "features_dir", "")).lower()
        if "femto" in features_dir:
            names = sorted(FEMTO_ST_GROUPS)
            condition = infer_femto_st_group(bearing_name)
        else:
            names = sorted(XJTU_CONDITION_BEARINGS)
            condition = infer_condition_from_bearing(bearing_name)
        if condition not in names:
            raise ValueError(
                f"Cannot map bearing {bearing_name!r} to condition {condition!r}"
            )
        vector = np.zeros(len(names), dtype=np.float32)
        vector[names.index(condition)] = 1.0
        return vector

    @staticmethod
    def _append_condition_channels(features, bearing_name, config):
        """Append a three-channel one-hot operating-condition vector.

        Conditions are known metadata (speed/load), not RUL labels.  For
        channel-separated windows the same one-hot vector is repeated for each
        measurement channel so the flattened input contains one copy per
        time step.
        """
        import numpy as np

        features_dir = str(getattr(config, "features_dir", "")).lower()
        if "femto" in features_dir:
            names = sorted(FEMTO_ST_GROUPS)
            condition = infer_femto_st_group(bearing_name)
        else:
            names = sorted(XJTU_CONDITION_BEARINGS)
            condition = infer_condition_from_bearing(bearing_name)
        if condition not in names:
            raise ValueError(
                f"Cannot map bearing {bearing_name!r} to condition {condition!r}"
            )
        index = names.index(condition)
        one_hot = np.zeros((features.shape[0], features.shape[1], len(names)),
                           dtype=features.dtype)
        one_hot[..., index] = 1.0
        if features.ndim == 3:
            return np.concatenate((features, one_hot), axis=-1)
        if features.ndim == 4:
            # Flatten the two measurement channels first and append exactly
            # one condition vector per time step.  Repeating the one-hot per
            # channel creates duplicate constant columns and destabilizes the
            # frontend.
            channels, descriptors = features.shape[2], features.shape[3]
            flattened = features.reshape(
                features.shape[0], features.shape[1], channels * descriptors
            )
            return np.concatenate((flattened, one_hot), axis=-1)
        raise ValueError(
            f"condition_channels supports 3D/4D windows, got {features.shape}"
        )

    @staticmethod
    def _apply_forecast_hold(features, steps):
        """Replace the last ``steps`` samples with the last observed sample.

        This is a strictly causal H-step-ahead protocol: the model never sees
        any sample after ``t-H``, while the label remains the RUL at ``t``.
        Applying the identical transform to every candidate keeps model
        comparisons fair.
        """
        steps = int(steps)
        if steps < 0:
            raise ValueError("forecast_hold_steps must be non-negative")
        if steps == 0:
            return features
        if features.ndim not in (3, 4):
            raise ValueError(
                "forecast_hold_steps supports [N,T,C] and [N,T,channels,"
                f"features] windows, got {features.shape}"
            )
        if steps >= features.shape[1]:
            raise ValueError(
                "forecast_hold_steps must be smaller than the window length"
            )
        held = features[:, -steps - 1 : -steps]
        features = features.copy()
        features[:, -steps:] = held
        return features

    def _format_shared_model_inputs(self, X_train, X_validation,
                                    channel_names, config):
        input_format = self._infer_input_format(X_train)
        if input_format in ("dual_channel", "multi_segment_dual_channel"):
            multi_segment_input = input_format == "multi_segment_dual_channel"
            channel_axis = 2 if X_train.ndim == 4 else 3
            feature_axis = 3 if X_train.ndim == 4 else 4
            channel_names = self._resolve_channel_names(
                X_train.shape[channel_axis], channel_names
            )
            n_features = X_train.shape[channel_axis] * X_train.shape[feature_axis]
            X_train = self._flatten_dual_channel_features(
                X_train, window_stride=config.stride
            )
            X_validation = self._flatten_dual_channel_features(
                X_validation, window_stride=config.stride
            )
            input_format = (
                "chronological_multi_segment_dual_channel"
                if multi_segment_input
                else "flattened_dual_channel"
            )
        else:
            X_train = self._squeeze_single_channel_features(
                X_train, window_stride=config.stride
            )
            X_validation = self._squeeze_single_channel_features(
                X_validation, window_stride=config.stride
            )
            n_features = X_train.shape[-1]
            input_format = "single_channel"
        return (
            X_train, X_validation, input_format, n_features,
            channel_names,
        )

    def _format_test_inputs(self, features, input_format, config):
        if input_format in {
            "flattened_dual_channel",
            "chronological_multi_segment_dual_channel",
        }:
            return self._flatten_dual_channel_features(
                features, window_stride=config.stride
            )
        return self._squeeze_single_channel_features(
            features, window_stride=config.stride
        )

    def _evaluate_model(self, model, test_loader):
        model.eval()
        predictions_list, true_values_list = [], []
        with torch.no_grad():
            for data, label in test_loader:
                data = data.to(self.device)
                if getattr(model, "supports_auxiliary_loss", False):
                    output = model(data, return_aux=True)
                    prediction = output["prediction"]
                else:
                    prediction = model(data)
                predictions_list.append(prediction.cpu().numpy())
                true_values_list.append(label.numpy())
        predictions = np.concatenate(predictions_list).flatten()
        true_values = np.concatenate(true_values_list).flatten()
        raw_predictions = predictions.copy()
        if hasattr(model, "postprocess_trajectory_predictions"):
            predictions = model.postprocess_trajectory_predictions(predictions)
        mask_mape = true_values > 0.05
        mape = (
            float(np.mean(np.abs(
                (true_values[mask_mape] - predictions[mask_mape])
                / true_values[mask_mape]
            )) * 100)
            if np.any(mask_mape) else float("nan")
        )
        errors = predictions - true_values
        metrics = {
            "MSE": float(mean_squared_error(true_values, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(true_values, predictions))),
            "MAE": float(mean_absolute_error(true_values, predictions)),
            "R2": float(r2_score(true_values, predictions)),
            "MAPE": mape,
            "Score": float(np.sum(np.where(
                errors < 0, np.exp(-errors / 13) - 1,
                np.exp(errors / 10) - 1,
            ))),
        }
        if not np.array_equal(raw_predictions, predictions):
            metrics.update({
                "trajectory_projection_raw_RMSE": float(
                    np.sqrt(mean_squared_error(true_values, raw_predictions))
                ),
                "trajectory_projection_adjustment_RMS": float(
                    np.sqrt(np.mean((predictions - raw_predictions) ** 2))
                ),
            })
        if hasattr(model, "get_koopman_diagnostics"):
            metrics.update(model.get_koopman_diagnostics())
        return predictions, true_values, metrics, raw_predictions

    @staticmethod
    def _write_shared_metrics(exp_dir, config, metrics, total_params, n_features,
                              input_format, channel_names, n_train, n_validation,
                              n_test, min_validation_mse, model_path,
                              validation_bearings, effective_sequence_length):
        with open(os.path.join(exp_dir, "metrics.txt"), "w") as file:
            file.write(f"Experiment: {config.experiment_name}\n")
            file.write(f"Test bearing: {config.test_bearing}\n")
            file.write(f"Train bearings: {config.train_bearings}\n")
            file.write("Shared training: True\n")
            file.write(f"Model: {config.model_type}\n")
            file.write(f"Model kwargs: {config.model_kwargs}\n")
            file.write(f"Shared model path: {model_path}\n")
            file.write(f"Parameters: {total_params:,}\n")
            file.write(f"Features: {n_features}\n\n")
            file.write(f"Input format: {input_format}\n")
            file.write(
                f"Effective sequence length: {effective_sequence_length}\n"
            )
            file.write("Multi-segment unfolding: chronological overlap deduplication\n")
            file.write(f"Normalization mode: {config.normalization_mode}\n")
            file.write(
                "Required denoising mode: "
                f"{getattr(config, 'required_denoising_mode', None)}\n"
            )
            validation_mode = ExperimentRunner._validation_mode(config)
            file.write(f"Validation mode: {validation_mode}\n")
            file.write(f"Validation bearings: {validation_bearings}\n")
            if validation_mode == "whole_bearing":
                optimization_bearings = [
                    bearing
                    for bearing in config.train_bearings
                    if bearing not in set(validation_bearings)
                ]
                file.write(f"Optimization bearings: {optimization_bearings}\n")
            if validation_mode in {
                "random_window", "blocked_window", "phase_blocked_window"
            }:
                file.write(f"Validation ratio: {config.val_ratio}\n")
            if validation_mode in {"blocked_window", "phase_blocked_window"}:
                validation_gap = getattr(config, "validation_gap", None)
                if validation_gap is None:
                    validation_gap = max(int(config.window_size) - 1, 0)
                file.write(f"Validation gap: {validation_gap}\n")
            file.write(f"Train samples: {n_train}\n")
            file.write(f"Validation samples: {n_validation}\n")
            file.write(f"Test samples: {n_test}\n")
            file.write(f"Best validation MSE: {min_validation_mse:.6f}\n")
            file.write(f"Channels: {channel_names}\n\n")
            for key, value in metrics.items():
                file.write(f"{key}: {value:.6f}\n")

    def run_single(self, config, timestamp=None):
        """
        Run a single leave-one-out experiment.

        Args:
            config: ExperimentConfig
            timestamp: timestamp used for the save path

        Returns:
            result_dict: contains metrics, predictions, true_values, etc.
        """
        self._validate_study_population(config)
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        np.random.seed(config.seed)

        # 1. Load per-bearing features and build the multi-segment rolling inputs
        print("\n[1/5] Loading bearing features...")
        print(f"  Normalization mode: {config.normalization_mode}")
        print(
            f"  Baseline correction: {config.baseline_correction} "
            f"(first {config.baseline_window_count} windows)"
        )
        print(f"  Label mode: {config.label_mode}")
        channel_selection = self._normalize_channel_selection(
            getattr(config, "channel_selection", "both")
        )
        print(f"  Channel selection: {channel_selection}")
        print(f"  Balanced sampling: {config.balanced_sampling}")
        if config.balanced_sampling:
            print(f"  Late sample weight: {config.late_sample_weight}")
        print(
            f"  Segment input: count={config.segment_count}, "
            f"stride={config.segment_stride}"
        )
        train_features_list = []
        train_labels_list = []
        train_group_ids_list = []
        train_normalization_flags = []
        channel_names = None

        for group_idx, bearing_name in enumerate(config.train_bearings):
            feature_record = self._load_prepared_bearing(
                bearing_name, config, channel_selection
            )
            features = feature_record["features"]
            labels = feature_record["labels"]

            train_features_list.append(features)
            train_labels_list.append(labels)
            train_normalization_flags.append(
                feature_record["normalization_applied"]
            )
            train_group_ids_list.append(np.full(len(labels), group_idx, dtype=np.int64))
            if channel_names is None:
                channel_names = self._selected_channel_names(
                    feature_record.get("channel_names"), channel_selection
                )
            print(f"  {bearing_name}: {features.shape}")

        if len(set(train_normalization_flags)) != 1:
            raise ValueError(
                "Training bearings mix point-level and legacy normalization paths"
            )
        inputs_pre_normalized = train_normalization_flags[0]
        if inputs_pre_normalized:
            print(
                "  Normalization order: unique bearing points -> per-bearing "
                "channel scaling -> model windows"
            )

        test_record = self._load_prepared_bearing(
            config.test_bearing, config, channel_selection
        )
        test_features = test_record["features"]
        test_labels = test_record["labels"]
        if test_record["normalization_applied"] != inputs_pre_normalized:
            raise ValueError(
                "Test bearing uses a different feature normalization path "
                "from the training bearings"
            )
        if channel_names is None:
            channel_names = self._selected_channel_names(
                test_record.get("channel_names"), channel_selection
            )
        print(f"  {config.test_bearing} (test): {test_features.shape}")

        split = self._partition_training_bearings(
            config.train_bearings,
            train_features_list,
            train_labels_list,
            config,
            inputs_pre_normalized=inputs_pre_normalized,
        )
        normalized_train = split["train_features"]
        normalized_validation = split["validation_features"]
        optimization_labels_list = split["train_labels"]
        validation_labels_list = split["validation_labels"]
        optimization_group_ids_list = split["train_group_ids"]
        train_bearing_names = split["train_bearings"]
        validation_bearing_names = split["validation_bearings"]

        mode = (config.normalization_mode or "per_bearing").lower()
        if test_record["normalization_applied"]:
            pass
        elif mode in {
            "per_bearing", "independent", "causal_prefix",
            "prefix_causal", "online_prefix", "online_expanding",
        }:
            test_features, _ = self._normalize_one_bearing(test_features, config)
        elif mode in {"train_only", "train"}:
            test_features = DataPipeline.transform_feature_array(
                test_features, split["normalization_state"]
            )

        X_train = np.vstack(normalized_train)
        X_validation = np.vstack(normalized_validation)
        y_train = np.hstack(optimization_labels_list)
        y_validation = np.hstack(validation_labels_list)
        train_group_ids = np.hstack(optimization_group_ids_list)
        X_test = test_features
        y_test = test_labels
        (
            X_train,
            X_validation,
            input_format,
            n_features,
            channel_names,
        ) = self._format_shared_model_inputs(
            X_train, X_validation, channel_names, config
        )
        X_test = self._format_test_inputs(X_test, input_format, config)
        if X_test.shape[1:] != X_train.shape[1:]:
            raise ValueError(
                f"Test shape {X_test.shape} does not match training shape {X_train.shape}"
            )

        seq_len_data = self._effective_sequence_length(X_train)
        print(
            f"  Combined train: {X_train.shape}, validation: {X_validation.shape}, "
            f"test: {X_test.shape}"
        )
        print(
            f"  Effective sequence length: {seq_len_data}, Features per step: {n_features}"
        )
        if channel_names:
            print(f"  Channels: {channel_names}, input_format={input_format}")

        # 2. Create DataLoaders (already normalized, skip the global scaler)
        print("\n[2/5] Creating DataLoaders...")
        noise_std = float(getattr(config, "train_noise_std", 0.0) or 0.0)
        if noise_std > 0.0:
            noise_rng = np.random.default_rng(config.seed + 7919)
            noisy = X_train + noise_rng.normal(
                0.0, noise_std, size=X_train.shape
            ).astype(X_train.dtype)
            X_train = np.concatenate((X_train, noisy), axis=0)
            y_train = np.concatenate((y_train, y_train), axis=0)
            train_group_ids = np.concatenate(
                (train_group_ids, train_group_ids), axis=0
            )
            if train_conditions is not None:
                train_conditions = np.concatenate(
                    (train_conditions, train_conditions), axis=0
                )
            print(f"  Train noise augmentation: std={noise_std}, doubled data")
        if bool(getattr(config, "condition_mixup", False)):
            if train_conditions is None:
                raise ValueError("condition_mixup requires condition metadata")
            alpha = float(getattr(config, "condition_mixup_alpha", 0.4))
            ratio = float(getattr(config, "condition_mixup_ratio", 0.5))
            cond_ids = np.argmax(train_conditions, axis=1)
            rng = np.random.default_rng(config.seed + 104729)
            mixed_x, mixed_y = [], []
            for a in range(train_conditions.shape[1]):
                for b in range(a + 1, train_conditions.shape[1]):
                    ia = np.flatnonzero(cond_ids == a)
                    ib = np.flatnonzero(cond_ids == b)
                    n = int(min(len(ia), len(ib)) * ratio)
                    if n <= 0:
                        continue
                    xa = X_train[rng.choice(ia, n, replace=True)]
                    xb = X_train[rng.choice(ib, n, replace=True)]
                    lam = rng.beta(alpha, alpha, size=(n, 1, 1)).astype(X_train.dtype)
                    mixed_x.append(lam * xa + (1.0 - lam) * xb)
                    mixed_y.append(lam.reshape(n) * y_train[rng.choice(ia, n, replace=True)] + (1.0 - lam.reshape(n)) * y_train[rng.choice(ib, n, replace=True)])
            if mixed_x:
                extra_x = np.concatenate(mixed_x, axis=0)
                extra_y = np.concatenate(mixed_y, axis=0)
                X_train = np.concatenate((X_train, extra_x), axis=0)
                y_train = np.concatenate((y_train, extra_y), axis=0)
                next_group = int(train_group_ids.max()) + 1
                train_group_ids = np.concatenate(
                    (train_group_ids, np.full(len(extra_y), next_group, dtype=train_group_ids.dtype))
                )
                print(f"  Condition mixup: added {len(extra_y)} samples")
                # Mixed windows have no single condition; do not append the
                # pre-mixup condition matrix to the auxiliary context.
                train_conditions = None
        sample_weights = None
        if config.balanced_sampling:
            sample_weights = self._make_balanced_sample_weights(
                train_group_ids, y_train, config
            )
        if bool(getattr(config, "condition_balanced", False)):
            if train_conditions is None:
                raise ValueError("condition_balanced requires condition metadata")
            condition_ids = np.argmax(train_conditions, axis=1)
            counts = np.bincount(condition_ids, minlength=train_conditions.shape[1])
            per_window = 1.0 / (
                train_conditions.shape[1] * counts[condition_ids]
            )
            per_window = per_window / np.mean(per_window)
            if sample_weights is None:
                sample_weights = per_window.astype(np.float64)
            else:
                sample_weights = (
                    np.asarray(sample_weights, dtype=np.float64) * per_window
                )
            print(
                "  Condition-balanced sampling: counts="
                f"{counts.tolist()}"
            )
            print("  Applied bearing-balanced weighted sampling.")
        train_loader, validation_loader, _ = DataPipeline.create_dataloaders(
            X_train,
            y_train,
            X_validation,
            y_validation,
            batch_size=config.batch_size,
            normalize=False,
            sample_weights=sample_weights,
            sampling_generator=self._make_torch_generator(
                config.seed, "train_sampling"
            ),
            train_extra=self._bearing_label_declines(
                train_labels_list, train_group_ids
            ),
        )
        if str(getattr(config, "validation_aggregation", "sample")).lower() == "macro_bearing":
            validation_loader = self._macro_validation_loader(
                X_validation,
                y_validation,
                validation_labels_list,
                config.batch_size,
            )
            print("  Validation selection metric: macro MSE across bearings.")
        test_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.as_tensor(X_test, dtype=torch.float32),
                torch.as_tensor(y_test, dtype=torch.float32).unsqueeze(1),
            ),
            batch_size=config.batch_size,
            shuffle=False,
        )

        first_batch = next(iter(train_loader))
        first_batch_X = first_batch[0]
        model_segment_count = None
        model_segment_len = None
        if first_batch_X.ndim == 5:
            segment_count = first_batch_X.shape[1]
            segment_len = first_batch_X.shape[2]
            n_channels = first_batch_X.shape[3]
            enc_in = first_batch_X.shape[4]
            seq_len = segment_count * segment_len
            enc_in = n_channels * enc_in
            model_segment_count = segment_count
            model_segment_len = segment_len
            print(
                f"  Input shape: [batch, {segment_count}, {segment_len}, "
                f"{n_channels}, {first_batch_X.shape[4]}] -> "
                f"model seq_len={seq_len}, enc_in={enc_in}"
            )
        elif first_batch_X.ndim == 4:
            seq_len = first_batch_X.shape[1]
            n_channels = first_batch_X.shape[2]
            enc_in = first_batch_X.shape[3]
            print(f"  Input shape: [batch, {seq_len}, {n_channels}, {enc_in}]")
        else:
            seq_len = first_batch_X.shape[1]
            n_channels = None
            enc_in = first_batch_X.shape[-1]
            print(f"  Input shape: [batch, {seq_len}, {enc_in}]")

        # 3. Create the model and train
        exp_dir = os.path.join(
            self.output_root,
            "prediction_results",
            f"{config.experiment_name}_{timestamp}",
        )
        os.makedirs(exp_dir, exist_ok=True)

        print(f"\n[3/5] Training {config.model_type} model (epochs={config.epochs})...")
        configs_model = ModelConfig(
            seq_len=seq_len,
            enc_in=enc_in,
            pred_len=1,
            model_type=config.model_type,
        )
        if n_channels is not None:
            configs_model.n_channels = n_channels
        if model_segment_count is not None:
            configs_model.segment_count = model_segment_count
            configs_model.segment_len = model_segment_len
        for key, value in getattr(config, "model_kwargs", {}).items():
            setattr(configs_model, key, value)
        learning_rate = (
            config.learning_rate
            if config.learning_rate is not None
            else getattr(configs_model, "learning_rate", 5e-5)
        )
        model_seed = self._seed_random_stream(
            getattr(config, "model_init_seed", None) or config.seed,
            "model_initialization",
        )
        model = ModelFactory.create_model(config.model_type, configs_model)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Model: {model.get_model_name()}, Parameters: {total_params:,}")
        print(f"  Learning rate: {learning_rate}")

        loss_function = nn.MSELoss()
        optimizer = self._build_optimizer(
            model, learning_rate, config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
            min_lr=1e-6,
        )

        save_dir = os.path.join(exp_dir, "model")
        trainer = ModelTrainer(
            model, self.device, save_prefix=config.model_type, save_dir=save_dir
        )
        training_seed = self._seed_random_stream(config.seed, "training")
        print(
            "  Reproducibility streams: "
            f"model={model_seed}, training={training_seed}"
        )
        best_model, min_mse, model_path = trainer.train(
            config.epochs,
            loss_function,
            optimizer,
            train_loader,
            validation_loader,
            scheduler,
            saveModel=True,
            use_early_stopping=config.early_stopping,
            early_stopping_patience=config.early_stopping_patience,
            selection_name="validation",
        )
        normalization_state_path = self._save_checkpoint_normalization_state(
            model_path, split["normalization_state"]
        )

        # 4. Evaluation

        print("\n[4/5] Evaluating...")
        predictions, true_values, auxiliary_metrics, raw_predictions = self._evaluate_model(
            best_model, test_loader
        )

        # Compute metrics (MAPE is only computed on samples with true_value > 0.05
        # to avoid dividing by values close to zero)
        mask_mape = true_values > 0.05
        if np.sum(mask_mape) > 0:
            mape = float(
                np.mean(
                    np.abs(
                        (true_values[mask_mape] - predictions[mask_mape])
                        / true_values[mask_mape]
                    )
                )
                * 100
            )
        else:
            mape = float("nan")

        # PHM-style asymmetric Score: late predictions are penalized more heavily
        errors = predictions - true_values
        score = float(
            np.sum(
                np.where(
                    errors < 0,
                    np.exp(-errors / 13) - 1,
                    np.exp(errors / 10) - 1,
                )
            )
        )

        metrics = {
            "MSE": float(mean_squared_error(true_values, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(true_values, predictions))),
            "MAE": float(mean_absolute_error(true_values, predictions)),
            "R2": float(r2_score(true_values, predictions)),
            "MAPE": mape,
            "Score": score,
        }
        metrics.update(
            {
                key: value
                for key, value in auxiliary_metrics.items()
                if key not in metrics
            }
        )

        print("\n  Test Metrics:")
        for k, v in metrics.items():
            print(f"    {k}: {v:.6f}")

        # Save predictions
        np.savez(
            os.path.join(exp_dir, "predictions.npz"),
            predictions=predictions,
            raw_predictions=raw_predictions,
            true_values=true_values,
        )

        # Save metrics
        with open(os.path.join(exp_dir, "metrics.txt"), "w") as f:
            f.write(f"Experiment: {config.experiment_name}\n")
            f.write(f"Test bearing: {config.test_bearing}\n")
            f.write(f"Train bearings: {config.train_bearings}\n")
            f.write(f"Model: {config.model_type}\n")
            if getattr(config, "model_kwargs", {}):
                f.write(f"Model kwargs: {config.model_kwargs}\n")
            f.write(f"Parameters: {total_params:,}\n")
            f.write(f"Features: {n_features}\n\n")
            f.write(f"Input format: {input_format}\n")
            f.write(f"Effective sequence length: {seq_len}\n")
            f.write("Multi-segment unfolding: chronological overlap deduplication\n")
            f.write(f"Segment count: {config.segment_count}\n")
            f.write(f"Segment stride: {config.segment_stride}\n")
            f.write(f"Normalization mode: {config.normalization_mode}\n")
            f.write(
                "Required denoising mode: "
                f"{getattr(config, 'required_denoising_mode', None)}\n"
            )
            f.write(f"Baseline correction: {config.baseline_correction}\n")
            f.write(f"Baseline window count: {config.baseline_window_count}\n")
            f.write(f"Label mode: {config.label_mode}\n")
            f.write(f"Channel selection: {channel_selection}\n")
            f.write(f"Balanced sampling: {config.balanced_sampling}\n")
            f.write(f"Late sample weight: {config.late_sample_weight}\n")
            f.write(f"Early stopping: {config.early_stopping}\n")
            f.write(f"Early stopping patience: {config.early_stopping_patience}\n")
            f.write(f"Validation mode: {split['validation_mode']}\n")
            f.write(f"Validation bearings: {validation_bearing_names}\n")
            f.write(f"Optimization bearings: {train_bearing_names}\n")
            if split["validation_mode"] == "random_window":
                f.write(
                    f"Validation split: random {config.val_ratio:.0%} "
                    "per training bearing\n"
                )
            if split["validation_mode"] == "blocked_window":
                validation_gap = getattr(config, "validation_gap", None)
                if validation_gap is None:
                    validation_gap = max(int(config.window_size) - 1, 0)
                f.write(
                    f"Validation split: chronological tail "
                    f"{config.val_ratio:.0%} per training bearing\n"
                )
                f.write(f"Validation gap: {validation_gap}\n")
            if split["validation_mode"] == "phase_blocked_window":
                validation_gap = getattr(config, "validation_gap", None)
                if validation_gap is None:
                    validation_gap = max(int(config.window_size) - 1, 0)
                f.write(
                    "Validation split: two guarded blocks across life phases "
                    f"({config.val_ratio:.0%} total per training bearing)\n"
                )
                f.write(f"Validation gap: {validation_gap}\n")
            f.write(f"Train samples: {len(y_train)}\n")
            f.write(f"Validation samples: {len(y_validation)}\n")
            f.write(f"Best validation MSE: {min_mse:.6f}\n")
            f.write("Test used for scheduler/early stopping: False\n")
            if channel_names:
                f.write(f"Channels: {channel_names}\n")
            f.write("\n")
            for k, v in metrics.items():
                f.write(f"{k}: {v:.6f}\n")

        # Save the prediction comparison figure.
        self._plot_prediction(predictions, true_values, config, exp_dir)

        result = {
            "metrics": metrics,
            "predictions": predictions,
            "raw_predictions": raw_predictions,
            "true_values": true_values,
            "model_path": model_path,
            "normalization_state_path": normalization_state_path,
            "parameters": total_params,
            "exp_dir": exp_dir,
        }

        print(f"\nExperiment {config.experiment_name} complete!")
        print(f"Results saved to: {exp_dir}")
        return result

    @staticmethod
    def _apply_label_mode(labels, config):
        mode = (getattr(config, "label_mode", "effective_life") or "raw").lower()
        labels = np.asarray(labels, dtype=np.float32).reshape(-1)
        if mode in ("raw", "original", "none"):
            return labels
        if mode in (
            "window_normalized", "window", "effective_life",
            "effective", "renormalized",
        ):
            return ExperimentRunner._linear_rul_labels(len(labels))
        raise ValueError(
            f"Unknown label_mode='{config.label_mode}'. "
            "Use window_normalized or raw."
        )

    @staticmethod
    def _bearing_label_declines(labels_list, group_ids):
        """Return the bearing-level normalized-RUL decline for each window."""

        declines = [
            1.0 / float(max(len(labels) - 1, 1))
            for labels in labels_list
        ]
        groups = np.asarray(group_ids, dtype=np.int64).reshape(-1)
        return np.asarray(
            [
                declines[int(group)] if 0 <= int(group) < len(declines) else 0.0
                for group in groups
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _make_balanced_sample_weights(group_ids, labels=None, config=None):
        group_ids = np.asarray(group_ids, dtype=np.int64)
        unique_groups, counts = np.unique(group_ids, return_counts=True)
        count_map = dict(zip(unique_groups.tolist(), counts.tolist()))
        weights = np.array(
            [1.0 / count_map[group_id] for group_id in group_ids],
            dtype=np.float64,
        )
        if labels is not None:
            late_weight = float(getattr(config, "late_sample_weight", 0.0))
            labels = np.asarray(labels, dtype=np.float64).reshape(-1)
            weights *= 1.0 + late_weight * np.square(np.clip(1.0 - labels, 0.0, 1.0))
        weights *= len(weights) / np.sum(weights)
        return weights

    @staticmethod
    def _macro_validation_loader(
        features, labels, label_groups, batch_size
    ):
        group_ids = np.hstack(
            [
                np.full(len(group_labels), group_id, dtype=np.int64)
                for group_id, group_labels in enumerate(label_groups)
            ]
        )
        if len(group_ids) != len(labels):
            raise ValueError("Validation group IDs and labels must align")
        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.as_tensor(features, dtype=torch.float32),
                torch.as_tensor(labels, dtype=torch.float32).unsqueeze(1),
                torch.as_tensor(group_ids, dtype=torch.long),
            ),
            batch_size=batch_size,
            shuffle=False,
        )

    @staticmethod
    def _prepare_features_for_model(features, labels, config):
        point_level_input = int(getattr(config, "window_size", 1)) == 1
        segment_count = int(getattr(config, "segment_count", 1))
        segment_stride = int(getattr(config, "segment_stride", 1))

        if point_level_input and segment_count > 1:
            if (
                features.ndim == 4
                and features.shape[1] == segment_count
                and features.shape[2] == 2
            ):
                features = ExperimentRunner._apply_baseline_correction(
                    features, config
                )
                return features.astype(np.float32), labels.astype(np.float32)

            if (
                features.ndim == 5
                and features.shape[1] == segment_count
                and features.shape[2] == 1
                and features.shape[3] == 2
            ):
                features = np.squeeze(features, axis=2)
                features = ExperimentRunner._apply_baseline_correction(
                    features, config
                )
                return features.astype(np.float32), labels.astype(np.float32)

            point_features, point_labels = ExperimentRunner._to_point_sequence(
                features, labels, config
            )
            point_features = ExperimentRunner._apply_baseline_correction(
                point_features, config
            )
            segmented, segmented_labels = DataPipeline.create_multi_segment_sequences(
                point_features,
                point_labels,
                segment_count=segment_count,
                segment_stride=segment_stride,
            )
            return segmented.astype(np.float32), segmented_labels.astype(np.float32)

        features = ExperimentRunner._apply_baseline_correction(features, config)
        return ExperimentRunner._ensure_segmented_features(features, labels, config)

    @staticmethod
    def _to_point_sequence(features, labels, config):
        if features.ndim == 3 and features.shape[1] == 2:
            return features.astype(np.float32), labels.astype(np.float32)

        if features.ndim == 4 and features.shape[2] == 2:
            point_features = ExperimentRunner._recover_points_from_windows(features)
            point_labels = ExperimentRunner._linear_rul_labels(point_features.shape[0])
            return point_features, point_labels

        if features.ndim == 5 and features.shape[3] == 2:
            point_features = ExperimentRunner._recover_points_from_segment_windows(
                features
            )
            point_labels = ExperimentRunner._linear_rul_labels(point_features.shape[0])
            return point_features, point_labels

        raise ValueError(
            f"Cannot convert feature shape {features.shape} to point-level "
            "[samples, 2, features] sequence."
        )

    @staticmethod
    def _recover_points_from_windows(features):
        first_window = features[0]
        if features.shape[0] == 1:
            return first_window.astype(np.float32)
        tail_points = features[1:, -1, :, :]
        return np.concatenate([first_window, tail_points], axis=0).astype(np.float32)

    @staticmethod
    def _recover_points_from_segment_windows(features):
        n_samples, segment_count, window_size, _, _ = features.shape
        points = [features[0, 0]]
        for seg_idx in range(1, segment_count):
            points.append(features[0, seg_idx, -1][None, ...])
        if n_samples > 1:
            points.append(features[1:, -1, -1, :, :])
        return np.concatenate(points, axis=0).astype(np.float32)

    @staticmethod
    def _linear_rul_labels(n_points):
        if n_points <= 1:
            return np.ones(n_points, dtype=np.float32)
        positions = np.arange(n_points, dtype=np.float32)
        return 1.0 - positions / float(n_points - 1)

    @staticmethod
    def _apply_baseline_correction(features, config):
        mode = (getattr(config, "baseline_correction", "none") or "none").lower()
        if mode in ("none", "no", "false"):
            return features.astype(np.float32)

        if mode not in {"initial_delta", "causal_initial_delta"}:
            raise ValueError(
                f"Unknown baseline_correction='{config.baseline_correction}'. "
                "Use initial_delta, causal_initial_delta, or none."
            )

        count = int(getattr(config, "baseline_window_count", 5))
        count = max(1, min(count, features.shape[0]))

        def baseline_from_prefix(prefix):
            if prefix.ndim == 3:
                if prefix.shape[1] == 2:
                    return prefix.mean(axis=0, keepdims=True)
                return prefix.mean(axis=(0, 1), keepdims=True)
            if prefix.ndim == 4:
                return prefix.mean(axis=(0, 1), keepdims=True)
            if prefix.ndim == 5:
                return prefix.mean(axis=(0, 1, 2), keepdims=True)
            raise ValueError(
                f"Unsupported feature shape for baseline correction: {prefix.shape}"
            )

        if mode == "causal_initial_delta":
            corrected = np.empty_like(features, dtype=np.float32)
            for sample_index in range(count):
                online_baseline = baseline_from_prefix(
                    features[: sample_index + 1]
                )
                corrected[sample_index] = (
                    features[sample_index : sample_index + 1] - online_baseline
                )[0]
            frozen_baseline = baseline_from_prefix(features[:count])
            if count < features.shape[0]:
                corrected[count:] = features[count:] - frozen_baseline
            return corrected.astype(np.float32)

        if features.ndim == 3:
            if features.shape[1] == 2:
                baseline = features[:count].mean(axis=0, keepdims=True)
            else:
                baseline = features[:count].mean(axis=(0, 1), keepdims=True)
        elif features.ndim == 4:
            baseline = features[:count].mean(axis=(0, 1), keepdims=True)
        elif features.ndim == 5:
            baseline = features[:count].mean(axis=(0, 1, 2), keepdims=True)
        else:
            raise ValueError(
                f"Unsupported feature shape for baseline correction: {features.shape}"
            )

        return (features - baseline).astype(np.float32)

    @staticmethod
    def _ensure_segmented_features(features, labels, config):
        segment_count = int(getattr(config, "segment_count", 1))
        segment_stride = int(getattr(config, "segment_stride", 1))
        point_level_input = int(getattr(config, "window_size", 1)) == 1
        if segment_count <= 1:
            return features.astype(np.float32), labels.astype(np.float32)

        if features.ndim == 5:
            if point_level_input:
                point_features = features[:, :, -1, :, :]
                if point_features.shape[1] != segment_count:
                    raise ValueError(
                        f"Feature file already contains {point_features.shape[1]} "
                        f"segments, but config requests {segment_count}."
                    )
                return point_features.astype(np.float32), labels.astype(np.float32)
            if features.shape[1] != segment_count:
                raise ValueError(
                    f"Feature file already contains {features.shape[1]} segments, "
                    f"but config requests {segment_count}."
                )
            return features.astype(np.float32), labels.astype(np.float32)

        if point_level_input and features.ndim == 4 and features.shape[2] == 2:
            if features.shape[1] == segment_count:
                return features.astype(np.float32), labels.astype(np.float32)
            features = features[:, -1, :, :]

        if features.ndim not in (3, 4):
            raise ValueError(
                f"Cannot create multi-segment samples from shape {features.shape}"
            )

        segmented, segmented_labels = DataPipeline.create_multi_segment_sequences(
            features,
            labels,
            segment_count=segment_count,
            segment_stride=segment_stride,
        )
        return segmented.astype(np.float32), segmented_labels.astype(np.float32)

    @staticmethod
    def _normalize_feature_sets(train_features_list, test_features, normalization_mode):
        mode = (normalization_mode or "joint_train_test").lower()

        if mode in ("none", "no", "false"):
            print("  Normalization skipped.")
            return train_features_list, test_features.astype(np.float32), None

        if mode in ("joint_train_test", "joint", "combined"):
            normalized_arrays, scaler = DataPipeline.normalize_joint_feature_arrays(
                [*train_features_list, test_features]
            )
            print(
                "  Applied joint train+test StandardScaler.fit_transform "
                "(split back after normalization)."
            )
            return normalized_arrays[:-1], normalized_arrays[-1], scaler

        if mode in ("per_bearing", "independent"):
            normalized_train = []
            scalers = []
            for features in train_features_list:
                normalized, scaler = DataPipeline.normalize_feature_array(features)
                normalized_train.append(normalized)
                scalers.append(scaler)
            normalized_test, test_scaler = DataPipeline.normalize_feature_array(
                test_features
            )
            print("  Applied per-bearing StandardScaler normalization.")
            return normalized_train, normalized_test, [*scalers, test_scaler]

        if mode == "online_expanding":
            normalized_train = [
                DataPipeline.normalize_feature_array_online_expanding(features)[0]
                for features in train_features_list
            ]
            normalized_test, _ = (
                DataPipeline.normalize_feature_array_online_expanding(test_features)
            )
            print("  Applied online expanding normalization.")
            return normalized_train, normalized_test, [None] * (len(normalized_train) + 1)

        if mode in ("causal_prefix", "prefix_causal", "online_prefix"):
            normalized_train = []
            scalers = []
            prefix_count = 5
            for features in train_features_list:
                normalized, scaler = (
                    DataPipeline.normalize_feature_array_causal_prefix(
                        features, prefix_count=prefix_count
                    )
                )
                normalized_train.append(normalized)
                scalers.append(scaler)
            normalized_test, test_scaler = (
                DataPipeline.normalize_feature_array_causal_prefix(
                    test_features, prefix_count=prefix_count
                )
            )
            print("  Applied causal-prefix StandardScaler normalization.")
            return normalized_train, normalized_test, [*scalers, test_scaler]

        if mode in ("train_only", "train"):
            X_train = np.vstack(train_features_list)
            X_train, X_test, scaler = DataPipeline._normalize_train_test_features(
                X_train, test_features
            )
            sizes = [features.shape[0] for features in train_features_list]
            normalized_train = []
            start = 0
            for size in sizes:
                end = start + size
                normalized_train.append(X_train[start:end])
                start = end
            print(
                "  Applied train-only StandardScaler.fit on train, transform on test."
            )
            return normalized_train, X_test, scaler

        raise ValueError(
            f"Unknown normalization_mode='{normalization_mode}'. "
            "Use joint_train_test, train_only, per_bearing, causal_prefix, or none."
        )

    @staticmethod
    def _validation_mode(config):
        mode = str(getattr(config, "validation_mode", "whole_bearing")).lower()
        aliases = {
            "whole": "whole_bearing",
            "bearing": "whole_bearing",
            "random": "random_window",
            "window": "random_window",
            "blocked": "blocked_window",
            "block": "blocked_window",
            "chronological": "blocked_window",
            "temporal_block": "blocked_window",
            "contiguous_window": "blocked_window",
            "phase_blocked": "phase_blocked_window",
            "phase": "phase_blocked_window",
            "stratified_blocked": "phase_blocked_window",
            "full_refit": "full_training_fixed_epoch",
            "fixed_epoch_refit": "full_training_fixed_epoch",
        }
        mode = aliases.get(mode, mode)
        if mode not in {
            "whole_bearing", "random_window", "blocked_window",
            "phase_blocked_window", "full_training_fixed_epoch",
        }:
            raise ValueError(
                "validation_mode must be 'whole_bearing', 'random_window', "
                "'blocked_window', 'phase_blocked_window', or "
                "'full_training_fixed_epoch'"
            )
        return mode

    @classmethod
    def _resolve_validation_bearings(cls, bearing_names, config):
        bearing_names = list(bearing_names)
        if cls._validation_mode(config) != "whole_bearing":
            return []
        requested = list(getattr(config, "validation_bearings", []) or [])
        validation_bearings = requested or [bearing_names[-1]]
        if len(set(validation_bearings)) != len(validation_bearings):
            raise ValueError("validation_bearings contains duplicates")
        unknown = [name for name in validation_bearings if name not in bearing_names]
        if unknown:
            raise ValueError(
                f"Validation bearings are not in train_bearings: {unknown}"
            )
        if len(validation_bearings) >= len(bearing_names):
            raise ValueError(
                "Whole-bearing validation must leave at least one optimization bearing"
            )
        return validation_bearings

    def _partition_training_bearings(
        self, bearing_names, features_list, labels_list, config,
        inputs_pre_normalized=False,
    ):
        """Create leakage-safe optimization and validation bearing collections."""
        bearing_names = list(bearing_names)
        if not (
            len(bearing_names) == len(features_list) == len(labels_list)
        ):
            raise ValueError("Bearing names, features, and labels must align")
        if len(bearing_names) < 2:
            raise ValueError(
                "At least two training bearings are required for validation"
            )

        validation_mode = self._validation_mode(config)
        normalization_mode = (
            getattr(config, "normalization_mode", "per_bearing") or "per_bearing"
        ).lower()
        if normalization_mode not in {
            "per_bearing", "independent", "causal_prefix", "prefix_causal",
            "online_prefix", "online_expanding", "train_only", "train", "none", "no", "false"
        }:
            raise ValueError(
                "Validation-based training supports normalization_mode "
                "'train_only', 'per_bearing', 'causal_prefix', or 'none'."
            )
        if inputs_pre_normalized:
            if normalization_mode not in {
                "per_bearing", "independent", "causal_prefix",
                "prefix_causal", "online_prefix", "online_expanding",
            }:
                raise ValueError(
                    "Pre-normalized point features are incompatible with "
                    f"normalization_mode={normalization_mode!r}"
                )
            # Point-level records have already been standardized before their
            # overlapping windows were created. Never fit a second scaler to
            # optimization/validation windows.
            normalization_mode = "none"

        train_features, validation_features = [], []
        train_labels, validation_labels = [], []
        train_bearings, validation_bearings_output = [], []
        train_group_ids = []
        train_time_indices = []
        normalization_state = None

        if validation_mode == "full_training_fixed_epoch":
            if bool(getattr(config, "early_stopping", True)):
                raise ValueError(
                    "full_training_fixed_epoch requires early_stopping=False"
                )
            processed_features = []
            for features in features_list:
                if normalization_mode in {
                    "per_bearing", "independent", "causal_prefix",
                    "prefix_causal", "online_prefix", "online_expanding",
                }:
                    features, _ = self._normalize_one_bearing(features, config)
                else:
                    features = features.astype(np.float32, copy=False)
                processed_features.append(features)

            if normalization_mode in {"train_only", "train"}:
                sizes = [len(features) for features in processed_features]
                stacked = np.vstack(processed_features)
                stacked, validation_copy, normalization_state = (
                    DataPipeline._normalize_train_test_features(
                        stacked, stacked.copy()
                    )
                )

                def split_by_sizes(stacked_array, split_sizes):
                    arrays, start = [], 0
                    for size in split_sizes:
                        arrays.append(stacked_array[start : start + size])
                        start += size
                    return arrays

                processed_features = split_by_sizes(stacked, sizes)
                validation_features = split_by_sizes(validation_copy, sizes)
                print(
                    "  Fixed-epoch refit normalization: fit on both training "
                    "bearings; frozen for final test bearings."
                )
            else:
                validation_features = [
                    features.copy() for features in processed_features
                ]

            train_features = processed_features
            train_labels = list(labels_list)
            validation_labels = list(labels_list)
            train_bearings = list(bearing_names)
            validation_bearings_output = [
                f"{bearing}:training_proxy" for bearing in bearing_names
            ]
            train_group_ids = [
                np.full(len(labels), group_idx, dtype=np.int64)
                for group_idx, labels in enumerate(labels_list)
            ]
            train_time_indices = [
                np.arange(len(labels), dtype=np.int64)
                for labels in labels_list
            ]
            print(
                "  Refit protocol: all samples from both training bearings "
                "optimize a fixed-epoch model; the duplicated loader is only "
                "a training diagnostic and does not select epochs."
            )
        elif validation_mode == "whole_bearing":
            validation_bearings = set(
                self._resolve_validation_bearings(bearing_names, config)
            )
            optimization_group = 0
            for bearing, features, labels in zip(
                bearing_names, features_list, labels_list
            ):
                if normalization_mode in {
                    "per_bearing", "independent", "causal_prefix",
                    "prefix_causal", "online_prefix", "online_expanding",
                }:
                    features, _ = self._normalize_one_bearing(features, config)
                else:
                    features = features.astype(np.float32, copy=False)

                if bearing in validation_bearings:
                    validation_features.append(features)
                    validation_labels.append(labels)
                    validation_bearings_output.append(bearing)
                    role = "validation"
                else:
                    train_features.append(features)
                    train_labels.append(labels)
                    train_bearings.append(bearing)
                    train_group_ids.append(
                        np.full(len(labels), optimization_group, dtype=np.int64)
                    )
                    train_time_indices.append(
                        np.arange(len(labels), dtype=np.int64)
                    )
                    optimization_group += 1
                    role = "optimization"
                print(
                    f"  Whole-bearing split {bearing}: {role}, "
                    f"samples={len(labels)}"
                )
            print(
                "  Validation protocol: held-out complete bearing(s) "
                f"{validation_bearings_output}"
            )
            if normalization_mode in {"train_only", "train"}:
                train_sizes = [len(features) for features in train_features]
                validation_sizes = [
                    len(features) for features in validation_features
                ]
                stacked_train = np.vstack(train_features)
                stacked_validation = np.vstack(validation_features)
                (
                    stacked_train,
                    stacked_validation,
                    normalization_state,
                ) = DataPipeline._normalize_train_test_features(
                    stacked_train, stacked_validation
                )

                def split_by_sizes(stacked, sizes):
                    arrays = []
                    start = 0
                    for size in sizes:
                        arrays.append(stacked[start : start + size])
                        start += size
                    return arrays

                train_features = split_by_sizes(stacked_train, train_sizes)
                validation_features = split_by_sizes(
                    stacked_validation, validation_sizes
                )
                print(
                    "  Normalization: fit on optimization bearings only; "
                    "validation/test use the frozen training scaler."
                )
        elif validation_mode == "random_window":
            val_ratio = float(getattr(config, "val_ratio", 0.10))
            if not 0.0 < val_ratio < 0.5:
                raise ValueError("val_ratio must be in (0, 0.5)")
            validation_rng = np.random.default_rng(config.seed)
            for group_idx, (bearing, features, labels) in enumerate(
                zip(bearing_names, features_list, labels_list)
            ):
                train_mask, validation_indices = self._random_validation_indices(
                    len(labels), val_ratio, validation_rng
                )
                optimization_features = features[train_mask]
                held_out_features = features[validation_indices]
                if normalization_mode in {"per_bearing", "independent"}:
                    optimization_features, held_out_features, _ = (
                        DataPipeline._normalize_train_test_features(
                            optimization_features, held_out_features
                        )
                    )
                elif normalization_mode == "online_expanding":
                    normalized_features, _ = (
                        DataPipeline.normalize_feature_array_online_expanding(features)
                    )
                    optimization_features = normalized_features[train_mask]
                    held_out_features = normalized_features[validation_indices]
                elif normalization_mode in {
                    "causal_prefix", "prefix_causal", "online_prefix",
                }:
                    raise ValueError(
                        "causal_prefix normalization requires whole_bearing validation"
                    )
                train_features.append(optimization_features)
                validation_features.append(held_out_features)
                train_labels.append(labels[train_mask])
                validation_labels.append(labels[validation_indices])
                train_bearings.append(bearing)
                validation_bearings_output.append(bearing)
                train_group_ids.append(
                    np.full(int(np.sum(train_mask)), group_idx, dtype=np.int64)
                )
                train_time_indices.append(
                    np.flatnonzero(train_mask).astype(np.int64, copy=False)
                )
                print(
                    f"  Random-window split {bearing}: "
                    f"optimization={int(np.sum(train_mask))}, "
                    f"validation={len(validation_indices)}, seed={config.seed}"
                )
        else:
            val_ratio = float(getattr(config, "val_ratio", 0.10))
            if not 0.0 < val_ratio < 0.5:
                raise ValueError("val_ratio must be in (0, 0.5)")
            configured_gap = getattr(config, "validation_gap", None)
            validation_gap = (
                max(int(getattr(config, "window_size", 1)) - 1, 0)
                if configured_gap is None
                else int(configured_gap)
            )
            if validation_gap < 0:
                raise ValueError("validation_gap must be non-negative")
            for group_idx, (bearing, features, labels) in enumerate(
                zip(bearing_names, features_list, labels_list)
            ):
                if validation_mode == "phase_blocked_window":
                    train_mask, validation_indices = (
                        self._phase_blocked_validation_indices(
                            len(labels), val_ratio, validation_gap
                        )
                    )
                else:
                    train_mask, validation_indices = self._blocked_validation_indices(
                        len(labels), val_ratio, validation_gap
                    )
                optimization_features = features[train_mask]
                held_out_features = features[validation_indices]
                if normalization_mode in {"per_bearing", "independent"}:
                    optimization_features, held_out_features, _ = (
                        DataPipeline._normalize_train_test_features(
                            optimization_features, held_out_features
                        )
                    )
                elif normalization_mode == "online_expanding":
                    normalized_features, _ = (
                        DataPipeline.normalize_feature_array_online_expanding(features)
                    )
                    optimization_features = normalized_features[train_mask]
                    held_out_features = normalized_features[validation_indices]
                elif normalization_mode in {
                    "causal_prefix", "prefix_causal", "online_prefix",
                }:
                    optimization_features, scaler = (
                        DataPipeline.normalize_feature_array_causal_prefix(
                            optimization_features,
                            prefix_count=int(getattr(
                                config, "causal_normalization_prefix_count", 5
                            )),
                        )
                    )
                    held_out_features = DataPipeline.transform_feature_array(
                        held_out_features, scaler
                    )
                train_features.append(optimization_features)
                validation_features.append(held_out_features)
                train_labels.append(labels[train_mask])
                validation_labels.append(labels[validation_indices])
                train_bearings.append(bearing)
                validation_bearings_output.append(bearing)
                train_group_ids.append(
                    np.full(int(np.sum(train_mask)), group_idx, dtype=np.int64)
                )
                train_time_indices.append(
                    np.flatnonzero(train_mask).astype(np.int64, copy=False)
                )
                excluded = len(labels) - int(np.sum(train_mask)) - len(
                    validation_indices
                )
                split_name = (
                    "Phase-blocked-window"
                    if validation_mode == "phase_blocked_window"
                    else "Blocked-window"
                )
                print(
                    f"  {split_name} split {bearing}: "
                    f"optimization={int(np.sum(train_mask))}, "
                    f"gap={excluded}, validation={len(validation_indices)}"
                )

        if (
            validation_mode not in {
                "whole_bearing", "full_training_fixed_epoch"
            }
            and normalization_mode in {"train_only", "train"}
        ):
            train_sizes = [len(features) for features in train_features]
            validation_sizes = [
                len(features) for features in validation_features
            ]
            stacked_train = np.vstack(train_features)
            stacked_validation = np.vstack(validation_features)
            (
                stacked_train,
                stacked_validation,
                normalization_state,
            ) = DataPipeline._normalize_train_test_features(
                stacked_train, stacked_validation
            )

            def split_by_sizes(stacked, sizes):
                arrays = []
                start = 0
                for size in sizes:
                    arrays.append(stacked[start : start + size])
                    start += size
                return arrays

            train_features = split_by_sizes(stacked_train, train_sizes)
            validation_features = split_by_sizes(
                stacked_validation, validation_sizes
            )
            print(
                "  Normalization: fit on optimization windows only; "
                "validation/test use the frozen training scaler."
            )

        if not train_features or not validation_features:
            raise ValueError("Optimization and validation sets must both be non-empty")
        return {
            "train_features": train_features,
            "validation_features": validation_features,
            "train_labels": train_labels,
            "validation_labels": validation_labels,
            "train_bearings": train_bearings,
            "validation_bearings": validation_bearings_output,
            "train_group_ids": train_group_ids,
            "train_time_indices": train_time_indices,
            "validation_mode": validation_mode,
            "normalization_state": normalization_state,
        }

    @staticmethod
    def _random_validation_indices(n_samples, val_ratio, rng):
        """Draw a deterministic random validation subset without replacement."""
        n_validation = max(1, int(np.ceil(n_samples * val_ratio)))
        n_train = n_samples - n_validation
        if n_train < 1:
            raise ValueError("Not enough samples to create train/validation split")
        validation_indices = np.sort(
            rng.choice(n_samples, size=n_validation, replace=False)
        )
        train_mask = np.ones(n_samples, dtype=bool)
        train_mask[validation_indices] = False
        return train_mask, validation_indices

    @staticmethod
    def _blocked_validation_indices(n_samples, val_ratio, gap):
        """Hold out a chronological tail with an excluded overlap guard."""

        n_samples = int(n_samples)
        gap = int(gap)
        n_validation = max(1, int(np.ceil(n_samples * float(val_ratio))))
        validation_start = n_samples - n_validation
        optimization_end = validation_start - gap
        if optimization_end < 1:
            raise ValueError(
                "Not enough samples for blocked validation after applying "
                f"gap={gap}: n_samples={n_samples}, n_validation={n_validation}"
            )
        train_mask = np.zeros(n_samples, dtype=bool)
        train_mask[:optimization_end] = True
        validation_indices = np.arange(
            validation_start, n_samples, dtype=np.int64
        )
        return train_mask, validation_indices

    @staticmethod
    def _phase_blocked_validation_indices(n_samples, val_ratio, gap):
        """Hold out separated blocks across life phases with overlap guards.

        Two blocks centred in the first and second halves sample distinct life
        phases without paying four separate overlap guards. Short bearings
        fall back to one central block when two guarded blocks are infeasible.
        """

        n_samples = int(n_samples)
        gap = int(gap)
        if n_samples < 2:
            raise ValueError("At least two samples are required for validation")
        if gap < 0:
            raise ValueError("gap must be non-negative")
        n_validation = max(1, int(np.ceil(n_samples * float(val_ratio))))
        n_validation = min(n_validation, n_samples - 1)

        for phase_count in range(min(2, n_validation), 0, -1):
            base, remainder = divmod(n_validation, phase_count)
            block_lengths = [
                base + (1 if index < remainder else 0)
                for index in range(phase_count)
            ]
            validation_blocks = []
            for phase_index, block_length in enumerate(block_lengths):
                phase_start = int(np.floor(
                    phase_index * n_samples / phase_count
                ))
                phase_end = int(np.floor(
                    (phase_index + 1) * n_samples / phase_count
                ))
                phase_end = max(phase_end, phase_start + 1)
                center = (phase_start + phase_end - 1) // 2
                start = center - block_length // 2
                start = max(phase_start, min(start, phase_end - block_length))
                end = min(start + block_length, n_samples)
                validation_blocks.append((start, end))

            validation_mask = np.zeros(n_samples, dtype=bool)
            excluded_mask = np.zeros(n_samples, dtype=bool)
            for start, end in validation_blocks:
                validation_mask[start:end] = True
                guarded_start = max(0, start - gap)
                guarded_end = min(n_samples, end + gap)
                excluded_mask[guarded_start:guarded_end] = True
            train_mask = ~excluded_mask
            validation_indices = np.flatnonzero(validation_mask)
            if int(train_mask.sum()) >= 1 and len(validation_indices) == n_validation:
                return train_mask, validation_indices

        raise ValueError(
            "Not enough samples for phase-blocked validation after applying "
            f"gap={gap}: n_samples={n_samples}, n_validation={n_validation}"
        )

    @staticmethod
    def _infer_input_format(features):
        if features.ndim == 5 and features.shape[3] == 2:
            return "multi_segment_dual_channel"
        if features.ndim == 4 and features.shape[2] == 2:
            return "dual_channel"
        if features.ndim == 3:
            return "single_channel"
        return f"unknown_{features.ndim}d"

    @staticmethod
    def _normalize_channel_selection(channel_selection):
        """Return a validated XJTU-SY input-channel selection."""
        selection = str(channel_selection or "both").strip().lower()
        aliases = {
            "h": "horizontal",
            "horizontal_only": "horizontal",
            "v": "vertical",
            "vertical_only": "vertical",
            "dual": "both",
            "all": "both",
        }
        selection = aliases.get(selection, selection)
        if selection not in ("horizontal", "vertical", "both"):
            raise ValueError(
                f"Unknown channel_selection='{channel_selection}'. "
                "Use 'horizontal', 'vertical', or 'both'."
            )
        return selection

    @staticmethod
    def _select_input_channels(features, channel_selection):
        """Keep the requested channel(s), preserving the channel axis."""
        if channel_selection == "both":
            return features.astype(np.float32)

        if features.ndim == 3 and features.shape[1] == 2:
            channel_axis = 1
        elif features.ndim == 4 and features.shape[2] == 2:
            channel_axis = 2
        elif features.ndim == 5 and features.shape[3] == 2:
            channel_axis = 3
        else:
            raise ValueError(
                "Channel selection requires XJTU-SY dual-channel features, "
                f"but got shape {features.shape}."
            )

        channel_index = 0 if channel_selection == "horizontal" else 1
        return np.take(features, [channel_index], axis=channel_axis).astype(np.float32)

    @staticmethod
    def _selected_channel_names(channel_names, channel_selection):
        """Get names for the channels that remain after channel selection."""
        names = ExperimentRunner._resolve_channel_names(2, channel_names)
        if channel_selection == "horizontal":
            return ["horizontal"]
        if channel_selection == "vertical":
            return ["vertical"]
        return names

    @staticmethod
    def _merge_overlapping_segment_windows(features, window_stride=1):
        """Recover one chronological sequence from overlapping segment windows.

        For stride=1, ``[0..9], [1..10], [2..11]`` becomes ``[0..11]``
        instead of the non-chronological ``[0..9, 1..10, 2..11]``.
        """
        if features.ndim != 5:
            raise ValueError(
                "Expected [N, segments, window, channels, features], got "
                f"{features.shape}."
            )
        n_samples, segment_count, window_size, n_channels, n_feat = features.shape
        window_stride = int(window_stride)
        if not 1 <= window_stride <= window_size:
            raise ValueError(
                f"window_stride must be in [1, {window_size}], got {window_stride}"
            )
        if segment_count == 1:
            return features[:, 0].astype(np.float32, copy=False)

        overlap = window_size - window_stride
        if overlap > 0 and n_samples > 0:
            probe_count = min(n_samples, 8)
            probe_indices = np.linspace(
                0, n_samples - 1, num=probe_count, dtype=np.int64
            )
            earlier = features[probe_indices, :-1, window_stride:]
            later = features[probe_indices, 1:, :overlap]
            if not np.allclose(earlier, later, rtol=1e-5, atol=1e-6):
                raise ValueError(
                    "Adjacent segment windows are not consistent with the "
                    f"configured window stride {window_stride}."
                )

        first_window = features[:, 0]
        new_points = features[:, 1:, -window_stride:].reshape(
            n_samples,
            (segment_count - 1) * window_stride,
            n_channels,
            n_feat,
        )
        return np.concatenate([first_window, new_points], axis=1).astype(
            np.float32, copy=False
        )

    @staticmethod
    def _squeeze_single_channel_features(features, window_stride=1):
        """Convert retained one-channel inputs to the standard [N, L, F] form."""
        if features.ndim == 3:
            return features.astype(np.float32)

        if features.ndim == 4 and features.shape[2] == 1:
            return np.squeeze(features, axis=2).astype(np.float32)

        if features.ndim == 5 and features.shape[3] == 1:
            merged = ExperimentRunner._merge_overlapping_segment_windows(
                features, window_stride=window_stride
            )
            return np.squeeze(merged, axis=2).astype(np.float32, copy=False)

        raise ValueError(
            "Expected a single-channel feature array with shape [N, L, 1, F] "
            f"or [N, S, L, 1, F], but got {features.shape}."
        )

    @staticmethod
    def _effective_sequence_length(features):
        if features.ndim == 5:
            return features.shape[1] * features.shape[2]
        return features.shape[1]

    @staticmethod
    def _resolve_channel_names(n_channels, channel_names=None):
        if channel_names is None:
            channel_names = ["horizontal", "vertical"]
        channel_names = [str(name) for name in channel_names]
        if len(channel_names) < n_channels:
            channel_names.extend(
                [f"channel_{idx + 1}" for idx in range(len(channel_names), n_channels)]
            )
        return channel_names[:n_channels]

    @staticmethod
    def _flatten_dual_channel_features(features, window_stride=1):
        if features.ndim == 4:
            n, seq_len, n_channels, n_feat = features.shape
            return features.reshape(n, seq_len, n_channels * n_feat)

        if features.ndim == 5:
            merged = ExperimentRunner._merge_overlapping_segment_windows(
                features, window_stride=window_stride
            )
            n, seq_len, n_channels, n_feat = merged.shape
            return merged.reshape(n, seq_len, n_channels * n_feat)

        raise ValueError(f"Unsupported dual-channel feature shape: {features.shape}")

    @staticmethod
    def _validate_feature_shape_for_model(features, bearing_name, model_type):
        return

    def _plot_prediction(self, pred, true, config, save_dir):
        """Save the prediction-vs-truth comparison plot."""
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        true, pred = np.asarray(true).ravel(), np.asarray(pred).ravel()
        rmse = float(np.sqrt(mean_squared_error(true, pred)))
        mae = float(mean_absolute_error(true, pred))
        r2 = float(r2_score(true, pred)) if len(true) > 1 else float("nan")

        fig, ax1 = plt.subplots(figsize=(12, 6))
        ax1.plot(true, label="True RUL", linestyle="--")
        ax1.plot(pred, label="Predicted RUL")
        ax1.set(xlabel="Window", ylabel="Normalized RUL")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        abs_err = np.abs(true - pred)
        ax2.set(ylim=ax1.get_ylim(), ylabel="Absolute Error")
        patch = ax2.fill_between(
            range(len(true)),
            0,
            abs_err,
            color="lightgray",
            alpha=0.6,
            label="Absolute Error",
        )
        ax1.legend(handles=ax1.lines + [patch], loc="upper right")
        plt.title(f"RUL Prediction (R2: {r2:.4f})")
        plt.tight_layout()
        if save_dir:
            plt.savefig(
                os.path.join(save_dir, "prediction_comparison.png"),
                dpi=300,
                bbox_inches="tight",
            )
        plt.close()
