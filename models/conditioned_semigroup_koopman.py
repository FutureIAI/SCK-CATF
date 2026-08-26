"""Operating-conditioned low-rank Koopman model with semigroup alignment."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLifePredictionModel


def _activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    raise NotImplementedError(f"Unsupported activation: {name}")


class MLP(nn.Module):
    """Small MLP used by the Koopman encoders, decoders, and RUL head."""

    def __init__(
        self,
        f_in,
        f_out,
        hidden_dim=64,
        hidden_layers=2,
        dropout=0.05,
        activation="relu",
        norm=True,
        bias=True,
    ):
        super().__init__()
        hidden_layers = max(1, int(hidden_layers))
        layers = []
        in_dim = f_in
        for _ in range(hidden_layers - 1):
            layer = nn.Sequential()
            layer.append(nn.Linear(in_dim, hidden_dim, bias))
            if norm:
                layer.append(nn.LayerNorm(hidden_dim))
            layer.append(_activation(activation))
            if dropout > 0:
                layer.append(nn.Dropout(dropout))
            layers.append(layer)
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, f_out, bias))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class SelectiveSSM(nn.Module):
    """Input-dependent selective state-space core (pure PyTorch scan)."""

    def __init__(self, d_inner, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.d_inner = d_inner
        self.B_proj = nn.Linear(d_inner, d_state)
        self.C_proj = nn.Linear(d_inner, d_state)
        self.dt_proj = nn.Linear(d_inner, d_inner)
        A = torch.arange(1, d_state + 1).float()
        self.A_log = nn.Parameter(
            torch.log(A).unsqueeze(0).expand(d_inner, -1).clone()
        )
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x):
        B_batch, L, _ = x.shape
        B = self.B_proj(x)
        C = self.C_proj(x)
        dt = F.softplus(self.dt_proj(x))
        A = -torch.exp(self.A_log)
        y = torch.zeros_like(x)
        h = torch.zeros(B_batch, self.d_inner, self.d_state, device=x.device)
        for t in range(L):
            dt_t = dt[:, t, :]
            dA = torch.exp(A.unsqueeze(0) * dt_t.unsqueeze(-1))
            dB = dt_t.unsqueeze(-1) * B[:, t, :].unsqueeze(1)
            h = dA * h + dB * x[:, t, :].unsqueeze(-1)
            y[:, t, :] = (h * C[:, t, :].unsqueeze(1)).sum(-1)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        return y


class MambaBlock(nn.Module):
    """Selective state-space block: projection, causal conv, SSM, gating."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        d_inner = d_model * expand
        self.d_inner = d_inner
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, d_conv,
            padding=d_conv - 1, groups=d_inner
        )
        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)
        x_conv = x_branch.transpose(1, 2)
        x_conv = self.conv1d(x_conv)
        x_conv = x_conv[:, :, :x_branch.shape[1]]
        x_conv = x_conv.transpose(1, 2)
        x_branch = F.silu(x_conv)
        y = self.ssm(x_branch)
        y = y * F.silu(z)
        y = self.dropout(self.out_proj(y))
        return y + residual


class CausalMultiScaleDegradationPath(nn.Module):
    """Independent RUL path for multi-scale degradation evidence.

    The path receives measurements, propagated Koopman states, and their
    first differences.  Selective state-space blocks integrate those causal
    tokens, while the readout keeps both the complete short trajectory and
    explicit short/long slopes.  It is supervised independently from the
    Koopman endpoint path so an unstable auxiliary path cannot alter the
    physical latent dynamics through residual addition.
    """

    def __init__(
        self,
        input_dim,
        latent_dim,
        seq_len,
        hidden_dim=64,
        layers=3,
        dropout=0.1,
        activation="relu",
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        token_input_dim = 2 * (int(input_dim) + int(latent_dim))
        self.token_projection = nn.Linear(token_input_dim, latent_dim)
        self.blocks = nn.ModuleList(
            [
                MambaBlock(
                    d_model=latent_dim,
                    d_state=4,
                    d_conv=2,
                    expand=2,
                    dropout=dropout,
                )
                for _ in range(max(1, int(layers)))
            ]
        )
        self.norm = nn.LayerNorm(latent_dim)
        summary_dim = (self.seq_len + 3) * int(latent_dim)
        self.rul_head = MLP(
            summary_dim,
            1,
            hidden_dim=hidden_dim,
            hidden_layers=2,
            dropout=dropout,
            activation=activation,
        )

    def forward(self, measurements, propagated_latent):
        measurement_delta = torch.zeros_like(measurements)
        measurement_delta[:, 1:] = measurements[:, 1:] - measurements[:, :-1]
        latent_delta = torch.zeros_like(propagated_latent)
        latent_delta[:, 1:] = (
            propagated_latent[:, 1:] - propagated_latent[:, :-1]
        )
        tokens = self.token_projection(
            torch.cat(
                [
                    measurements,
                    propagated_latent,
                    measurement_delta,
                    latent_delta,
                ],
                dim=-1,
            )
        )
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        short_slope = tokens[:, -1] - tokens[:, -2]
        long_slope = (tokens[:, -1] - tokens[:, 0]) / max(
            tokens.size(1) - 1, 1
        )
        mean_state = tokens.mean(dim=1)
        summary = torch.cat(
            [tokens.reshape(tokens.size(0), -1), short_slope, long_slope, mean_state],
            dim=-1,
        )
        return self.rul_head(summary), tokens, summary


class ConditionedSemigroupKoopmanRULModel(nn.Module, BaseLifePredictionModel):
    """Semigroup Koopman model with validation-gated degradation readouts.

    The terminal Koopman readout remains the primary optimization and
    checkpoint-selection path.  An optional causal multi-scale readout is
    trained independently and fused only when training-validation evidence
    supports it.  This preserves the Koopman estimator while allowing the same
    architecture to adapt across acquisition systems without dataset-specific
    experts.
    """

    supports_auxiliary_loss = True

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.model_name = (
            "SemigroupKoopmanCATF"
            if getattr(configs, "model_type", "") == "semigroup_koopman_catf"
            else "ConditionedSemigroupKoopman"
        )
        self.build_model()

    def build_model(self):
        self.enc_in = int(self.configs.enc_in)
        self.seq_len = int(self.configs.seq_len)
        self.koopman_dim = int(getattr(self.configs, "koopman_dim", 32))
        self.hidden_dim = int(
            getattr(self.configs, "koopman_hidden_dim", 64)
        )
        self.hidden_layers = int(getattr(self.configs, "hidden_layers", 3))
        self.dropout = float(getattr(self.configs, "dropout", 0.1))
        self.activation = str(getattr(self.configs, "activation", "relu"))
        self.reconstruction_weight = float(
            getattr(self.configs, "koopman_reconstruction_weight", 1.0)
        )
        self.prediction_weight = float(
            getattr(self.configs, "koopman_prediction_weight", 1.0)
        )
        self.linearity_weight = float(
            getattr(self.configs, "koopman_linearity_weight", 1.0)
        )
        self.rul_loss_weight = float(
            getattr(self.configs, "csk_rul_loss_weight", 1.0)
        )
        self.target_spectral_radius = float(
            getattr(self.configs, "koopman_target_spectral_radius", 0.95)
        )
        self.use_semigroup_loss = bool(
            getattr(self.configs, "csk_use_semigroup_loss", True)
        )
        self.semigroup_horizons = int(
            getattr(self.configs, "csk_semigroup_horizons", 3)
        )
        self.stability_weight = float(
            getattr(self.configs, "csk_stability_weight", 0.01)
        )
        # New explicit weights preserve legacy behavior when absent:
        # koopman_linearity_weight scaled both semigroup and stability terms.
        self.semigroup_loss_weight = float(
            getattr(
                self.configs,
                "csk_semigroup_loss_weight",
                self.linearity_weight,
            )
        )
        self.stability_loss_weight = float(
            getattr(
                self.configs,
                "csk_stability_loss_weight",
                self.linearity_weight * self.stability_weight,
            )
        )
        self.use_selective_degradation_readout = bool(
            getattr(self.configs, "csk_use_selective_degradation_readout", False)
        )
        self.selective_readout_loss_weight = float(
            getattr(self.configs, "csk_selective_readout_loss_weight", 1.0)
        )
        self.koopman_readout_loss_weight = float(
            getattr(self.configs, "csk_koopman_readout_loss_weight", 0.25)
        )
        self.train_primary_koopman = bool(
            getattr(self.configs, "csk_train_primary_koopman", False)
        )
        self.selective_detach_koopman = bool(
            getattr(self.configs, "csk_selective_detach_koopman", False)
        )
        self.causal_decrease_gain = float(
            getattr(self.configs, "test_causal_decrease_gain", 0.20)
        )
        self.causal_increase_gain = float(
            getattr(self.configs, "test_causal_increase_gain", 0.0)
        )
        self.use_catf = bool(getattr(self.configs, "csk_use_catf", True))
        initial_anchor = getattr(
            self.configs, "csk_catf_initial_anchor", None
        )
        self.catf_initial_anchor = (
            None if initial_anchor is None else float(initial_anchor)
        )
        self.calibrate_selective_fusion = bool(
            getattr(
                self.configs,
                "csk_calibrate_selective_fusion",
                False,
            )
        )
        self.catf_blend_alpha = float(
            getattr(self.configs, "csk_catf_blend_alpha", 1.0)
        )
        self.selective_fusion_alpha_override = None

        # Express CATF smoothing in physical time so the same model can be
        # transferred between acquisition systems with different sampling
        # intervals. A configured time constant overrides only the nominal
        # decrease gain; validation may still choose among explicitly supplied
        # candidates.
        catf_time_constant = getattr(
            self.configs, "csk_catf_time_constant_seconds", None
        )
        sampling_interval = getattr(
            self.configs, "csk_sampling_interval_seconds", None
        )
        if catf_time_constant is not None:
            catf_time_constant = float(catf_time_constant)
            sampling_interval = float(sampling_interval)
            if catf_time_constant <= 0.0 or sampling_interval <= 0.0:
                raise ValueError(
                    "CATF time constant and sampling interval must be positive"
                )
            self.causal_decrease_gain = float(
                1.0 - np.exp(-sampling_interval / catf_time_constant)
            )
        blend_reference_interval = getattr(
            self.configs,
            "csk_catf_blend_reference_interval_seconds",
            None,
        )
        if blend_reference_interval is not None:
            blend_reference_interval = float(blend_reference_interval)
            sampling_interval = float(sampling_interval)
            if blend_reference_interval <= 0.0 or sampling_interval <= 0.0:
                raise ValueError(
                    "CATF blend reference and sampling interval must be positive"
                )
            # Dense acquisition produces many more innovation updates per unit
            # lifetime. Scale the residual injection, rather than changing the
            # shared CATF state equation, to avoid over-correcting densely
            # sampled trajectories.
            self.catf_blend_alpha = float(min(
                1.0, sampling_interval / blend_reference_interval
            ))

        if not 1 <= self.semigroup_horizons < self.seq_len:
            raise ValueError("csk_semigroup_horizons must be in [1, seq_len-1]")
        if min(
            self.rul_loss_weight,
            self.reconstruction_weight,
            self.prediction_weight,
            self.semigroup_loss_weight,
            self.stability_loss_weight,
            self.selective_readout_loss_weight,
        ) < 0.0:
            raise ValueError("SCK loss weights must be non-negative")

        self.encoder = MLP(
            self.enc_in,
            self.koopman_dim,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.decoder = MLP(
            self.koopman_dim,
            self.enc_in,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.koopman = nn.Linear(self.koopman_dim, self.koopman_dim, bias=False)
        self.rul_head = MLP(
            self.koopman_dim,
            1,
            hidden_dim=self.hidden_dim,
            hidden_layers=self.hidden_layers,
            dropout=self.dropout,
            activation=self.activation,
        )
        if self.use_selective_degradation_readout:
            self.selective_degradation_readout = CausalMultiScaleDegradationPath(
                input_dim=self.enc_in,
                latent_dim=self.koopman_dim,
                seq_len=self.seq_len,
                hidden_dim=self.hidden_dim,
                layers=int(getattr(self.configs, "csk_selective_readout_layers", 3)),
                dropout=float(getattr(
                    self.configs,
                    "csk_selective_readout_dropout",
                    self.dropout,
                )),
                activation=self.activation,
            )
            initial_alpha = float(
                getattr(self.configs, "csk_selective_initial_alpha", 0.75)
            )
            if not 0.0 < initial_alpha < 1.0:
                raise ValueError("csk_selective_initial_alpha must be in (0, 1)")
            self.selective_fusion_logit = nn.Parameter(torch.tensor(
                np.log(initial_alpha / (1.0 - initial_alpha)),
                dtype=torch.float32,
            ))

    def forward(self, x, return_aux=False):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        z_pred = self.koopman(z)
        x_pred = self.decoder(z_pred)
        koopman_prediction = self.rul_head(z_pred[:, -1, :])
        selective_prediction = None
        selective_alpha = None
        if self.use_selective_degradation_readout:
            selective_latent = (
                z_pred.detach()
                if self.selective_detach_koopman
                else z_pred
            )
            selective_prediction, _, _ = self.selective_degradation_readout(
                x, selective_latent
            )
            if self.selective_fusion_alpha_override is None:
                selective_alpha = torch.sigmoid(self.selective_fusion_logit)
            else:
                selective_alpha = koopman_prediction.new_tensor(
                    self.selective_fusion_alpha_override
                )
            # Before validation calibration, keep optimization, early stopping,
            # and checkpoint selection tied to the reproducible Koopman path.
            # Calibration sets the override and thereby activates the validated
            # convex fusion for final inference.
            if (
                self.train_primary_koopman
                and self.selective_fusion_alpha_override is None
            ):
                prediction = koopman_prediction
            else:
                prediction = koopman_prediction + selective_alpha * (
                    selective_prediction - koopman_prediction
                )
        else:
            prediction = koopman_prediction
        if not return_aux:
            return prediction
        output = {
            "prediction": prediction,
            "koopman_prediction": koopman_prediction,
            "x": x,
            "z": z,
            "x_recon": x_recon,
            "z_pred": z_pred,
            "x_pred": x_pred,
        }
        if selective_prediction is not None:
            output["selective_prediction"] = selective_prediction
            output["selective_fusion_alpha"] = selective_alpha
        return output

    def compute_primary_loss(
        self, prediction, labels, loss_function, group_ids=None
    ):
        """Return explicitly weighted RUL regression loss."""
        del group_ids
        return self.rul_loss_weight * loss_function(prediction, labels)

    def compute_auxiliary_loss(self, model_output, labels=None, **kwargs):
        del kwargs
        recon_loss = F.mse_loss(model_output["x_recon"], model_output["x"])
        # Preserve the established CATF-Koopman prediction scale: normalize
        # the one-step signal loss by the number of prediction steps.
        pred_loss = F.mse_loss(
            model_output["x"][:, 1:], model_output["x_pred"][:, :-1]
        ) / (model_output["x"].size(1) - 1)

        base = self.koopman.weight
        identity = torch.eye(
            self.koopman_dim, dtype=base.dtype, device=base.device
        )
        stability = torch.linalg.matrix_norm(
            base.transpose(-1, -2) @ base
            - (self.target_spectral_radius**2) * identity,
            ord="fro",
        )
        if self.use_semigroup_loss:
            rollout = model_output["z"]
            horizon_losses = []
            for horizon in range(1, self.semigroup_horizons + 1):
                rollout = self.koopman(rollout)
                horizon_losses.append(
                    F.smooth_l1_loss(
                        rollout[:, :-horizon],
                        model_output["z"][:, horizon:].detach(),
                    )
                )
            semigroup = torch.stack(horizon_losses).mean()
        else:
            semigroup = stability.new_zeros(())
        auxiliary_loss = (
            self.reconstruction_weight * recon_loss
            + self.prediction_weight * pred_loss
            + self.semigroup_loss_weight * semigroup
            + self.stability_loss_weight * stability
        )
        if self.use_selective_degradation_readout:
            if labels is None:
                raise ValueError("Selective degradation readout requires labels")
            auxiliary_loss = auxiliary_loss + (
                self.selective_readout_loss_weight
                * F.mse_loss(model_output["selective_prediction"], labels)
                + self.koopman_readout_loss_weight
                * F.mse_loss(model_output["koopman_prediction"], labels)
            )
        return auxiliary_loss

    def postprocess_trajectory_predictions(self, predictions):
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        if not self.use_catf or predictions.size == 0:
            return predictions.astype(np.float32)
        filtered = self._catf_with_gains(
            predictions,
            self.causal_decrease_gain,
            self.causal_increase_gain,
            initial_anchor=self.catf_initial_anchor,
        )
        observed = predictions + self.catf_blend_alpha * (
            filtered - predictions
        )
        return observed.astype(np.float32)

    @staticmethod
    def _catf_with_gains(
        predictions,
        decrease_gain,
        increase_gain,
        initial_anchor=None,
    ):
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        if predictions.size == 0:
            return predictions
        observed = np.empty_like(predictions)
        state = (
            float(predictions[0])
            if initial_anchor is None
            else float(initial_anchor)
        )
        observed[0] = state
        for index in range(1, predictions.size):
            innovation = float(predictions[index]) - state
            gain = decrease_gain if innovation < 0.0 else increase_gain
            state += float(gain) * innovation
            observed[index] = state
        return observed

    @torch.no_grad()
    def calibrate_temporal_postprocessor(
        self,
        validation_features,
        validation_labels,
        trajectory_lengths,
        batch_size=256,
        postprocessor_features=None,
        postprocessor_labels=None,
        postprocessor_trajectory_lengths=None,
    ):
        """Gate the selective readout fusion using training validation only.

        The Koopman-only candidate is a mandatory safe fallback; a fused
        candidate must clear the configured improvement margins before it is
        activated for final inference.  CATF keeps its physically configured
        smoothing gains, so calibration cannot overfit the filter.
        """
        if not (
            self.use_selective_degradation_readout
            and self.calibrate_selective_fusion
        ):
            return None
        device = next(self.parameters()).device
        features = torch.as_tensor(validation_features, dtype=torch.float32)
        koopman_parts = []
        selective_parts = []
        self.eval()
        for start in range(0, len(features), int(batch_size)):
            output = self(
                features[start : start + int(batch_size)].to(device),
                return_aux=True,
            )
            koopman_parts.append(
                output["koopman_prediction"]
                .detach().cpu().reshape(-1).numpy()
            )
            if self.use_selective_degradation_readout:
                selective_parts.append(
                    output["selective_prediction"]
                    .detach().cpu().reshape(-1).numpy()
                )
        koopman_raw = np.concatenate(koopman_parts).astype(np.float64)
        selective_raw = (
            np.concatenate(selective_parts).astype(np.float64)
            if selective_parts
            else None
        )
        labels = np.asarray(validation_labels, dtype=np.float64).reshape(-1)
        lengths = [int(length) for length in trajectory_lengths]
        if sum(lengths) != len(labels) or len(koopman_raw) != len(labels):
            raise ValueError("Validation trajectories do not align for CATF")

        trained_selective_alpha = float(
            torch.sigmoid(self.selective_fusion_logit).item()
        )
        selective_alphas = tuple(sorted(set(
            tuple(float(value) for value in getattr(
                self.configs,
                "csk_selective_fusion_alpha_candidates",
                (0.0, 0.25, 0.50, 0.75, 1.0),
            ))
            + (0.0, trained_selective_alpha,)
        )))

        # Select the auxiliary readout before any postprocessing. This
        # prevents the filter from concealing a weak readout on the
        # validation bearings. The Koopman-only candidate is a mandatory
        # safe fallback; a mixed/selective candidate must improve the
        # bearing-macro error by a minimum margin, improve a majority of
        # bearings, and avoid a large regression on any one bearing.
        def bearing_mse_values(values):
            offset = 0
            result = []
            for length in lengths:
                stop = offset + length
                result.append(float(np.mean(
                    (values[offset:stop] - labels[offset:stop]) ** 2
                )))
                offset = stop
            return np.asarray(result, dtype=np.float64)

        reference_mse = bearing_mse_values(koopman_raw)
        reference_macro_mse = float(np.mean(reference_mse))
        minimum_relative_improvement = float(getattr(
            self.configs,
            "csk_selective_min_relative_improvement",
            0.05,
        ))
        minimum_bearing_fraction = float(getattr(
            self.configs,
            "csk_selective_min_bearing_fraction",
            2.0 / 3.0,
        ))
        maximum_bearing_worsening_ratio = float(getattr(
            self.configs,
            "csk_selective_max_bearing_worsening_ratio",
            1.25,
        ))
        selective_gate_rows = []
        for candidate_alpha in selective_alphas:
            candidate_raw = koopman_raw
            if selective_raw is not None:
                candidate_raw = koopman_raw + candidate_alpha * (
                    selective_raw - koopman_raw
                )
            candidate_mse = bearing_mse_values(candidate_raw)
            candidate_macro_mse = float(np.mean(candidate_mse))
            improvement_fraction = float(np.mean(
                candidate_mse < reference_mse
            ))
            worsening_ratio = float(np.max(
                candidate_mse / np.maximum(reference_mse, 1e-12)
            ))
            relative_improvement = (
                (reference_macro_mse - candidate_macro_mse)
                / max(reference_macro_mse, 1e-12)
            )
            eligible = (
                candidate_alpha == 0.0
                or (
                    relative_improvement >= minimum_relative_improvement
                    and improvement_fraction >= minimum_bearing_fraction
                    and worsening_ratio <= maximum_bearing_worsening_ratio
                )
            )
            selective_gate_rows.append((
                not eligible,
                candidate_macro_mse,
                abs(candidate_alpha),
                candidate_alpha,
                improvement_fraction,
                worsening_ratio,
                relative_improvement,
            ))
        selected_gate = min(selective_gate_rows)
        selected_selective_alpha = float(selected_gate[3])

        calibration_koopman_raw = koopman_raw
        calibration_selective_raw = selective_raw
        calibration_labels = labels
        calibration_lengths = lengths
        uses_full_learning_trajectories = postprocessor_features is not None
        if uses_full_learning_trajectories:
            calibration_features = torch.as_tensor(
                postprocessor_features, dtype=torch.float32
            )
            calibration_koopman_parts = []
            calibration_selective_parts = []
            for start in range(0, len(calibration_features), int(batch_size)):
                output = self(
                    calibration_features[
                        start : start + int(batch_size)
                    ].to(device),
                    return_aux=True,
                )
                calibration_koopman_parts.append(
                    output["koopman_prediction"]
                    .detach().cpu().reshape(-1).numpy()
                )
                if self.use_selective_degradation_readout:
                    calibration_selective_parts.append(
                        output["selective_prediction"]
                        .detach().cpu().reshape(-1).numpy()
                    )
            calibration_koopman_raw = np.concatenate(
                calibration_koopman_parts
            ).astype(np.float64)
            calibration_selective_raw = (
                np.concatenate(calibration_selective_parts).astype(np.float64)
                if calibration_selective_parts
                else None
            )
            calibration_labels = np.asarray(
                postprocessor_labels, dtype=np.float64
            ).reshape(-1)
            calibration_lengths = [
                int(length)
                for length in postprocessor_trajectory_lengths
            ]
            if (
                sum(calibration_lengths) != len(calibration_labels)
                or len(calibration_koopman_raw) != len(calibration_labels)
            ):
                raise ValueError(
                    "Learning trajectories do not align for CATF calibration"
                )

        raw = calibration_koopman_raw
        if calibration_selective_raw is not None:
            raw = calibration_koopman_raw + selected_selective_alpha * (
                calibration_selective_raw - calibration_koopman_raw
            )
        fused = raw
        if self.use_catf:
            filtered_parts = []
            offset = 0
            for length in calibration_lengths:
                stop = offset + length
                validation_anchor = self.catf_initial_anchor
                if (
                    not uses_full_learning_trajectories
                    and bool(getattr(
                        self.configs,
                        "csk_catf_validation_anchor_from_label",
                        False,
                    ))
                ):
                    validation_anchor = float(calibration_labels[offset])
                filtered_parts.append(self._catf_with_gains(
                    raw[offset:stop],
                    self.causal_decrease_gain,
                    self.causal_increase_gain,
                    initial_anchor=validation_anchor,
                ))
                offset = stop
            filtered = np.concatenate(filtered_parts)
            fused = raw + self.catf_blend_alpha * (filtered - raw)
        offset = 0
        bearing_mse = []
        for length in calibration_lengths:
            stop = offset + length
            bearing_mse.append(float(np.mean(
                (fused[offset:stop] - calibration_labels[offset:stop]) ** 2
            )))
            offset = stop
        self.selective_fusion_alpha_override = selected_selective_alpha
        return {
            "validation_macro_MSE": float(np.mean(bearing_mse)),
            "temporal_correction_scale": 0.0,
            "dual_fusion_alpha": self.catf_blend_alpha,
            "selective_fusion_alpha": self.selective_fusion_alpha_override,
            "selective_raw_reference_macro_MSE": reference_macro_mse,
            "selective_raw_selected_macro_MSE": float(selected_gate[1]),
            "selective_raw_improved_bearing_fraction": float(selected_gate[4]),
            "selective_raw_max_worsening_ratio": float(selected_gate[5]),
            "selective_raw_relative_improvement": float(selected_gate[6]),
            "catf_calibration_uses_full_learning_trajectories": bool(
                uses_full_learning_trajectories
            ),
            "catf_decrease_gain": self.causal_decrease_gain,
            "catf_increase_gain": self.causal_increase_gain,
        }

    def get_model_name(self):
        return self.model_name

    def get_koopman_matrix(self):
        return self.koopman.weight
