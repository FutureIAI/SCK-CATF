"""Basic-Koopman-compatible model with finite-step latent consistency.

This model intentionally inherits the encoder, decoder, one-step observation
loss, bounded RUL head, and scaled-orthogonal regularizer of
``DeepKoopmanRULModel``.  The only training-time addition is a robust loss that
matches repeated applications of the shared Koopman operator to future encoded
states.  This makes ``sck_semigroup_loss_weight=0`` an exact architectural
control for the SCK objective.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .deep_koopman import DeepKoopmanRULModel


class SemigroupConsistentKoopmanRULModel(DeepKoopmanRULModel):
    """Deep Koopman plus finite-step representation-consistency supervision."""

    def __init__(self, configs):
        super().__init__(configs)
        self.model_name = "SemigroupConsistentKoopman"
        self.semigroup_horizons = int(
            getattr(configs, "sck_semigroup_horizons", 3)
        )
        self.semigroup_loss_weight = float(
            getattr(configs, "sck_semigroup_loss_weight", 0.1)
        )
        self.horizon_decay = float(getattr(configs, "sck_horizon_decay", 1.0))
        self.warmup_fraction = float(
            getattr(configs, "sck_warmup_fraction", 0.0)
        )
        self.ramp_end_fraction = float(
            getattr(configs, "sck_ramp_end_fraction", 0.0)
        )
        self.readout_mode = str(
            getattr(configs, "sck_readout_mode", "terminal")
        )
        self.consensus_decay = float(
            getattr(configs, "sck_consensus_decay", 0.5)
        )
        self.register_buffer(
            "_training_progress", torch.tensor(1.0), persistent=False
        )
        self.use_catf = bool(getattr(configs, "sck_use_catf", False))
        self.catf_decrease_gain = float(
            getattr(configs, "sck_catf_decrease_gain", 0.2)
        )
        self.catf_increase_gain = float(
            getattr(configs, "sck_catf_increase_gain", 0.0)
        )
        self.catf_blend_alpha = float(
            getattr(configs, "sck_catf_blend_alpha", 1.0)
        )
        initial_anchor = getattr(configs, "sck_catf_initial_anchor", 1.0)
        self.catf_initial_anchor = (
            None if initial_anchor is None else float(initial_anchor)
        )
        if not 1 <= self.semigroup_horizons < self.seq_len:
            raise ValueError(
                "sck_semigroup_horizons must lie in [1, seq_len - 1]"
            )
        if self.semigroup_loss_weight < 0.0:
            raise ValueError("sck_semigroup_loss_weight must be non-negative")
        if not 0.0 < self.horizon_decay <= 1.0:
            raise ValueError("sck_horizon_decay must lie in (0, 1]")
        immediate = self.warmup_fraction == self.ramp_end_fraction == 0.0
        if not immediate and not (
            0.0 <= self.warmup_fraction < self.ramp_end_fraction <= 1.0
        ):
            raise ValueError(
                "SCK warm-up must be disabled with (0, 0) or satisfy "
                "0 <= warmup < ramp_end <= 1"
            )
        if self.readout_mode not in {
            "terminal", "latent_consensus", "prediction_consensus"
        }:
            raise ValueError(
                "sck_readout_mode must be terminal, latent_consensus, or "
                "prediction_consensus"
            )
        if not 0.0 < self.consensus_decay <= 1.0:
            raise ValueError("sck_consensus_decay must lie in (0, 1]")
        if not 0.0 <= self.catf_decrease_gain <= 1.0:
            raise ValueError("sck_catf_decrease_gain must lie in [0, 1]")
        if not 0.0 <= self.catf_increase_gain <= 1.0:
            raise ValueError("sck_catf_increase_gain must lie in [0, 1]")
        if not 0.0 <= self.catf_blend_alpha <= 1.0:
            raise ValueError("sck_catf_blend_alpha must lie in [0, 1]")

    def compute_step_consistency_loss(self, latent_states):
        """Match ``K^h z_t`` to the detached future encoding ``z_(t+h)``."""

        horizon_losses = []
        horizon_weights = []
        for horizon in range(1, self.semigroup_horizons + 1):
            rollout = self.transition(
                latent_states[:, :-horizon], steps=horizon
            )
            target = latent_states[:, horizon:].detach()
            horizon_losses.append(F.smooth_l1_loss(rollout, target))
            horizon_weights.append(self.horizon_decay ** (horizon - 1))
        weights = latent_states.new_tensor(horizon_weights)
        losses = torch.stack(horizon_losses)
        return torch.sum(weights * losses) / torch.sum(weights)

    def _rollout_consensus_paths(self, latent_states):
        """Propagate every observed state to the common next-time target."""

        matrix = self.koopman_operator.weight
        powers = [None] * self.seq_len
        current = matrix
        for index in range(self.seq_len - 1, -1, -1):
            powers[index] = current
            current = matrix @ current
        stacked = torch.stack(powers, dim=0)
        # Equivalent to F.linear(z_t, K ** (L-t)) for every time position,
        # evaluated in one batched contraction instead of O(L^2) Linear calls.
        return torch.einsum("bli,loi->blo", latent_states, stacked)

    def _consensus_weights(self, reference):
        ages = torch.arange(
            self.seq_len - 1, -1, -1,
            dtype=reference.dtype,
            device=reference.device,
        )
        weights = self.consensus_decay ** ages
        return weights / torch.sum(weights)

    def forward(self, x, return_aux=False):
        x = self._flatten_if_needed(x)
        self._validate_input(x)
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        one_step_latents = self.transition(z[:, :-1], steps=1)
        one_step_prediction = self.decoder(one_step_latents)
        consensus_paths = None
        if self.readout_mode == "terminal":
            prediction_latent = self.transition(z[:, -1], steps=1)
            prediction = self.rul_head(prediction_latent)
        else:
            consensus_paths = self._rollout_consensus_paths(z)
            weights = self._consensus_weights(consensus_paths)
            if self.readout_mode == "latent_consensus":
                prediction_latent = torch.einsum(
                    "l,bld->bd", weights, consensus_paths
                )
                prediction = self.rul_head(prediction_latent)
            else:
                path_predictions = self.rul_head(consensus_paths)
                prediction = torch.einsum(
                    "l,blq->bq", weights, path_predictions
                )
        if not return_aux:
            return prediction
        output = {
            "prediction": prediction,
            "input_features": x,
            "latent_states": z,
            "reconstruction": reconstruction,
            "one_step_prediction": one_step_prediction,
        }
        if consensus_paths is not None:
            output["consensus_paths"] = consensus_paths
        return output

    def set_training_progress(self, progress):
        self._training_progress.fill_(min(max(float(progress), 0.0), 1.0))

    def _step_consistency_scale(self):
        if self.warmup_fraction == self.ramp_end_fraction == 0.0:
            return 1.0
        progress = float(self._training_progress.item())
        if progress <= self.warmup_fraction:
            return 0.0
        if progress >= self.ramp_end_fraction:
            return 1.0
        return (
            (progress - self.warmup_fraction)
            / (self.ramp_end_fraction - self.warmup_fraction)
        )

    def compute_auxiliary_loss_terms(self, model_output):
        terms = super().compute_auxiliary_loss_terms(model_output)
        terms["step_consistency"] = self.compute_step_consistency_loss(
            model_output["latent_states"]
        )
        return terms

    def compute_auxiliary_loss(self, model_output, labels=None):
        del labels
        terms = self.compute_auxiliary_loss_terms(model_output)
        return (
            self.reconstruction_weight * terms["reconstruction"]
            + self.prediction_weight * terms["prediction"]
            + self.linearity_weight * terms["linearity"]
            + self.semigroup_loss_weight
            * self._step_consistency_scale()
            * terms["step_consistency"]
        )

    def postprocess_trajectory_predictions(self, predictions):
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        if not self.use_catf or predictions.size == 0:
            return predictions.astype(np.float32)
        state = (
            float(predictions[0])
            if self.catf_initial_anchor is None
            else self.catf_initial_anchor
        )
        filtered = np.empty_like(predictions)
        filtered[0] = state
        for index in range(1, predictions.size):
            innovation = float(predictions[index]) - state
            gain = (
                self.catf_decrease_gain
                if innovation < 0.0
                else self.catf_increase_gain
            )
            state += gain * innovation
            filtered[index] = state
        output = predictions + self.catf_blend_alpha * (
            filtered - predictions
        )
        return output.astype(np.float32)
