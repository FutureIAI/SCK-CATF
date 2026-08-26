"""Compact Deep Koopman model for bearing RUL prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLifePredictionModel


class DeepKoopmanRULModel(nn.Module, BaseLifePredictionModel):
    """Plain autoencoder with one shared linear Koopman operator."""

    supports_auxiliary_loss = True

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.model_name = "DeepKoopman"
        self.build_model()

    def build_model(self):
        self.enc_in = int(self.configs.enc_in)
        self.seq_len = int(self.configs.seq_len)
        self.koopman_dim = int(getattr(self.configs, "koopman_dim", 32))
        self.hidden_dim = int(getattr(self.configs, "koopman_hidden_dim", 64))
        self.reconstruction_weight = float(
            getattr(self.configs, "koopman_reconstruction_weight", 1.0)
        )
        self.prediction_weight = float(
            getattr(self.configs, "koopman_prediction_weight", 1.0)
        )
        self.linearity_weight = float(
            getattr(self.configs, "koopman_linearity_weight", 1.0)
        )
        self.target_spectral_radius = float(
            getattr(
                self.configs,
                "koopman_target_spectral_radius",
                getattr(self.configs, "koopman_linearity_target_radius", 0.95),
            )
        )

        if min(self.enc_in, self.seq_len, self.koopman_dim, self.hidden_dim) < 1:
            raise ValueError("Deep Koopman dimensions must be positive")
        if (
            min(
                self.reconstruction_weight,
                self.prediction_weight,
                self.linearity_weight,
            )
            < 0.0
        ):
            raise ValueError("Deep Koopman loss weights cannot be negative")
        if not 0.0 < self.target_spectral_radius < 1.0:
            raise ValueError("koopman_target_spectral_radius must be in (0, 1)")

        self.encoder = nn.Sequential(
            nn.Linear(self.enc_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.koopman_dim),
        )

        self.koopman_operator = nn.Linear(
            self.koopman_dim, self.koopman_dim, bias=False
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.koopman_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.enc_in),
        )
        self.rul_head = nn.Sequential(
            nn.Linear(self.koopman_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _flatten_if_needed(x):
        if x.ndim == 5:
            batch, segments, segment_len, channels, features = x.shape
            return x.reshape(batch, segments * segment_len, channels * features)
        if x.ndim == 4:
            batch, seq_len, channels, features = x.shape
            return x.reshape(batch, seq_len, channels * features)
        return x

    def _validate_input(self, x):
        if x.ndim != 3:
            raise ValueError(
                "DeepKoopman expects [batch, time, features] or a channel-"
                "separated 4D/5D equivalent"
            )
        if tuple(x.shape[1:]) != (self.seq_len, self.enc_in):
            raise ValueError(
                f"Expected [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x.shape)}"
            )

    def transition(self, latent_state, steps=1):
        """Apply the shared linear operator ``K`` for ``steps`` iterations."""

        steps = int(steps)
        if steps < 0:
            raise ValueError("Koopman transition steps cannot be negative")
        for _ in range(steps):
            latent_state = self.koopman_operator(latent_state)
        return latent_state

    def forward(self, x, return_aux=False):
        x = self._flatten_if_needed(x)
        self._validate_input(x)

        z = self.encoder(x)
        reconstruction = self.decoder(z)

        # T0 signal-prediction path: z_t -> K z_t -> decoder.
        one_step_latents = self.transition(z[:, :-1], steps=1)
        one_step_prediction = self.decoder(one_step_latents)

        # T0 RUL path: z_T -> K z_T -> RULHead.
        prediction_latent = self.transition(z[:, -1], steps=1)
        prediction = self.rul_head(prediction_latent)

        if not return_aux:
            return prediction
        return {
            "prediction": prediction,
            "input_features": x,
            "latent_states": z,
            "reconstruction": reconstruction,
            "one_step_prediction": one_step_prediction,
        }

    def compute_auxiliary_loss_terms(self, model_output):
        """Return the two auxiliary terms used by T0."""

        reconstruction_loss = F.mse_loss(
            model_output["reconstruction"], model_output["input_features"]
        )

        predicted_features = model_output["one_step_prediction"]
        target_features = model_output["input_features"][:, 1:]
        signal_mse = F.mse_loss(predicted_features, target_features)
        predicted_magnitude = torch.linalg.vector_norm(
            predicted_features, ord=2, dim=-1
        )
        target_magnitude = torch.linalg.vector_norm(target_features, ord=2, dim=-1)
        magnitude_consistency = F.mse_loss(predicted_magnitude, target_magnitude)
        prediction_loss = signal_mse + magnitude_consistency
        linearity_loss = self.compute_linearity_regularization_loss(
            model_output["latent_states"]
        )
        return {
            "reconstruction": reconstruction_loss,
            "prediction": prediction_loss,
            "linearity": linearity_loss,
        }

    def compute_auxiliary_loss(self, model_output, labels=None):
        """Return the weighted reconstruction, prediction, and linearity loss."""

        del labels
        terms = self.compute_auxiliary_loss_terms(model_output)
        return (
            self.reconstruction_weight * terms["reconstruction"]
            + self.prediction_weight * terms["prediction"]
            + self.linearity_weight * terms["linearity"]
        )

    def get_model_name(self):
        return self.model_name

    def get_koopman_matrix(self, latent_state=None):
        """Return the single global Koopman matrix used by the model."""

        if latent_state is not None and latent_state.shape[-1] != self.koopman_dim:
            raise ValueError(
                f"Expected latent dimension {self.koopman_dim}, "
                f"got {latent_state.shape[-1]}"
            )
        return self.koopman_operator.weight

    def compute_linearity_regularization_loss(self, latent_states):
        r"""Return ``||K^T K - rho_target^2 I||_F``."""

        del latent_states
        matrix = self.get_koopman_matrix()
        gram = matrix.transpose(-1, -2) @ matrix
        identity = torch.eye(
            self.koopman_dim,
            dtype=matrix.dtype,
            device=matrix.device,
        )
        error = gram - (self.target_spectral_radius**2) * identity
        return torch.linalg.matrix_norm(error, ord="fro")

    @torch.no_grad()
    def get_koopman_diagnostics(self):
        """Expose read-only K diagnostics without adding a training loss."""

        operator = (
            self.get_koopman_matrix().detach().to(device="cpu", dtype=torch.float64)
        )
        singular_values = torch.linalg.svdvals(operator)
        spectral_radius = torch.max(torch.abs(torch.linalg.eigvals(operator)))
        identity = torch.eye(operator.shape[0], dtype=operator.dtype)
        linearity_error = torch.linalg.matrix_norm(
            operator.transpose(-1, -2) @ operator
            - (self.target_spectral_radius**2) * identity,
            ord="fro",
        )
        return {
            "koopman_linearity_error": float(linearity_error.item()),
            "koopman_spectral_radius": float(spectral_radius.item()),
            "koopman_singular_value_mean": float(singular_values.mean().item()),
            "koopman_singular_value_std": float(
                singular_values.std(unbiased=False).item()
            ),
            "koopman_singular_value_min": float(singular_values.min().item()),
            "koopman_singular_value_max": float(singular_values.max().item()),
        }
