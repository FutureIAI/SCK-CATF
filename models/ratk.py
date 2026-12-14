"""RATK: Rate-Aware Trend-Koopman model for bearing RUL prediction.

This module contains the final model reported in the paper:
  * ``ContractiveKoopmanBackbone``: the contractive Koopman backbone with an
    exact contractive generator, finite-step semigroup consistency,
    health-projection consistency, and a latent-consensus readout;
  * ``TrendHead``: the direction-conditioned trend module with a learned
    direction gate blending strong- and weak-descent contractive operators,
    asymmetric falling/rising gains, and a learned per-condition fusion
    coefficient.  In the final RATK model the trend state does not enter the
    latent propagation path; it acts on operator selection and output fusion;
  * ``RATKModel``: the joint model used for fine-tuning and evaluation.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalTemporalResidual(nn.Module):
    """Causal depthwise temporal residual encoder with causal self-attention."""

    def __init__(self, feature_dim):
        super().__init__()
        self.convolutions = nn.ModuleList([
            nn.Conv1d(
                feature_dim,
                feature_dim,
                kernel_size=3,
                dilation=dilation,
                groups=feature_dim,
            )
            for dilation in (1, 2, 4)
        ])
        self.channel_mix = nn.Linear(feature_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)
        hidden_dim = 64
        self.attention_input = nn.Linear(feature_dim, hidden_dim)
        self.attention = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=2 * hidden_dim,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.attention_output = nn.Linear(hidden_dim, feature_dim)

    def forward(self, x):
        residual = x
        tokens = x.transpose(1, 2)
        for convolution in self.convolutions:
            padding = convolution.dilation[0] * (convolution.kernel_size[0] - 1)
            tokens = tokens + F.gelu(convolution(F.pad(tokens, (padding, 0))))
        tokens = tokens.transpose(1, 2)
        sequence_length = tokens.shape[1]
        causal_mask = torch.triu(
            torch.full(
                (sequence_length, sequence_length),
                float("-inf"),
                device=tokens.device,
                dtype=tokens.dtype,
            ),
            diagonal=1,
        )
        attended = self.attention(
            self.attention_input(tokens), src_mask=causal_mask
        )
        tokens = tokens + self.attention_output(attended)
        return self.norm(residual + self.channel_mix(tokens))


class ContractiveKoopmanBackbone(nn.Module):
    """Contractive Koopman backbone with semigroup/health consistency."""

    supports_auxiliary_loss = True

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.model_name = "RATKBackbone"
        self.enc_in = int(configs.enc_in)
        self.seq_len = int(configs.seq_len)
        self.koopman_dim = int(getattr(configs, "koopman_dim", 48))
        self.hidden_dim = int(getattr(configs, "koopman_hidden_dim", 96))
        self.reconstruction_weight = float(
            getattr(configs, "koopman_reconstruction_weight", 1.0)
        )
        self.prediction_weight = float(
            getattr(configs, "koopman_prediction_weight", 1.0)
        )
        self.magnitude_consistency_weight = float(
            getattr(configs, "koopman_magnitude_consistency_weight", 1.0)
        )
        self.linearity_weight = float(
            getattr(configs, "koopman_linearity_weight", 1.0)
        )
        self.target_spectral_radius = float(
            getattr(configs, "koopman_target_spectral_radius", 0.95)
        )
        self.semigroup_horizons = int(
            getattr(configs, "semigroup_horizons", 3)
        )
        self.semigroup_loss_weight = float(
            getattr(configs, "semigroup_loss_weight", 0.1)
        )
        self.health_consistency_weight = float(
            getattr(configs, "health_consistency_weight", 0.02)
        )
        self.consensus_decay = float(getattr(configs, "consensus_decay", 0.5))
        if not 1 <= self.semigroup_horizons < self.seq_len:
            raise ValueError("semigroup_horizons must be in [1, seq_len - 1]")
        if not 0.0 < self.consensus_decay <= 1.0:
            raise ValueError("consensus_decay must be in (0, 1]")
        if min(self.enc_in, self.seq_len, self.koopman_dim, self.hidden_dim) < 1:
            raise ValueError("Koopman dimensions must be positive")

        self.encoder = nn.Sequential(
            nn.Linear(self.enc_in, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.koopman_dim),
        )
        self.temporal_encoder = _CausalTemporalResidual(self.enc_in)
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
        self.decay_raw = nn.Parameter(torch.zeros(self.koopman_dim))
        self.skew_raw = nn.Parameter(
            0.01 * torch.randn(self.koopman_dim, self.koopman_dim)
        )
        self.health_proj = nn.Linear(self.koopman_dim, 1)
        self.consensus_logit = nn.Parameter(
            torch.tensor(math.log(self.consensus_decay / (1.0 - self.consensus_decay)))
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
                "ContractiveKoopmanBackbone expects [batch, time, features] or "
                "a channel-separated 4D/5D equivalent"
            )
        if tuple(x.shape[1:]) != (self.seq_len, self.enc_in):
            raise ValueError(
                f"Expected [batch, {self.seq_len}, {self.enc_in}], "
                f"got {tuple(x.shape)}"
            )

    def encode_observations(self, x):
        x = self._flatten_if_needed(x)
        self._validate_input(x)
        return self.encoder(self.temporal_encoder(x))

    def get_koopman_matrix(self):
        decay = -F.softplus(self.decay_raw)
        skew = 0.5 * (self.skew_raw - self.skew_raw.t())
        return torch.matrix_exp(torch.diag(decay) + skew)

    def transition(self, latent_state, steps=1):
        steps = int(steps)
        if steps < 0:
            raise ValueError("Koopman transition steps cannot be negative")
        matrix = self.get_koopman_matrix()
        for _ in range(steps):
            latent_state = F.linear(latent_state, matrix)
        return latent_state

    def _rollout_consensus_paths(self, latent_states):
        matrix = self.get_koopman_matrix()
        powers = [None] * self.seq_len
        current = matrix
        for index in range(self.seq_len - 1, -1, -1):
            powers[index] = current
            current = matrix @ current
        stacked = torch.stack(powers, dim=0)
        return torch.einsum("bli,loi->blo", latent_states, stacked)

    def _consensus_weights(self, reference):
        ages = torch.arange(
            self.seq_len - 1, -1, -1,
            dtype=reference.dtype,
            device=reference.device,
        )
        decay = torch.sigmoid(self.consensus_logit)
        weights = decay ** ages
        return weights / torch.sum(weights)

    def readout_latent(self, latent_states):
        paths = self._rollout_consensus_paths(latent_states)
        weights = self._consensus_weights(paths)
        if weights.ndim == 2:
            return torch.einsum("bl,bld->bd", weights, paths)
        return torch.einsum("l,bld->bd", weights, paths)

    def forward(self, x, return_aux=False):
        x = self._flatten_if_needed(x)
        z = self.encode_observations(x)
        reconstruction = self.decoder(z)
        one_step_prediction = self.decoder(self.transition(z[:, :-1], steps=1))
        consensus_paths = self._rollout_consensus_paths(z)
        weights = self._consensus_weights(consensus_paths)
        if weights.ndim == 2:
            latent = torch.einsum("bl,bld->bd", weights, consensus_paths)
        else:
            latent = torch.einsum("l,bld->bd", weights, consensus_paths)
        prediction = self.rul_head(latent)
        if not return_aux:
            return prediction
        return {
            "prediction": prediction,
            "input_features": x,
            "latent_states": z,
            "reconstruction": reconstruction,
            "one_step_prediction": one_step_prediction,
            "consensus_paths": consensus_paths,
        }

    def compute_step_consistency_loss(self, latent_states):
        losses = []
        for horizon in range(1, self.semigroup_horizons + 1):
            rollout = self.transition(latent_states[:, :-horizon], steps=horizon)
            target = latent_states[:, horizon:].detach()
            losses.append(F.smooth_l1_loss(rollout, target))
        return torch.stack(losses).mean()

    def compute_health_consistency_loss(self, model_output):
        latent = model_output["latent_states"]
        losses = []
        for horizon in range(1, self.semigroup_horizons + 1):
            rolled = self.transition(latent[:, :-horizon], steps=horizon)
            target = latent[:, horizon:].detach()
            losses.append(
                F.smooth_l1_loss(
                    self.health_proj(rolled), self.health_proj(target)
                )
            )
        return torch.stack(losses).mean()

    def compute_linearity_regularization_loss(self):
        matrix = self.get_koopman_matrix()
        gram = matrix.transpose(-1, -2) @ matrix
        identity = torch.eye(
            self.koopman_dim, dtype=matrix.dtype, device=matrix.device
        )
        error = gram - (self.target_spectral_radius ** 2) * identity
        return torch.linalg.matrix_norm(error, ord="fro")

    def compute_auxiliary_loss_terms(self, model_output):
        reconstruction = F.mse_loss(
            model_output["reconstruction"], model_output["input_features"]
        )
        predicted = model_output["one_step_prediction"]
        target = model_output["input_features"][:, 1:]
        signal_mse = F.mse_loss(predicted, target)
        magnitude = F.mse_loss(
            torch.linalg.vector_norm(predicted, ord=2, dim=-1),
            torch.linalg.vector_norm(target, ord=2, dim=-1),
        )
        prediction = signal_mse + self.magnitude_consistency_weight * magnitude
        return {
            "reconstruction": reconstruction,
            "prediction": prediction,
            "linearity": self.compute_linearity_regularization_loss(),
            "step_consistency": self.compute_step_consistency_loss(
                model_output["latent_states"]
            ),
            "health_consistency": self.compute_health_consistency_loss(
                model_output
            ),
        }

    def compute_auxiliary_loss(self, model_output, labels=None):
        del labels
        terms = self.compute_auxiliary_loss_terms(model_output)
        return (
            self.reconstruction_weight * terms["reconstruction"]
            + self.prediction_weight * terms["prediction"]
            + self.linearity_weight * terms["linearity"]
            + self.semigroup_loss_weight * terms["step_consistency"]
            + self.health_consistency_weight * terms["health_consistency"]
        )

    def get_model_name(self):
        return self.model_name

    @torch.no_grad()
    def get_koopman_diagnostics(self):
        operator = self.get_koopman_matrix().detach().cpu().double()
        singular_values = torch.linalg.svdvals(operator)
        spectral_radius = torch.max(torch.abs(torch.linalg.eigvals(operator)))
        identity = torch.eye(operator.shape[0], dtype=operator.dtype)
        linearity_error = torch.linalg.matrix_norm(
            operator.transpose(-1, -2) @ operator
            - (self.target_spectral_radius ** 2) * identity,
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


class TrendHead(nn.Module):
    """Direction-conditioned trend module for the final RATK model."""

    def __init__(self, latent_dim, hidden=16, init_decrease=0.2,
                 init_increase=0.0, init_blend=0.5):
        super().__init__()
        # The following parameter containers are kept initialized so that the
        # module has the exact parameter count and initialization order of the
        # reported model; they are not used in the final forward path.
        self.residual_gate = nn.Sequential(
            nn.Linear(2 + hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.residual_gate[0].weight, std=0.02)
        nn.init.zeros_(self.residual_gate[0].bias)
        nn.init.zeros_(self.residual_gate[-1].weight)
        nn.init.zeros_(self.residual_gate[-1].bias)
        self.residual_scale = nn.Parameter(torch.tensor(0.2))
        self.residual_gain_scale = nn.Parameter(torch.tensor(0.2))

        self.directional_gate = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.directional_gate[0].weight, std=0.02)
        nn.init.zeros_(self.directional_gate[0].bias)
        nn.init.normal_(self.directional_gate[-1].weight, std=0.02)
        nn.init.zeros_(self.directional_gate[-1].bias)
        self.cond_embed = nn.Embedding(3, hidden)
        nn.init.normal_(self.cond_embed.weight, std=0.02)
        self.cond_blend = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.cond_blend.weight)
        self.gate = nn.Sequential(
            nn.Linear(latent_dim + 2 + hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        nn.init.normal_(self.gate[0].weight, std=0.02)
        nn.init.zeros_(self.gate[0].bias)
        nn.init.normal_(self.gate[-1].weight, std=0.02)
        with torch.no_grad():
            down = math.log(init_decrease / (1.0 - init_decrease))
            upper = max(init_increase, 1e-4)
            up = math.log(upper / (1.0 - upper))
            self.gate[-1].bias.copy_(torch.tensor([down, up]))
        blend = min(max(init_blend, 1e-4), 1 - 1e-4)
        self.blend_logit = nn.Parameter(
            torch.tensor([math.log(blend / (1.0 - blend))])
        )

    def forward(self, z_windows, model, cond_ids=None, initial_state=None):
        batch, steps = z_windows.shape[0], z_windows.shape[1]
        state = (
            z_windows.new_full((batch, 1), 1.0)
            if initial_state is None
            else initial_state
        )
        if cond_ids is None:
            cond_ids = torch.zeros(batch, dtype=torch.long, device=z_windows.device)
        cond_ids = cond_ids.to(z_windows.device).long()
        cond_emb = self.cond_embed(cond_ids)
        cond_onehot = F.one_hot(cond_ids, num_classes=3).float()
        outputs = []
        for index in range(steps):
            z_window = z_windows[:, index]
            down = model.get_down_matrix()
            up = model.get_up_matrix()
            raw_down = model.readout(z_window, down)
            innovation0 = raw_down - state
            direction = torch.sigmoid(
                self.directional_gate(
                    torch.cat((z_window.mean(dim=1), innovation0), dim=-1)
                )
            ).squeeze(-1)
            matrix = (
                (1.0 - direction)[:, None, None] * down.unsqueeze(0)
                + direction[:, None, None] * up.unsqueeze(0)
            )
            raw = model.readout(z_window, matrix)
            innovation = raw - state
            features = torch.cat(
                (z_window.mean(dim=1), innovation, state, cond_emb), dim=-1
            )
            logits = self.gate(features)
            down_gain = torch.sigmoid(logits[:, 0:1])
            up_gain = torch.sigmoid(logits[:, 1:2])
            gain = torch.where(innovation < 0, down_gain, up_gain)
            state = state + gain * innovation
            beta = torch.sigmoid(self.blend_logit + self.cond_blend(cond_onehot))
            outputs.append(raw + beta * (state - raw))
        return torch.stack(outputs, dim=1), state


class RATKModel(nn.Module):
    """Final RATK model: contractive backbone + direction-conditioned trend head."""

    def __init__(self, backbone, hidden=16, init_decrease=0.2,
                 init_increase=0.0, init_blend=0.5):
        super().__init__()
        self.backbone = backbone
        self.koopman_dim = backbone.koopman_dim
        self.up_decay_raw = nn.Parameter(backbone.decay_raw.detach().clone())
        self.up_skew_raw = nn.Parameter(backbone.skew_raw.detach().clone())
        self.trend = TrendHead(
            self.koopman_dim,
            hidden=hidden,
            init_decrease=init_decrease,
            init_increase=init_increase,
            init_blend=init_blend,
        )

    def encode_observations(self, x):
        return self.backbone.encode_observations(x)

    def decoder(self, latent_state):
        return self.backbone.decoder(latent_state)

    def transition(self, latent_state, steps=1):
        return self.backbone.transition(latent_state, steps=steps)

    def compute_auxiliary_loss(self, model_output, labels=None):
        return self.backbone.compute_auxiliary_loss(model_output, labels=labels)

    def get_down_matrix(self):
        return self.backbone.get_koopman_matrix()

    def get_up_matrix(self):
        decay = -F.softplus(self.up_decay_raw)
        skew = 0.5 * (self.up_skew_raw - self.up_skew_raw.t())
        return torch.matrix_exp(torch.diag(decay) + skew)

    def readout(self, z_window, matrix):
        if matrix.ndim == 2:
            matrix = matrix.unsqueeze(0).expand(z_window.shape[0], -1, -1)
        length = z_window.shape[1]
        powers = [None] * length
        current = matrix
        for index in range(length - 1, -1, -1):
            powers[index] = current
            current = torch.matmul(matrix, current)
        stacked = torch.stack(powers, dim=0)
        paths = torch.einsum("bti,tbji->btj", z_window, stacked)
        weights = self.backbone._consensus_weights(paths)
        if weights.ndim == 2:
            latent = torch.einsum("bl,bld->bd", weights, paths)
        else:
            latent = torch.einsum("l,bld->bd", weights, paths)
        return self.backbone.rul_head(latent)

    def forward_sequence(self, z_windows, cond_ids=None, initial_state=None):
        return self.trend(z_windows, self, cond_ids=cond_ids, initial_state=initial_state)
