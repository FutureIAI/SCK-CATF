"""Model configurations for the SCK-CATF paper model chain."""


class ModelConfig:
    """Create the default configuration for one registered model type."""

    def __init__(
        self, seq_len, enc_in, pred_len=1, model_type="semigroup_koopman_catf"
    ):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.model_type = model_type
        self.dropout = 0.2
        self.learning_rate = 5e-5

        if model_type in (
            "conditioned_semigroup_koopman",
            "semigroup_koopman_catf",
        ):
            # Shared Koopman core with direct multi-step latent semigroup
            # supervision and a validation-gated selective readout.
            self.koopman_dim = 32
            self.koopman_hidden_dim = 64
            self.hidden_layers = 3
            self.dropout = 0.1
            self.activation = "relu"
            self.koopman_reconstruction_weight = 1.0
            self.koopman_prediction_weight = 1.0
            self.koopman_linearity_weight = 1.0
            self.koopman_target_spectral_radius = 0.95
            self.csk_use_semigroup_loss = True
            self.csk_semigroup_horizons = 3
            self.csk_stability_weight = 0.01
            self.csk_rul_loss_weight = 1.0
            self.csk_semigroup_loss_weight = 1.0
            self.csk_stability_loss_weight = 0.01
            self.csk_use_catf = True
            self.csk_catf_initial_anchor = None
            self.test_causal_decrease_gain = 0.20
            self.test_causal_increase_gain = 0.0

        elif model_type in {
            "koopman", "deep_koopman",
            "semigroup_consistent_koopman", "step_consistent_koopman",
        }:
            self.koopman_dim = 32
            self.koopman_hidden_dim = 64
            self.koopman_reconstruction_weight = 1.0
            self.koopman_prediction_weight = 1.0
            self.koopman_linearity_weight = 1.0
            self.koopman_target_spectral_radius = 0.95
            self.dropout = 0.0
            self.learning_rate = 1e-3
            if model_type in {
                "semigroup_consistent_koopman", "step_consistent_koopman",
            }:
                self.sck_semigroup_horizons = min(3, self.seq_len - 1)
                self.sck_semigroup_loss_weight = 5e-4
                self.sck_horizon_decay = 1.0
                self.sck_warmup_fraction = 0.0
                self.sck_ramp_end_fraction = 0.0
                self.sck_readout_mode = "terminal"
                self.sck_consensus_decay = 0.5
                self.sck_use_catf = False
                self.sck_catf_decrease_gain = 0.2
                self.sck_catf_increase_gain = 0.0
                self.sck_catf_blend_alpha = 1.0
                self.sck_catf_initial_anchor = 1.0

        else:
            available = (
                "koopman, deep_koopman, semigroup_consistent_koopman, "
                "conditioned_semigroup_koopman, semigroup_koopman_catf"
            )
            raise ValueError(
                f"Unknown model type: {model_type}. Available: {available}"
            )
