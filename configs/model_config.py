"""Configuration for the RATK contractive Koopman backbone."""


class ModelConfig:
    """Configuration of the final RATK backbone (no alternative model types)."""

    def __init__(self, seq_len, enc_in, pred_len=1, model_type="ratk_backbone"):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.model_type = model_type
        self.koopman_dim = 48
        self.koopman_hidden_dim = 96
        self.koopman_reconstruction_weight = 1.0
        self.koopman_prediction_weight = 1.0
        self.koopman_magnitude_consistency_weight = 1.0
        self.koopman_linearity_weight = 1.0
        self.koopman_target_spectral_radius = 0.95
        self.semigroup_horizons = min(3, int(seq_len) - 1)
        self.semigroup_loss_weight = 0.1
        self.health_consistency_weight = 0.02
        self.consensus_decay = 0.5
        self.dropout = 0.0
        self.learning_rate = 1e-3
