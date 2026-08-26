"""Locked SCK-CATF model kwargs shared by the training-pool screens.

These kwargs define the final Universal SCK-CATF architecture used by the
sequence-length and CATF beta screens on both datasets.  Only the physical
sampling interval differs between XJTU-SY (60 s) and FEMTO-ST (10 s).
"""

FINAL_MODEL_KWARGS = {
    'koopman_dim': 32,
    'koopman_hidden_dim': 64,
    'hidden_layers': 3,
    'dropout': 0.1,
    'activation': 'relu',
    'koopman_reconstruction_weight': 1.0,
    'koopman_prediction_weight': 1.0,
    'koopman_linearity_weight': 1.0,
    'koopman_target_spectral_radius': 0.95,
    'csk_use_semigroup_loss': True,
    'csk_semigroup_horizons': 3,
    'csk_stability_weight': 0.01,
    'csk_rul_loss_weight': 1.0,
    'csk_semigroup_loss_weight': 1.0,
    'csk_stability_loss_weight': 0.01,
    # Preserve the established SCK optimization path. The detached selective
    # readout is learned in parallel and is activated only by training-pool
    # validation evidence; no dataset/group/bearing-specific expert is used.
    'csk_use_selective_degradation_readout': True,
    'csk_selective_initial_alpha': 0.50,
    'csk_selective_readout_layers': 3,
    'csk_selective_readout_dropout': 0.0,
    'csk_selective_readout_loss_weight': 1.0,
    'csk_koopman_readout_loss_weight': 0.0,
    'csk_train_primary_koopman': True,
    'csk_selective_detach_koopman': True,
    'csk_use_catf': True,
    'csk_calibrate_selective_fusion': True,
    'csk_selective_fusion_alpha_candidates': (0.0, 0.25, 0.5, 0.75, 1.0),
    'csk_selective_min_relative_improvement': 0.50,
    'csk_selective_min_bearing_fraction': 1.0,
    'csk_selective_max_bearing_worsening_ratio': 1.05,
    'csk_catf_initial_anchor': 1.0,
    'csk_catf_validation_anchor_from_label': True,
    # One time-continuous CATF equation is shared by both datasets. Dense
    # acquisition scales only the injected residual, which prevents repeated
    # high-frequency corrections from overwhelming the base SCK prediction.
    'csk_catf_time_constant_seconds': 270.0,
    'csk_catf_blend_reference_interval_seconds': 60.0,
    'csk_sampling_interval_seconds': 60.0,
    'test_causal_decrease_gain': 0.20,
    'test_causal_increase_gain': 0.0,
}
