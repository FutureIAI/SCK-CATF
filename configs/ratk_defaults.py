"""Locked RATK hyperparameters and dataset operating points used in the paper."""

SEEDS = (42, 103, 2023)

DATASET_CONFIG = {
    "xjtu": {
        "seq_len": 4,
        "forecast_hold_steps": 0,
        "sampling_interval_seconds": 60.0,
        "init_blend": 1.0 / 6.0,
        "lr_backbone": 1e-5,
        "rate_lambda": 0.995,
    },
    "phm": {
        "seq_len": 15,
        "forecast_hold_steps": 2,
        "sampling_interval_seconds": 10.0,
        "init_blend": 0.9,
        "lr_backbone": 1e-4,
        "rate_lambda": 0.998,
    },
}

TRAIN_CONFIG = {
    "epochs": 3,
    "batch_size": 4,
    "sequence_length": 16,
    "stride": 16,
    "lr_head": 1e-3,
    "aux_weight": 0.1,
    "monotone_output_weight": 0.5,
    "init_decrease": 0.2,
    "init_increase": 0.0,
    "up_consistency_weight": 0.1,
}
