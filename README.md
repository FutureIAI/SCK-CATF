# SCK-CATF: Bearing RUL Prediction with Semigroup-Consistent Koopman and Causal Asymmetric Trend Filtering

This repository contains the companion code for the manuscript **"SCK-CATF"**, which is currently **under review and not yet published**. It implements a deep-Koopman-operator-based remaining useful life (RUL) prediction model for rolling bearings, together with the Causal Asymmetric Trend Filtering (CATF) postprocessor. All training, validation, and confirmation experiments are carried out on the two public bearing degradation datasets **XJTU-SY** and **FEMTO-ST (PHM2012)**.

> **Intellectual Property Notice**
>
> This code is released solely for peer review and academic reference. The
> associated manuscript is under review. All rights, including copyright,
> patent rights, and any other intellectual property rights in the methods
> and software contained in this repository, are reserved by the authors.
> **No license is granted.** Redistribution, modification, commercial use,
> or reuse of any part of this code — in whole or in part — without prior
> written permission from the authors is prohibited. This notice will be
> updated upon formal publication of the paper.

## Method Overview

- **SCK (Semigroup-Consistent Koopman)**: on top of a deep Koopman backbone, a finite-horizon semigroup-consistency constraint together with scale-orthogonality/spectral regularization keeps the multi-step latent evolution self-consistent with the single-step evolution, yielding consistent latent dynamics at diagnostic horizons h=1,2,3.
- **CATF (Causal Asymmetric Trend Filtering)**: a causal first-order trend filter that only uses past information. It smooths step-to-step jitter of the predicted trajectory through a physical time constant (270 s by default), with the recursive form

$$
\text{output}_t = \text{raw}_t + \beta * (\text{catf\_state}_t - \text{raw}_t)
$$

where $\beta$ is the residual blending coefficient, selected exclusively by validation screening on training bearings.

## Model Chain

| File                                      | Model                                 | Role                                                               |
| ----------------------------------------- | ------------------------------------- | ------------------------------------------------------------------ |
| `models/deep_koopman.py`                  | `DeepKoopmanRULModel`                 | Base Koopman backbone (control model)                              |
| `models/semigroup_consistent_koopman.py`  | `SemigroupConsistentKoopmanRULModel`  | SCK: semigroup-consistency constraints (extends Base)              |
| `models/conditioned_semigroup_koopman.py` | `ConditionedSemigroupKoopmanRULModel` | Full SCK-CATF model (with the causal multi-scale degradation path) |

All models are created through `ModelFactory` in `models/factory.py`, registered under the names `koopman` / `semigroup_consistent_koopman` / `semigroup_koopman_catf`, etc. (the legacy key `step_consistent_koopman` remains as an alias). The final model hyperparameters are locked in `configs/sck_catf_defaults.py` (`FINAL_MODEL_KWARGS`).

## Repository Layout

```
SCK-CATF/
├── scripts/                   # End-to-end experiment pipeline (see below)
│   ├── 01_XJTU_RawDataRead.py ... 17_CATF_FilterComparison.py
│   └── analyze_trajectory_quality.py  # Auxiliary trajectory-quality analysis
├── configs/                   # Experiment/model/dataset configs and locked hyperparameters
├── models/                    # Model definitions (Base / SCK / SCK-CATF) and factory
├── trainers/                  # Training loop (ModelTrainer)
├── experiments/               # Experiment runner and shared protocols
│   ├── experiment_runner.py   #   core runner ExperimentRunner
│   ├── split_protocol.py      #   condition-stratified split protocol (joint train/test split)
│   └── screen_utils.py        #   shared screening utilities (metrics, resumption, CATF state)
└── data_processing/           # Data pipeline, feature extraction, wavelet denoising
```

## Experiment Pipeline

All pipeline scripts live in `scripts/` and are run from the repository root
(e.g. `python scripts/01_XJTU_RawDataRead.py`).

> **Withheld stages.** Stage 2 (hyperparameter screening, scripts 06–09:
> sequence-length and CATF β screens) and Stage 5 (literature baseline
> comparison, script 18) are intentionally **not included** in this
> repository while the manuscript is under review, because they encode
> method-sensitive selection rules and locked evaluation protocols. The
> retained scripts consume the corresponding parameter values only through
> the locked constants documented in each script. The withheld materials
> will be released together with the remaining materials upon formal
> publication.

### Stage 1: Data Preparation (scripts 01–05)

| Script                                     | Function                                                                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/01_XJTU_RawDataRead.py`           | Read raw XJTU-SY CSV files into the unified raw archive (`outputs/xjtu_sy/xjtu_sy_raw.npz` + manifest)                          |
| `scripts/02_XJTU_FeatureEngineering.py`    | XJTU-SY dual-channel 34-dim statistical feature extraction + wavelet denoising (`outputs/xjtu_sy/bearing_features/` + manifest) |
| `scripts/03_FEMTOST_RawDataRead.py`        | Read raw FEMTO-ST/PRONOSTIA CSV files into the unified raw archive                                                              |
| `scripts/04_FEMTOST_FeatureEngineering.py` | FEMTO-ST dual-channel feature extraction (isomorphic `[N, 2, 34]` output, same as XJTU-SY)                                      |
| `scripts/05_FEMTOST_SplitProtocol.py`      | Validate and export the locked FEMTO-ST train/test split protocol                                                               |

### Stage 3: Model Validation, Confirmation, and Dynamics Diagnostics (scripts 10–15)

| Script                                        | Function                                                                               |
| --------------------------------------------- | -------------------------------------------------------------------------------------- |
| `scripts/10_SCK_ValidationScreen.py`          | SCK candidate-config screen on training bearings (official test bearings never loaded) |
| `scripts/11_SCK_Confirmation.py`              | Three-seed SCK confirmation evaluation on the fixed split                              |
| `scripts/12_SCK_DynamicsDiagnostics.py`       | h=1,2,3 multi-step dynamics diagnostics on locked checkpoints (Base vs SCK)            |
| `scripts/13_BaseKoopman_Confirmation.py`      | Retrain the unconstrained Base Koopman control under the final SCK protocol            |
| `scripts/14_SCK_JointDynamicsValidation.py`   | Joint RUL + multi-step dynamics validation screen on training bearings                 |
| `scripts/15_SCK_JointDynamicsConfirmation.py` | Final confirmation of the locked configuration on the official test bearings           |

### Stage 4: Statistics and Postprocessor Comparison (scripts 16–17)

| Script                                | Function                                                                                              |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `scripts/16_SCK_PairedStatistics.py`  | Bearing-clustered paired statistical tests (locked H=3 experiments)                                   |
| `scripts/17_CATF_FilterComparison.py` | Matched-memory causal filter comparison (CATF vs EMA / sliding-window mean / median / Savitzky–Golay) |

## Usage

### Environment

```bash
pip install -r requirements.lock.txt
```

### Data

- **XJTU-SY**: place the dataset at the path pointed to by `XJTU_ROOT` in `scripts/01_XJTU_RawDataRead.py` (or set the `XJTU_SY_DATA_ROOT` environment variable).
- **FEMTO-ST (PHM2012)**: place `FEMTOBearingDataSet` at the path pointed to by `--dataset-root` in `scripts/03_FEMTOST_RawDataRead.py` (the default can be overridden via the command-line argument or the `FEMTO_ST_DATA_ROOT` environment variable).

### Execution Order

Run the scripts in numerical order from the repository root:

```bash
python scripts/01_XJTU_RawDataRead.py
python scripts/02_XJTU_FeatureEngineering.py
python scripts/03_FEMTOST_RawDataRead.py
python scripts/04_FEMTOST_FeatureEngineering.py
python scripts/05_FEMTOST_SplitProtocol.py
# scripts 06-09: hyperparameter screens (withheld until publication)
# scripts 10-17: validation, confirmation, diagnostics, statistics, and filter comparison
# script 18: literature baseline comparison (withheld until publication)
```

All experiment outputs are written to the `outputs/` directory. Screening scripts support resumption: rerunning after an interruption automatically skips already completed configurations.

## Key Protocol Points

- **Two-fold condition-stratified bearing exchange**: during hyperparameter screening, each operating condition contributes one bearing for training and its paired bearing for validation; official external test bearings are never loaded in any screening stage.
- **Joint-condition train/test split**: the final confirmation stage uses the locked train/test bearing combinations provided by `get_joint_train_test_split` in `experiments/split_protocol.py`.
- **Three-seed confirmation**: key conclusions are repeated under three random seeds; seeds are averaged within each bearing first, followed by bearing-level bootstrap statistics.
