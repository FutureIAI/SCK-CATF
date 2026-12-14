# RATK: Rate-Aware Trend–Koopman Dynamics for Rolling Bearing Remaining Useful Life Prediction

This repository contains the companion code for the manuscript **"Rate-Aware Trend–Koopman Dynamics for Rolling Bearing Remaining Useful Life Prediction" (RATK)**, which is currently **under review and not yet published**. RATK couples a contractive Koopman propagation backbone with a jointly trained direction-conditioned trend module for rolling-bearing remaining useful life (RUL) prediction. All experiments use the two public bearing degradation datasets **XJTU-SY** and **FEMTO-ST (PHM2012)** under one strictly causal measurement protocol.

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

- **Contractive Koopman backbone**: an exact contractive generator $K=\exp(G)$ with $G=-\operatorname{diag}(\operatorname{softplus}(a))+\tfrac12(S-S^\top)$, finite-step semigroup consistency, health-projection consistency, a learned latent-consensus readout, and a causal temporal encoder.
- **Direction-conditioned trend module**: a learned direction gate blends strong- and weak-descent contractive operators, a recurrent trend state is updated with asymmetric falling/rising gains, and a learned per-condition fusion coefficient combines the trend state with the operator readout. A soft rate cone regularizes output rebounds without hard monotonicity.
- The backbone and trend module are fine-tuned jointly. In the final RATK model the trend state does not enter the latent propagation path; it acts only on operator selection and output fusion.

## Repository Layout

```
RATK/
├── models/
│   ├── ratk.py                # ContractiveKoopmanBackbone, TrendHead, RATKModel
│   └── factory.py             # Creates the RATK contractive Koopman backbone
├── configs/
│   ├── ratk_defaults.py       # Locked dataset operating points and fine-tuning settings
│   ├── ratk_backbone.json     # Backbone training configuration
│   ├── model_config.py        # Backbone configuration class
│   └── experiment_config.py   # Dataset split and experiment configuration
├── scripts/
│   ├── 01_XJTU_RawDataRead.py
│   ├── 02_XJTU_FeatureEngineering.py
│   ├── 03_FEMTOST_RawDataRead.py
│   ├── 04_FEMTOST_FeatureEngineering.py
│   ├── 05_FEMTOST_SplitProtocol.py
│   ├── 06_Backbone_Pretrain.py    # Pretrain the contractive Koopman backbone
│   ├── 07_RATK.py                 # Train/evaluate the final RATK model
│   ├── 08_RATK_Analysis.py        # Per-bearing and dataset metrics
│   └── ratk_backbone.py           # Data and checkpoint helpers
├── data_processing/           # Causal feature pipeline, wavelet denoising
├── experiments/               # Shared training/validation runner and split helpers
├── trainers/                  # Training loop
└── requirements.lock.txt
```

## Experiment Pipeline

Run all commands from the repository root. Outputs are written to `outputs/`.

### Stage 1: Data Preparation (scripts 01–05)

```bash
python scripts/01_XJTU_RawDataRead.py
python scripts/02_XJTU_FeatureEngineering.py --denoising-mode causal_wavelet
python scripts/03_FEMTOST_RawDataRead.py
python scripts/04_FEMTOST_FeatureEngineering.py --denoising-mode causal_wavelet
python scripts/05_FEMTOST_SplitProtocol.py --features-dir outputs/femto_st/bearing_features_causal_wavelet
```

RATK uses the causal feature caches `outputs/xjtu_sy/bearing_features_causal_wavelet/` and `outputs/femto_st/bearing_features_causal_wavelet/`.

### Stage 2: Backbone Pretraining (script 06)

```bash
python scripts/06_Backbone_Pretrain.py --datasets xjtu,phm --seeds 42,103,2023
```

The backbone is trained with the causal protocol: prefix-only wavelet features, a train-only scaler, causal initial-delta baseline correction, phase-blocked training-bearing validation for checkpoint selection, Adam, 100 epochs, batch size 128, learning rate 1e-3, weight decay 5e-4, and early-stopping patience 20. Each seed's checkpoint and frozen `normalization_state.npz` are copied to `outputs/backbone/{dataset}_s{seed}/`. Test bearings never enter training or selection.

### Stage 3: Final RATK Training and Evaluation (script 07)

```bash
python scripts/07_RATK.py --dataset xjtu --seed 42
python scripts/07_RATK.py --dataset phm --seed 42
```

The dataset-specific locked operating points from `configs/ratk_defaults.py` are applied automatically:

| Setting | XJTU-SY | PHM2012 |
| --- | ---: | ---: |
| Window length $L$ | 4 | 15 |
| Forecast hold $H$ | 0 | 2 |
| Backbone learning rate | $10^{-5}$ | $10^{-4}$ |
| Initial blend ratio | $1/6$ | 0.9 |
| Rate-cone constant $\lambda$ | 0.995 | 0.998 |

Fine-tuning uses 3 epochs, batch size 4, sequence length 16, stride 16, trend-module learning rate $10^{-3}$, auxiliary weight 0.1, rate-cone weight 0.5, and up-operator consistency weight 0.1. Per-bearing `{bearing}_pred.npz` files and `end_to_end.pt` are written to `outputs/ratk/{dataset}_s{seed}/`.

### Stage 4: Metrics Summary (script 08)

```bash
python scripts/08_RATK_Analysis.py
```

This writes per-bearing metrics (RMSE, MAE, PTV, maximum rise, rise fraction, late MAE), per-seed macro averages, and dataset-level summaries under `outputs/ratk/analysis/`.

> **Withheld stages.** Hyperparameter screening, ablation/control scripts, the literature-baseline comparison, and manuscript table/figure generation scripts are intentionally **not included** in this repository while the manuscript is under review. This repository contains only the final RATK model method. The withheld materials will be released upon formal publication.

## Usage

### Environment

```bash
pip install -r requirements.lock.txt
```

PyTorch is installed separately following the instructions at https://pytorch.org/get-started/locally/ (a CUDA build was used for the reported timings).

### Data

- **XJTU-SY**: place the dataset at the path pointed to by `XJTU_ROOT` in `scripts/01_XJTU_RawDataRead.py` (or set the `XJTU_SY_DATA_ROOT` environment variable).
- **FEMTO-ST (PHM2012)**: place `FEMTOBearingDataSet` at the path pointed to by `--dataset-root` in `scripts/03_FEMTOST_RawDataRead.py` (the default can be overridden via the command-line argument or the `FEMTO_ST_DATA_ROOT` environment variable).

### Full Execution Order

```bash
python scripts/01_XJTU_RawDataRead.py
python scripts/02_XJTU_FeatureEngineering.py --denoising-mode causal_wavelet
python scripts/03_FEMTOST_RawDataRead.py
python scripts/04_FEMTOST_FeatureEngineering.py --denoising-mode causal_wavelet
python scripts/05_FEMTOST_SplitProtocol.py --features-dir outputs/femto_st/bearing_features_causal_wavelet
python scripts/06_Backbone_Pretrain.py --datasets xjtu,phm --seeds 42,103,2023
python scripts/07_RATK.py --dataset xjtu --seed 42
python scripts/07_RATK.py --dataset phm --seed 42
python scripts/08_RATK_Analysis.py
```

The final paper uses seeds 42, 103, and 2023; run script 07 once per dataset and seed.

## Key Protocol Points

- **Dataset splits.** XJTU-SY uses six training bearings (`Bearing1_1`, `Bearing1_2`, `Bearing2_1`, `Bearing2_2`, `Bearing3_1`, `Bearing3_3`) and nine test bearings (`Bearing1_3`–`Bearing1_5`, `Bearing2_3`–`Bearing2_5`, `Bearing3_2`, `Bearing3_4`, `Bearing3_5`). PHM2012 follows the challenge protocol with six training bearings and eleven test bearings. Windows are isolated by bearing identity; no bearing appears in both training and test.
- **Strictly causal measurement chain.** Prefix-only causal wavelet features, a scaler fitted only on optimization windows of training bearings, causal initial-delta baseline correction, PHM2012 forecast hold $H=2$ (XJTU-SY $H=0$), and window-normalized RUL labels.
- **Evaluation unit.** The bearing is the statistical unit; seeds 42/103/2023 are averaged within each bearing before bearing-level macro aggregation.
- **Window lengths.** $L=4$ for XJTU-SY ($\Delta t=60$ s, first-to-last span 180 s) and $L=15$ for PHM2012 ($\Delta t=10$ s, span 140 s).
- **RATK operating points.** No latent injection; direction-conditioned strong/weak-descent operator pair; asymmetric falling/rising gains initialized at 0.2/0.0; blend ratio initialized at 1/6 (XJTU-SY) and 0.9 (PHM2012) and learned per condition; rate cone $\lambda=0.995$ (XJTU-SY) and 0.998 (PHM2012); output rate-cone weight 0.5.
