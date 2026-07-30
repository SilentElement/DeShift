# DeShift

DeShift is a probabilistic multivariate time-series forecasting framework for distribution shift. It decomposes each forecast into a deterministic center and a generated residual distribution:

\[
\hat{y}^{(m)} = \mu_{\mathrm{Chronos2}} + \hat{r}^{(m)}.
\]

The implementation contains three main mechanisms:

1. A frozen Chronos2 condition model supplies the deterministic forecasting center.
2. Scalar moment adapters attached to Chronos2 RMSNorm layers are calibrated on chronologically ordered validation windows with recency weighting.
3. PatchDN generates residual samples and uses balanced SwAV prototypes to represent recurring uncertainty patterns.

The original Chronos2 parameters remain frozen. The selected adapter state is fixed during residual-diffusion training and evaluation.
Residual-diffusion checkpoints are selected only by validation loss. The selected checkpoint is restored before the test split is evaluated once.
The evaluation RNG is reset from `--seed`, so testing a saved checkpoint reproduces the same Monte Carlo trajectories whether it follows training or runs in a separate process.

## Structure

- `models/condition_models/Chronos2.py`: frozen Chronos2 wrapper and differentiable adapter path.
- `utils/condition_norm_adapter.py`: scalar RMSNorm moment adapters.
- `models/denoise_models/PatchDN.py`: residual denoiser, prototype selection, Sinkhorn assignment, and swapped prediction loss.
- `models/exp/exp_main.py`: adapter calibration, residual-diffusion training, sampling, and evaluation.
- `models/diffusion_models/`: diffusion process and residual reconstruction.
- `models/samplers/`: DPM-Solver implementation.
- `runner.py`: command-line entry point.
- `scripts/run_etth2.sh`: minimal training example.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Chronos2 can be loaded from `amazon/chronos-2` or from a local Hugging Face snapshot. Datasets and pretrained weights are intentionally not included.

## Data layout

The runner accepts the standard D3U/Time-Series-Library CSV format. A typical ETT directory is:

```text
datasets/
└── ETT-small/
    └── ETTh2.csv
```

The dataset scaler is fitted only on the training split. Validation windows used for moment-adapter calibration are processed chronologically without shuffling.

## Training

```bash
DATA_ROOT=/path/to/ETT-small \
CHRONOS_MODEL=amazon/chronos-2 \
bash scripts/run_etth2.sh
```

The example uses a 720-step context, a 192-step horizon, 40 global prototypes, five adapter-calibration epochs, and a 20-step DPM-Solver. Batch sizes can be overridden through environment variables.
Set `GPU`, `NUM_WORKERS`, and `CHRONOS_DEVICE_MAP` to match the local hardware. Hugging Face uses its standard endpoint unless the caller explicitly sets `HF_ENDPOINT`.

## Main options

```text
--condition_norm_moment_adapter
--condition_norm_moment_adapter_val_epochs 5
--condition_norm_moment_adapter_recency_floor 0.5
--condition_norm_moment_adapter_recency_power 1.0
--condition_prototype_num 40
--condition_prototype_scope global
--condition_prototype_mode hard
--condition_prototype_swav_weight 0.1
--condition_prototype_swav_sinkhorn_epsilon 0.05
--condition_prototype_swav_sinkhorn_iterations 3
```

## Outputs

Checkpoints, generated trajectories, metrics, logs, datasets, and runtime caches are excluded from version control by default.

## Acknowledgement

This implementation extends the D3U forecasting framework and uses Amazon Chronos2 as the frozen deterministic condition model.
