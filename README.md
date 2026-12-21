# DeShift

**DeShift: Mechanism-Aware Probabilistic Forecasting under Temporal Distribution Shift**

DeShift combines a calibrated point forecast with samples from a residual diffusion model. The training entry point is [runner.py](runner.py). The [benchmark launcher](scripts/train.sh) provides configurations for eight multivariate datasets with a history of 720 steps and a forecast horizon of 192 steps.

## Denoiser conditioning

**`prototype_only` is the new default.** For the previously reported DeShift results, use the [original additive implementation](https://github.com/SilentElement/DeShift/tree/1339d25ab913cdc76c5e5d1ed28c296559ed2583) with the original experimental settings. We have not benchmarked the new variant.

In both modes the calibrated forecast selects a prototype and serves as the center for reconstructing predictive samples. The modes differ in the conditioning vector passed to the Transformer blocks and the output layer.

| `PROTOTYPE_FUSION` | PatchDN conditioning vector |
| --- | --- |
| `prototype_only` (default) | Timestep embedding + selected prototype |
| `additive` (original) | Timestep embedding + (forecast embedding + selected prototype) |

```bash
# Preview the default and original training commands without running them
bash scripts/train.sh ETTh2 --dry-run
PROTOTYPE_FUSION=additive bash scripts/train.sh ETTh2 --dry-run
```

Remove `--dry-run` to train. The same switch works for all eight datasets and the ETTh2 wrapper. With `runner.py` or `main.py`, use `--condition_prototype_fusion additive` for the original mode. The CLI now defaults to hard selection from 40 global prototypes. For older commands that used no prototypes, pass `--condition_prototype_num 0`. For soft selection, specify `--condition_prototype_mode weighted`.

## Setup

Use Bash and a CUDA-capable NVIDIA GPU. Install a CUDA-enabled build of PyTorch compatible with your driver. The DPM-Solver sampler used by these configurations requires CUDA.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.is_available())'
```

The last command should print `True`. The launcher loads `amazon/chronos-2` from Hugging Face by default. Set `CHRONOS_MODEL` to a local snapshot directory to use downloaded weights. The dataset files and trained DeShift checkpoints are not bundled.

## Data and configurations

Place the files under `datasets/` in the repository or set `DATA_ROOT` to their common parent directory. For CSV datasets, use the Time-Series-Library layout with a `date` column and an `OT` target column. Solar-Energy is a headerless file with comma-separated values. The loader fits the scaler on the training split of each dataset.

| Dataset argument | File relative to DATA_ROOT | Variables | PatchDN width | Blocks | Train batch | Test batch | Chronos batch | Adapter batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | `ETT-small/ETTh1.csv` | 7 | 128 | 1 | 2048 | 64 | 512 | 16 |
| ETTh2 | `ETT-small/ETTh2.csv` | 7 | 128 | 1 | 2048 | 64 | 512 | 16 |
| ETTm1 | `ETT-small/ETTm1.csv` | 7 | 128 | 1 | 2048 | 64 | 512 | 16 |
| ETTm2 | `ETT-small/ETTm2.csv` | 7 | 128 | 1 | 2048 | 64 | 512 | 16 |
| Weather | `weather/weather.csv` | 21 | 256 | 1 | 384 | 32 | 256 | 8 |
| Solar-Energy | `Solar/solar_AL.txt` | 137 | 128 | 1 | 32 | 4 | 256 | 2 |
| Electricity | `electricity/electricity.csv` | 321 | 128 | 2 | 16 | 2 | 256 | 1 |
| Traffic | `traffic/traffic.csv` | 862 | 128 | 1 | 4 | 2 | 512 | 1 |

## Train and evaluate

Run these commands from the repository root. Use `--dry-run` to inspect the generated commands without loading data, downloading model weights or starting training.

```bash
bash scripts/train.sh all --dry-run
```

Choose one dataset by its name in the table. Each command trains a model and evaluates the validation-selected checkpoint on the test split.

```bash
bash scripts/train.sh ETTh1
bash scripts/train.sh ETTh2
bash scripts/train.sh ETTm1
bash scripts/train.sh ETTm2
bash scripts/train.sh Weather
bash scripts/train.sh Solar-Energy
bash scripts/train.sh Electricity
bash scripts/train.sh Traffic
```

To run all eight sequentially on a single GPU, use the following command. The launcher checks that all input files are present before training starts.

```bash
DATA_ROOT=/path/to/datasets bash scripts/train.sh all
```

The ETTh2 wrapper uses the same conditioning default with smaller batch sizes of 256, 32, 128 and 4, respectively.

```bash
DATA_ROOT=/path/to/ETT-small bash scripts/run_etth2.sh
```

### Runtime settings

- `SEED` defaults to 2021. Each command runs one seed. `TRAIN_EPOCHS` defaults to 100 and early stopping uses a patience of 15 epochs.
- `GPU` selects the CUDA device index, default 0. `CHRONOS_DEVICE_MAP` defaults to `cuda`.
- Override `TRAIN_BATCH_SIZE`, `TEST_BATCH_SIZE`, `CHRONOS_BATCH_SIZE` or `ADAPTER_BATCH_SIZE` to fit your hardware. Training and adapter batch sizes affect optimization.
- To reduce sampling memory, set `TEST_SAMPLE_DEPART` to a positive divisor of 100. For example, 10 generates ten groups of ten trajectories per window.

```bash
GPU=0 TEST_BATCH_SIZE=1 TEST_SAMPLE_DEPART=10 bash scripts/train.sh Traffic
```

## Implementation

1. [Chronos-2](models/condition_models/Chronos2.py) supplies the deterministic center. The original backbone parameters remain frozen.
2. The [Shift-Calibrated Adapter](utils/condition_norm_adapter.py) adjusts RMSNorm statistics using recency-weighted, chronologically ordered validation windows. After five calibration epochs, the adapter with the lowest unweighted validation MSE is frozen.
3. [PatchDN](models/denoise_models/PatchDN.py) embeds the forecast for each variable and selects one global prototype from a bank of 40 for each multivariate window. The default mode shares the selected prototype across variables and adds the timestep embedding. Only the additive mode also includes each variable's forecast embedding in this sum. The output layer flattens the patch tokens for each variable and projects them to the 192 residual values.
4. [Training and evaluation](models/exp/exp_main.py) use validation loss for diffusion checkpoint selection. The [sampler](models/samplers/dpm_sampler.py) generates 100 residual trajectories per test window with 20 reverse steps. Adding the center to each trajectory yields the predictive samples.

The residual diffusion implementation builds on [D³U](https://github.com/Torea-L/D3U). The optional LoRA and alternative normalization arguments in `runner.py` are disabled in all eight presets. `main.py` is a compatibility entry point for older commands, and `cond_model_main.py` handles auxiliary point models.

## Outputs

The runner prints MSE, MAE, CRPS and CRPS_sum. The files `pred.npy` and `true.npy` contain sums across variables. The default output directories keep the two modes separate.

| Mode | Adapter and diffusion checkpoints | Test outputs |
| --- | --- | --- |
| `prototype_only` | `./checkpoints/prototype_only/` | `../test_results/prototype_only/` |
| `additive` | `./checkpoints/` | `../test_results/` |

**Use the same mode for training and evaluation.** Both modes use identical parameter shapes, so loading weights manually cannot detect a mismatch. To evaluate a previous additive checkpoint, keep its original training arguments, omit `--is_training` and set `--condition_prototype_fusion additive`. Train a separate checkpoint for `prototype_only`. Archive checkpoints and results before repeating a dataset with another seed because paths within each mode are reused.

## Tests

Run `python -m unittest discover -s tests` from the repository root to check conditioning on synthetic CPU tensors. These tests require no datasets, GPU or pretrained weights.
