from data_provider.data_factory import data_provider

from utils.tools import EarlyStopping
from utils.metrics import metric
from utils.metrics import calc_quantile_CRPS_sum
import gc
# from models.ns_models import ns_Transformer
from models.exp.exp_basic import Exp_Basic
from models.diffusion_models import diffuMTS
from models.diffusion_models.diffusion_utils import *
import torch.distributed as dist
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from models.samplers.dpm_sampler import DPMSolverSampler
import os
import time
from utils.condition_lora import attach_lora_adapters, mark_only_lora_as_trainable, set_lora_enabled, lora_state_dict
from utils.condition_norm_adapter import (
    attach_norm_adapters,
    attach_layer_output_norm_adapters,
    mark_only_norm_adapters_as_trainable,
    set_norm_adapters_enabled,
    norm_adapter_state_dict,
)
from layers.Decompose import moving_avg
import warnings
from layers.Decompose import series_decomp, FourierLayer

warnings.filterwarnings('ignore')


def log_normal(x, mu, var):
    """Logarithm of normal distribution with mean=mu and variance=var
       log(x|μ, σ^2) = loss = -0.5 * Σ log(2π) + log(σ^2) + ((x - μ)/σ)^2

    Args:
       x: (array) corresponding array containing the input
       mu: (array) corresponding array containing the mean
       var: (array) corresponding array containing the variance

    Returns:
       output: (array/float) depending on average parameters the result will be the mean
                            of all the sample losses or an array with the losses per sample
    """
    eps = 1e-8
    if eps > 0.0:
        var = var + eps
    # return -0.5 * torch.sum(
    #     np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)
    return 0.5 * torch.mean(
        np.log(2.0 * np.pi) + torch.log(var) + torch.pow(x - mu, 2) / var)


class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)
        # Both modes have the same tensor shapes. Keep the original paths for
        # additive checkpoints, and isolate prototype-only adapters and outputs.
        self.checkpoint_dir = args.checkpoints
        self.results_dir = os.path.join('..', 'test_results')
        denoiser = self._denoiser()
        if (getattr(denoiser, 'use_condition_prototypes', False)
                and denoiser.condition_prototype_fusion == 'prototype_only'):
            self.checkpoint_dir = os.path.join(self.checkpoint_dir, 'prototype_only')
            self.results_dir = os.path.join(self.results_dir, 'prototype_only')

        self.decomp = series_decomp(kernel_size=args.kernel_size) if args.decomposition else None
        self.seasonal = FourierLayer(factor=args.fourier_factor) if args.decomposition else None

    def _build_model(self):
        model = diffuMTS.Model(self.args).float()

        cond_pred_model = self.cond_model_dict[self.args.model].Model(self.args).float()
        condition_path=os.path.join(self.args.pretrain_checkpoints, self.args.model)
        if self.args.decomposition:
           best_condition_model_path = condition_path +'/' +str('decomposition') +'/' + self.args.data_name+'/' +str(self.args.pred_len)+ '/'+ 'checkpoint.pth'  # 指定模型检查点的路径
        else:
           best_condition_model_path = condition_path+'/' +str('all') +'/' + self.args.data_name+'/' +str(self.args.pred_len)+ '/'+ 'checkpoint.pth'  # 指定模型检查点的路径
        print(best_condition_model_path)

        if self.args.from_scrach==False and self.args.model != 'Chronos2':
            cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            #
            #cond_pred_model
            if self.args.cond_pred_model_requires_grad:
                for param in cond_pred_model.parameters():
                        param.requires_grad = True
            else:
                for param in cond_pred_model.parameters():
                        param.requires_grad = False

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
            cond_pred_model = nn.DataParallel(cond_pred_model, device_ids=self.args.device_ids)

        return model, cond_pred_model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self, mode='Model'):
        if mode == 'Model':
            model_optim = optim.Adam([{'params': self.model.parameters()}, {'params': self.cond_pred_model.parameters()}], lr=self.args.learning_rate)
        else:
            model_optim = None
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def _denoiser(self):
        diffusion_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        return getattr(diffusion_model, 'diffussion_model', None)

    def _prototype_swav_loss(self):
        """Return the PatchDN SwAV loss from the latest training forward pass."""
        return getattr(self._denoiser(), 'prototype_swav_loss', None)

    def _setup_condition_norm_adapter(self):
        if not getattr(self.args, 'condition_norm_adapter', False):
            return
        if getattr(self, '_condition_norm_adapter_ready', False):
            set_norm_adapters_enabled(self.cond_pred_model, True)
            return

        if self.args.model == 'Chronos2':
            attached = self.cond_pred_model.enable_output_norm_adapter()
            self.cond_pred_model = self.cond_pred_model.to(self.device)
            self.condition_norm_adapter_params = mark_only_norm_adapters_as_trainable(self.cond_pred_model)
            self._condition_norm_adapter_ready = True
            print('Condition norm adapters attached to: {}'.format(', '.join(attached)))
            return

        targets = self.args.condition_norm_adapter_targets.split(',')
        attached = attach_norm_adapters(self.cond_pred_model, targets)
        if getattr(self.args, 'condition_norm_adapter_layer_outputs', False):
            attached += attach_layer_output_norm_adapters(
                self.cond_pred_model,
                self.args.condition_norm_adapter_layer_fragment,
            )
        self.cond_pred_model = self.cond_pred_model.to(self.device)
        self.condition_norm_adapter_params = mark_only_norm_adapters_as_trainable(self.cond_pred_model)
        set_norm_adapters_enabled(self.cond_pred_model, True)
        self._condition_norm_adapter_ready = True
        print('Condition norm adapters attached to: {}'.format(', '.join(attached)))

    def _update_condition_norm_adapter_on_ordered_val(self):
        if not getattr(self.args, 'condition_norm_adapter', False):
            return
        self._setup_condition_norm_adapter()

        _, ordered_val_loader = self._get_data(flag='val_lora')
        optimizer = optim.AdamW(
            self.condition_norm_adapter_params,
            lr=self.args.condition_norm_adapter_lr,
            weight_decay=self.args.condition_norm_adapter_weight_decay,
        )
        criterion = nn.MSELoss()

        self.model.eval()
        self.cond_pred_model.train()
        for epoch in range(self.args.condition_norm_adapter_val_epochs):
            total_loss = []
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(ordered_val_loader):
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                y_T_mean, _, _ = self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)
                target = batch_y[:, -self.args.pred_len:, :]
                f_dim = -1 if self.args.features == 'MS' else 0
                loss = criterion(
                    y_T_mean[:, -self.args.pred_len:, f_dim:],
                    target[:, -self.args.pred_len:, f_dim:],
                )
                loss.backward()
                optimizer.step()
                total_loss.append(loss.item())

            print('Condition norm adapter ordered-val update: {0}, point loss: {1:.7f}'.format(
                epoch + 1,
                np.average(total_loss) if total_loss else float('nan'),
            ))

        adapter_path = os.path.join(self.checkpoint_dir, 'condition_norm_adapter_{}_{}.pth'.format(
            self.args.data_name,
            self.args.pred_len,
        ))
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        torch.save(norm_adapter_state_dict(self.cond_pred_model), adapter_path)

    def _setup_condition_norm_moment_adapter(self):
        """Prepare a zero-initialized mean/variance adapter for validation only."""
        if not getattr(self.args, 'condition_norm_moment_adapter', False):
            return
        if not hasattr(self.cond_pred_model, 'attach_validation_layernorm_moment_adapters'):
            raise ValueError(
                'condition_norm_moment_adapter is not supported by {}'.format(self.args.model)
            )
        if getattr(self.args, 'condition_norm_adapter', False):
            raise ValueError(
                'Use either condition_norm_adapter or condition_norm_moment_adapter for Chronos2, not both'
            )
        if getattr(self, '_condition_norm_moment_adapter_ready', False):
            self._set_condition_norm_moment_adapter_enabled(False)
            return

        attached, self.condition_norm_moment_adapter_params = (
            self.cond_pred_model.attach_validation_layernorm_moment_adapters()
        )

        if not self.condition_norm_moment_adapter_params:
            raise ValueError('Condition moment adapter has no trainable parameters')
        self._condition_norm_moment_adapter_ready = True
        self._set_condition_norm_moment_adapter_enabled(False)
        print('Condition mean/variance adapters attached to: {}'.format(', '.join(attached)))

    def _set_condition_norm_moment_adapter_enabled(self, enabled):
        if not getattr(self.args, 'condition_norm_moment_adapter', False):
            return
        self.cond_pred_model.set_validation_layernorm_moment_adapters_enabled(enabled)

    def _freeze_condition_norm_moment_adapter_for_diffusion(self):
        """Keep the calibrated adapter active during diffusion training and evaluation."""
        if not getattr(self.args, 'condition_norm_moment_adapter', False):
            return
        self._set_condition_norm_moment_adapter_enabled(True)
        for param in self.condition_norm_moment_adapter_params:
            param.requires_grad = False
            param.grad = None

    def _ordered_val_recency_weights(self, batch_offset, batch_size, total_size, device, dtype):
        """Return normalized chronological weights for an ordered validation batch."""
        floor = self.args.condition_norm_moment_adapter_recency_floor
        power = self.args.condition_norm_moment_adapter_recency_power
        if not 0.0 < floor <= 1.0:
            raise ValueError('condition_norm_moment_adapter_recency_floor must be in (0, 1]')
        if power <= 0.0:
            raise ValueError('condition_norm_moment_adapter_recency_power must be positive')

        positions = torch.arange(batch_size, device=device, dtype=dtype) + batch_offset
        positions = positions / max(total_size - 1, 1)
        weights = floor + (1.0 - floor) * positions.pow(power)
        # Preserve the effective learning-rate scale over the full ordered split.
        average_weight = floor + (1.0 - floor) / (power + 1.0)
        return weights / average_weight

    def _condition_norm_moment_adapter_metrics(self, ordered_val_loader):
        """Evaluate the fixed adapter with ordinary, unweighted point metrics."""
        total_squared_error = 0.0
        total_absolute_error = 0.0
        total_elements = 0

        self.cond_pred_model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in ordered_val_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat(
                    [batch_y[:, :self.args.label_len, :], dec_inp], dim=1
                ).to(self.device)
                y_T_mean, _, _ = self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)
                target = batch_y[:, -self.args.pred_len:, :]
                f_dim = -1 if self.args.features == 'MS' else 0
                error = y_T_mean[:, -self.args.pred_len:, f_dim:] - target[:, -self.args.pred_len:, f_dim:]
                total_squared_error += error.square().sum().item()
                total_absolute_error += error.abs().sum().item()
                total_elements += error.numel()

        if total_elements == 0:
            raise ValueError('Validation adapter calibration received no elements')
        return total_squared_error / total_elements, total_absolute_error / total_elements

    def _fit_condition_norm_moment_adapter_on_ordered_val(self):
        """Calibrate the adapter once, select it on validation MSE/MAE, then freeze it."""
        if not getattr(self.args, 'condition_norm_moment_adapter', False):
            return
        self._setup_condition_norm_moment_adapter()
        self._set_condition_norm_moment_adapter_enabled(True)

        ordered_val_data, ordered_val_loader = self._get_data(flag='val_lora')
        optimizer = optim.AdamW(
            self.condition_norm_moment_adapter_params,
            lr=self.args.condition_norm_moment_adapter_lr,
            weight_decay=self.args.condition_norm_moment_adapter_weight_decay,
        )

        calibration_epochs = self.args.condition_norm_moment_adapter_val_epochs
        if calibration_epochs <= 0:
            raise ValueError('condition_norm_moment_adapter_val_epochs must be positive')
        if self.args.condition_norm_moment_adapter_batch_size <= 0:
            raise ValueError('condition_norm_moment_adapter_batch_size must be positive')

        best_mse = float('inf')
        best_mae = float('inf')
        best_state = None

        self.model.eval()
        self.cond_pred_model.train()
        total_size = len(ordered_val_data)
        for epoch in range(calibration_epochs):
            total_loss = []
            batch_offset = 0
            for batch_x, batch_y, batch_x_mark, batch_y_mark in ordered_val_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                for start in range(0, batch_x.size(0), self.args.condition_norm_moment_adapter_batch_size):
                    end = min(start + self.args.condition_norm_moment_adapter_batch_size, batch_x.size(0))
                    x_chunk = batch_x[start:end]
                    y_chunk = batch_y[start:end]
                    x_mark_chunk = batch_x_mark[start:end]
                    optimizer.zero_grad()
                    dec_inp = torch.zeros_like(y_chunk[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat(
                        [y_chunk[:, :self.args.label_len, :], dec_inp], dim=1
                    ).to(self.device)

                    y_T_mean, _, _ = self.cond_pred_model(x_chunk, x_mark_chunk, dec_inp, None)
                    target = y_chunk[:, -self.args.pred_len:, :]
                    f_dim = -1 if self.args.features == 'MS' else 0
                    squared_error = (
                        y_T_mean[:, -self.args.pred_len:, f_dim:]
                        - target[:, -self.args.pred_len:, f_dim:]
                    ).square()
                    per_sample_loss = squared_error.mean(dim=(1, 2))
                    weights = self._ordered_val_recency_weights(
                        batch_offset + start,
                        per_sample_loss.size(0),
                        total_size,
                        per_sample_loss.device,
                        per_sample_loss.dtype,
                    )
                    loss = (weights * per_sample_loss).mean()
                    loss.backward()
                    optimizer.step()
                    total_loss.append(loss.item())
                batch_offset += batch_x.size(0)

            validation_mse, validation_mae = self._condition_norm_moment_adapter_metrics(ordered_val_loader)
            is_best = (
                validation_mse < best_mse - 1e-12
                or (
                    abs(validation_mse - best_mse) <= 1e-12
                    and validation_mae < best_mae
                )
            )
            if is_best:
                best_mse = validation_mse
                best_mae = validation_mae
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in self.cond_pred_model.validation_layernorm_moment_adapter_state_dict().items()
                }

            print(
                'Condition mean/variance calibration: {0}/{1}, weighted point loss: {2:.7f}, '
                'validation MSE: {3:.7f}, validation MAE: {4:.7f}, best MSE/MAE: {5:.7f}/{6:.7f}, '
                'recency weight: {7:.3f}->{8:.3f}'.format(
                    epoch + 1,
                    calibration_epochs,
                    np.average(total_loss) if total_loss else float('nan'),
                    validation_mse,
                    validation_mae,
                    best_mse,
                    best_mae,
                    self.args.condition_norm_moment_adapter_recency_floor
                    / (
                        self.args.condition_norm_moment_adapter_recency_floor
                        + (1.0 - self.args.condition_norm_moment_adapter_recency_floor)
                        / (self.args.condition_norm_moment_adapter_recency_power + 1.0)
                    ),
                    1.0
                    / (
                        self.args.condition_norm_moment_adapter_recency_floor
                        + (1.0 - self.args.condition_norm_moment_adapter_recency_floor)
                        / (self.args.condition_norm_moment_adapter_recency_power + 1.0)
                    ),
                )
            )

        if best_state is None:
            raise RuntimeError('Condition moment adapter calibration did not produce a checkpoint')
        self.cond_pred_model.load_validation_layernorm_moment_adapter_state_dict(best_state)
        adapter_path = os.path.join(self.checkpoint_dir, 'condition_norm_moment_adapter_{}_{}.pth'.format(
            self.args.data_name,
            self.args.pred_len,
        ))
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        torch.save(
            best_state,
            adapter_path,
        )
        self._freeze_condition_norm_moment_adapter_for_diffusion()
        print(
            'Fixed condition mean/variance adapter from validation calibration: '
            'MSE {0:.7f}, MAE {1:.7f}'.format(best_mse, best_mae)
        )

    def _load_condition_norm_moment_adapter(self):
        if not getattr(self.args, 'condition_norm_moment_adapter', False):
            return
        self._setup_condition_norm_moment_adapter()
        adapter_path = os.path.join(self.checkpoint_dir, 'condition_norm_moment_adapter_{}_{}.pth'.format(
            self.args.data_name,
            self.args.pred_len,
        ))
        if os.path.exists(adapter_path):
            state = torch.load(adapter_path, map_location=self.device)
            self.cond_pred_model.load_validation_layernorm_moment_adapter_state_dict(state)
            adapter_strength = getattr(self.args, 'condition_norm_moment_adapter_strength', 1.0)
            if adapter_strength < 0.0:
                raise ValueError('condition_norm_moment_adapter_strength must be non-negative')
            if adapter_strength != 1.0:
                with torch.no_grad():
                    for parameter in self.condition_norm_moment_adapter_params:
                        parameter.mul_(adapter_strength)
                print('Applied condition moment-adapter strength {}'.format(adapter_strength))
            print('Loaded condition mean/variance adapter from {}'.format(adapter_path))
        self._freeze_condition_norm_moment_adapter_for_diffusion()

    def _fit_condition_lora_adapter(self):
        if not getattr(self.args, 'condition_lora_adapter', False):
            return
        if getattr(self, '_condition_lora_ready', False):
            set_lora_enabled(self.cond_pred_model, True)
            return

        targets = self.args.condition_lora_targets.split(',')
        attached = attach_lora_adapters(
            self.cond_pred_model,
            targets,
            rank=self.args.condition_lora_rank,
            alpha=self.args.condition_lora_alpha,
            dropout=self.args.condition_lora_dropout,
        )
        self.cond_pred_model = self.cond_pred_model.to(self.device)
        trainable_params = mark_only_lora_as_trainable(self.cond_pred_model)
        set_lora_enabled(self.cond_pred_model, True)

        _, vali_loader = self._get_data(flag='val_lora')
        optimizer = optim.AdamW(
            trainable_params,
            lr=self.args.condition_lora_lr,
            weight_decay=self.args.condition_lora_weight_decay,
        )
        criterion = nn.MSELoss()

        print('Fitting condition LoRA adapter on ordered validation data')
        print('LoRA targets: {}'.format(', '.join(attached)))
        self.model.eval()
        self.cond_pred_model.eval()
        for epoch in range(self.args.condition_lora_epochs):
            total_loss = []
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                y_T_mean, _, _ = self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)
                target = batch_y[:, -self.args.pred_len:, :]
                f_dim = -1 if self.args.features == 'MS' else 0
                loss = criterion(
                    y_T_mean[:, -self.args.pred_len:, f_dim:],
                    target[:, -self.args.pred_len:, f_dim:],
                )
                loss.backward()
                optimizer.step()
                total_loss.append(loss.item())

            print('Condition LoRA epoch: {0}, ordered val point loss: {1:.7f}'.format(
                epoch + 1,
                np.average(total_loss) if total_loss else float('nan'),
            ))

        adapter_path = os.path.join(self.checkpoint_dir, 'condition_lora_{}_{}.pth'.format(
            self.args.data_name,
            self.args.pred_len,
        ))
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        torch.save(lora_state_dict(self.cond_pred_model), adapter_path)
        print('Saved condition LoRA adapter to {}'.format(adapter_path))
        self._condition_lora_ready = True

    @staticmethod
    def _empirical_crps(pred, true):
        """Compute empirical CRPS on GPU without per-variable CPU workers."""
        sample_count = pred.shape[1]
        target = true.unsqueeze(1)
        absolute_error = torch.mean(torch.abs(pred - target), dim=1)
        sorted_pred = torch.sort(pred, dim=1).values
        coefficients = (
            2 * torch.arange(sample_count, device=pred.device, dtype=pred.dtype)
            - sample_count
            + 1
        ).view(1, sample_count, 1, 1)
        pairwise_term = (sorted_pred * coefficients).sum(dim=1) / (sample_count ** 2)
        return (absolute_error - pairwise_term).mean().item()

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        self.cond_pred_model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder

                n = batch_x.size(0)
                t = torch.randint(
                    low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)
                ).to(self.device)
                t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n]



                y_T_mean, _, enc_out= self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)
                if self.args.use_pretraining_condition:
                    enc_out=y_T_mean

                #y_T_mean: [bs x  pred_len x nvars] enc_out: [ bsz x n_vars x patch_num  x d_model ]

                batch_y=batch_y[:, -self.args.pred_len:, :]
                if self.args.bias :
                    y_0=batch_y-y_T_mean #y_bias

                    if self.args.bias_y_0:
                        res, trend = self.decomp(batch_y) # trend/res : [bsz, seq_len, n_vars]
                        seasonal = self.seasonal(res)
                        y_0=res-seasonal

                else:
                    y_0=batch_y


                e = torch.randn_like(y_0).to(self.device)


                y_t = self.model.q_sample( y_0, t, noise=e)

                output= self.model( y_t, t,enc_out)


                f_dim = -1 if self.args.features == 'MS' else 0
                output = output[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                if self.args.parameterization == "noise":
                    target = e
                elif self.args.parameterization == "x_start":
                    target = y_0

                loss = criterion(output,target)

                loss = loss.detach().cpu()
                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.checkpoint_dir, setting)
        condition_path=os.path.join(self.args.pretrain_checkpoints, self.args.data)

        if not os.path.exists(path):
            os.makedirs(path)
        if not os.path.exists(condition_path):
            os.makedirs(condition_path)


        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)


        self._setup_condition_norm_adapter()
        self._fit_condition_norm_moment_adapter_on_ordered_val()
        model_optim = self._select_optimizer()


        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):

            if self.args.scrach_10_stop:
                if epoch==10:
                     for param in self.cond_pred_model.parameters():
                        param.requires_grad = False
            # Training the diffusion part
            epoch_time = time.time()

            iter_count = 0
            train_loss = []
            train_swav_loss = []
            self.model.train()
            if getattr(self.args, 'condition_norm_moment_adapter', False):
                self._freeze_condition_norm_moment_adapter_for_diffusion()
            else:
                self._set_condition_norm_moment_adapter_enabled(False)
            self.cond_pred_model.train()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)

                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder

                n = batch_x.size(0)
                t = torch.randint(
                    low=0, high=self.model.num_timesteps, size=(n // 2 + 1,)
                ).to(self.device)

                t = torch.cat([t, self.model.num_timesteps - 1 - t], dim=0)[:n] .to(self.device)             #t: [batch]

                y_T_mean,_,enc_out= self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)
                if self.args.use_pretraining_condition:
                    enc_out=y_T_mean



                #y_T_mean: [bs x  pred_len x nvars] enc_out: [ bsz x n_vars x patch_num  x d_model ]


                batch_y=batch_y[:, -self.args.pred_len:, :]
                if self.args.bias :
                    y_0=batch_y-y_T_mean #y_bias

                    if self.args.bias_y_0:
                        res, trend = self.decomp(batch_y) # trend/res : [bsz, seq_len, n_vars]
                        seasonal = self.seasonal(res)
                        y_0=res-seasonal


                else:
                    y_0=batch_y


                e = torch.randn_like(y_0).to(self.device)


                y_t = self.model.q_sample( y_0, t, noise=e)

                output= self.model( y_t, t,enc_out)


                f_dim = -1 if self.args.features == 'MS' else 0
                output = output[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]

                if self.args.parameterization == "noise":
                    target = e
                elif self.args.parameterization == "x_start":
                    target = y_0
                diffusion_loss = (target - output).square().mean()
                swav_loss = self._prototype_swav_loss()
                swav_weight = getattr(self.args, 'condition_prototype_swav_weight', 0.0)
                loss = diffusion_loss
                if swav_loss is not None and swav_weight > 0.0:
                    loss = loss + swav_weight * swav_loss
                    train_swav_loss.append(swav_loss.detach().item())

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                a = 0

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            self._update_condition_norm_adapter_on_ordered_val()
            vali_loss= self.vali(vali_data, vali_loader, criterion)


            swav_log = ''
            if train_swav_loss:
                swav_log = ' SwAV Loss: {0:.7f}'.format(np.average(train_swav_loss))
            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f}  Vali Loss: {3:.7f}{4}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, swav_log))

            early_stopping( vali_loss, self.model, path)

            if (math.isnan(train_loss)):
                break

            if early_stopping.early_stop:
                print("Early stopping")
                break

        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        print('Loaded validation-selected diffusion checkpoint from {}'.format(best_model_path))
        return self.model

    def test(self, setting, test=0):
        #####################################################################################################
        ########################## local functions within the class function scope ##########################

        def exact_y_0(config, config_diff, y_tile_seq):
            """
            Store generated y from a mini-batch to the array of corresponding time step.
            """

            y_0= y_tile_seq.reshape(-1,int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart),
                                                config.pred_len,
                                                config.c_out)
            return y_0

        def store_gen_y_at_step_t(config, config_diff, y_tile_seq,y_true,x_true,fast_sample):
            """
            Store generated y from a mini-batch to the array of corresponding time step.
            """
            if fast_sample:
                gen_y_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                y_true_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                x_true_by_batch_list = [[] for _ in range(self.model.sampling_timesteps + 1)]
                for current_t  in range(self.model.sampling_timesteps + 1):
                    gen_y = y_tile_seq[current_t].reshape(-1,
                                                    int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart),
                                                    config.pred_len,
                                                    config.c_out).cpu().numpy()
                    #print('gen_y',gen_y.shape)(8, 10, 240, 7)
                    # directly modify the dict value by concat np.array instead of append np.array gen_y to list
                    # reduces a huge amount of memory consumption
                    true_y=y_true.cpu().numpy()
                    true_x=x_true.cpu().numpy()
                    if len(gen_y_by_batch_list[current_t]) == 0:
                        gen_y_by_batch_list[current_t] = gen_y
                        y_true_by_batch_list[current_t] = true_y
                        x_true_by_batch_list[current_t] = true_x
                    else:
                        gen_y_by_batch_list[current_t] = np.concatenate([gen_y_by_batch_list[current_t], gen_y], axis=0)
                        y_true_by_batch_list[current_t] = np.concatenate([y_true_by_batch_list[current_t], true_y], axis=0)
                        x_true_by_batch_list[current_t] = np.concatenate([x_true_by_batch_list[current_t], true_x], axis=0)
            else:
                gen_y_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]
                y_true_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]
                x_true_by_batch_list = [[] for _ in range(self.model.num_timesteps + 1)]

                for current_t  in range(self.model.num_timesteps + 1):
                    gen_y = y_tile_seq[current_t].reshape(-1,
                                                    int(config_diff.testing.n_z_samples / config_diff.testing.n_z_samples_depart),
                                                    config.pred_len,
                                                    config.c_out).cpu().numpy()
                    #print('gen_y',gen_y.shape)(8, 10, 240, 7)
                    # directly modify the dict value by concat np.array instead of append np.array gen_y to list
                    # reduces a huge amount of memory consumption
                    true_y=y_true.cpu().numpy()
                    true_x=x_true.cpu().numpy()
                    if len(gen_y_by_batch_list[current_t]) == 0:
                        gen_y_by_batch_list[current_t] = gen_y
                        y_true_by_batch_list[current_t] = true_y
                        x_true_by_batch_list[current_t] = true_x
                    else:
                        gen_y_by_batch_list[current_t] = np.concatenate([gen_y_by_batch_list[current_t], gen_y], axis=0)
                        y_true_by_batch_list[current_t] = np.concatenate([y_true_by_batch_list[current_t], true_y], axis=0)
                        x_true_by_batch_list[current_t] = np.concatenate([x_true_by_batch_list[current_t], true_x], axis=0)
            return  gen_y_by_batch_list,y_true_by_batch_list,x_true_by_batch_list


            """
            Another coverage metric.
            """
            low, high = config.testing.PICP_range
            CI_y_pred = np.percentile(all_gen_y.squeeze(), q=[low, high], axis=1)
            # compute percentage of true y in the range of credible interval
            y_in_range = (y_true >= CI_y_pred[0]) & (y_true <= CI_y_pred[1])
            coverage = y_in_range.mean()
            if return_CI:
                return coverage, CI_y_pred, low, high
            else:
                return coverage, low, high

        evaluation_split = getattr(self.args, 'evaluation_split', 'test')
        test_data, test_loader = self._get_data(flag=evaluation_split)
        print('Evaluation split: {}'.format(evaluation_split))
        if test:
            print('loading model')
            self.model.load_state_dict(
                torch.load(os.path.join(self.checkpoint_dir, setting, 'checkpoint.pth'), map_location=self.device))
            condition_path=os.path.join(self.args.pretrain_checkpoints, self.args.model)
            if self.args.decomposition:
               best_condition_model_path = condition_path +'/' +str('decomposition') +'/' + self.args.data_name+'/' +str(self.args.pred_len)+ '/'+ 'checkpoint.pth'  # 指定模型检查点的路径
            else:
                best_condition_model_path = condition_path+'/' +str('all') +'/' + self.args.data_name+'/' +str(self.args.pred_len)+ '/'+ 'checkpoint.pth'  # 指定模型检查点的路径

            print(best_condition_model_path)

            if self.args.model != 'Chronos2':
                self.cond_pred_model.load_state_dict(torch.load(best_condition_model_path, map_location=self.device))
            self.cond_pred_model = self.cond_pred_model.to(self.device)
        preds = []
        trues = []
        folder_path = os.path.join(self.results_dir, setting, '')
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        minibatch_sample_start = time.time()

        self._fit_condition_lora_adapter()
        self._load_condition_norm_moment_adapter()

        self.model.eval()
        self.cond_pred_model.eval()
        self.sampler = DPMSolverSampler(self.model,self.device,self.args.parameterization)
        total_mse=0.0
        total_mae=0.0
        total_samples=0.0
        sum_crps=0.0
        def parse_point_candidates(raw_value, default_value):
            if not raw_value:
                return [float(default_value)]
            values = [float(value.strip()) for value in raw_value.split(',') if value.strip()]
            if not values:
                raise ValueError('point-search candidate list cannot be empty')
            return values

        search_scales = parse_point_candidates(
            getattr(self.args, 'point_search_scales', ''),
            getattr(self.args, 'forecast_residual_scale', 1.0),
        )
        search_median_weights = parse_point_candidates(
            getattr(self.args, 'point_search_median_weights', ''),
            getattr(self.args, 'point_median_weight', 0.0),
        )
        for median_weight in search_median_weights:
            if not 0.0 <= median_weight <= 1.0:
                raise ValueError('point-search median weights must be in [0, 1]')
        point_search_enabled = bool(
            getattr(self.args, 'point_search_scales', '')
            or getattr(self.args, 'point_search_median_weights', '')
        )
        point_search_totals = {
            (scale, median_weight): {'mse': 0.0, 'mae': 0.0, 'samples': 0}
            for scale in search_scales
            for median_weight in search_median_weights
        }
        test_batch_start = max(0, int(getattr(self.args, 'test_batch_start', 0)))
        test_batch_end = int(getattr(self.args, 'test_batch_end', -1))
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):

                if i < test_batch_start:
                    continue
                if test_batch_end >= 0 and i >= test_batch_end:
                    break

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder

                y_T_mean,_,enc_out= self.cond_pred_model(batch_x, batch_x_mark, dec_inp, None)

                #y_T_mean: [bs x  pred_len x nvars] enc_out:  [ bsz x n_vars x patch_num  x d_model ]
                y_true_bias=batch_y[:, -self.args.pred_len:, :]-y_T_mean

                gen_y_residual_box = []
                for _ in range(self.model.diffusion_config.testing.n_z_samples_depart):

                    # sample
                    repeat_n = int(
                        self.model.diffusion_config.testing.n_z_samples / self.model.diffusion_config.testing.n_z_samples_depart)
                    x_tile = batch_x.repeat(repeat_n, 1, 1, 1)
                    x_tile = x_tile.transpose(0, 1).flatten(0, 1).to(self.device)
                    #x_tile: [bs*sample, seq_len, var]

                    enc_out_tile = enc_out.repeat(repeat_n, 1, 1, 1, 1)
                    enc_out_tile = enc_out_tile.transpose(0, 1).flatten(0, 1).to(self.device)             # enc_out_tile:[100*batch, nvar, patch_num, d_model_c]


                    y_T_mean_tile = y_T_mean.repeat(repeat_n, 1, 1, 1)
                    y_T_mean_tile = y_T_mean_tile.transpose(0, 1).flatten(0, 1).to(self.device)

                    y_shape=(x_tile.shape[0],self.args.pred_len,x_tile.shape[-1])                         # y_shape: [bs*sample, pred_len, var]

                    if self.args.use_pretraining_condition:
                            enc_out_tile=y_T_mean_tile


                    if self.args.type_sampler == "none":
                        y_tile_seq = self.model.p_sample_loop(y_T_mean_tile,enc_out_tile, y_shape) #(如果预测x_0重新更改)
                    elif self.args.type_sampler == "DDIM":
                        y_tile_seq =self.model.fast_sample(y_T_mean_tile,enc_out_tile, y_shape,self.args.eta) #(如果预测x_0重新更改)
                    elif self.args.type_sampler == "DPM_solver":

                        y_tile_seq = self.sampler.sample(S=self.args.DPMsolver_step,
                                        conditioning=enc_out_tile,
                                        shape=y_shape,
                                        verbose=False,
                                        unconditional_guidance_scale=1.0,
                                        unconditional_conditioning=None,
                                        eta=0.,
                                        x_T=None)

                    gen_y_residual = exact_y_0(
                        config=self.model.args,
                        config_diff=self.model.diffusion_config,
                        y_tile_seq=y_tile_seq,
                    )
                    gen_y_residual_box.append(gen_y_residual)
                residual_outputs = torch.cat(gen_y_residual_box, dim=1)
                default_scale = getattr(self.args, 'forecast_residual_scale', 1.0)
                outputs = residual_outputs * default_scale
                if self.args.bias:
                    outputs = outputs + y_T_mean.unsqueeze(1)


                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, -self.args.pred_len:, f_dim:]
                residual_outputs = residual_outputs[:, :, -self.args.pred_len:, f_dim:]
                condition_point = y_T_mean[:, -self.args.pred_len:, f_dim:].unsqueeze(1)
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                batch_crps = self._empirical_crps(outputs, batch_y)
                sum_crps += batch_crps * outputs.shape[0]
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()

                point_median_weight = getattr(self.args, 'point_median_weight', 0.0)
                if not 0.0 <= point_median_weight <= 1.0:
                    raise ValueError('point_median_weight must be in [0, 1]')
                pred_mean = np.mean(pred, axis=1)
                if point_median_weight > 0.0:
                    pred_median = np.median(pred, axis=1)
                    pred_ns = (
                        (1.0 - point_median_weight) * pred_mean
                        + point_median_weight * pred_median
                    )
                else:
                    pred_ns = pred_mean
                print('test2 shape:', pred_ns.shape, true.shape)
                mae, mse, rmse, mape, mspe = metric(pred_ns, true)
                print('mae_mse',mae, mse)
                total_mse += mse * pred_ns.shape[0]
                total_mae += mae * pred_ns.shape[0]
                total_samples += pred_ns.shape[0]

                if point_search_enabled:
                    true_search = batch_y.detach().cpu().numpy()
                    for scale in search_scales:
                        candidate_outputs = residual_outputs * scale
                        if self.args.bias:
                            candidate_outputs = candidate_outputs + condition_point
                        candidate_pred = candidate_outputs.detach().cpu().numpy()
                        candidate_mean = np.mean(candidate_pred, axis=1)
                        candidate_median = None
                        for median_weight in search_median_weights:
                            if median_weight > 0.0:
                                if candidate_median is None:
                                    candidate_median = np.median(candidate_pred, axis=1)
                                candidate_point = (
                                    (1.0 - median_weight) * candidate_mean
                                    + median_weight * candidate_median
                                )
                            else:
                                candidate_point = candidate_mean
                            candidate_mae, candidate_mse, _, _, _ = metric(candidate_point, true_search)
                            totals = point_search_totals[(scale, median_weight)]
                            totals['mse'] += candidate_mse * candidate_point.shape[0]
                            totals['mae'] += candidate_mae * candidate_point.shape[0]
                            totals['samples'] += candidate_point.shape[0]

                preds.append(pred.sum(-1))
                trues.append(true.sum(-1))
                del outputs
                gc.collect()

                if i % 1 == 0 and i != 0:
                    shard_end = len(test_loader) if test_batch_end < 0 else min(test_batch_end, len(test_loader))
                    print('Testing: %d/%d shard=%d:%d cost time: %f min' % (
                        i, len(test_loader), test_batch_start, shard_end,
                        (time.time() - minibatch_sample_start) / 60))
                    minibatch_sample_start = time.time()


        print('total_samples',total_samples)
        avg_crps = sum_crps / total_samples
        mse_total = total_mse / total_samples
        mae_total = total_mae / total_samples
        print('NT metrc: CRPS:{:.4f}'.format(avg_crps))
        print('NT metrc: mse:{:.8f}, mae:{:.8f} '.format(mse_total, mae_total))
        if point_search_enabled:
            search_path = os.path.join(folder_path, 'point_search_metrics.tsv')
            with open(search_path, 'w') as search_file:
                search_file.write('scale\tmedian_weight\tmse\tmae\tscore\n')
                for scale in search_scales:
                    for median_weight in search_median_weights:
                        totals = point_search_totals[(scale, median_weight)]
                        candidate_mse = totals['mse'] / totals['samples']
                        candidate_mae = totals['mae'] / totals['samples']
                        candidate_score = candidate_mse + candidate_mae
                        search_file.write(
                            '{:.10g}\t{:.10g}\t{:.10f}\t{:.10f}\t{:.10f}\n'.format(
                                scale, median_weight, candidate_mse, candidate_mae, candidate_score
                            )
                        )
                        print(
                            'POINT_SEARCH scale={:.10g} median_weight={:.10g} mse={:.8f} mae={:.8f}'.format(
                                scale, median_weight, candidate_mse, candidate_mae
                            )
                        )
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds_save = np.array(preds)
        trues_save = np.array(trues)
        crps_sum = calc_quantile_CRPS_sum(
            preds_save,
            trues_save,
            variables_already_summed=True,
        )
        print('NT metrc: CRPS_sum:{:.4f}'.format(crps_sum))
        shard_output = getattr(self.args, 'test_shard_output', '')
        if shard_output:
            quantiles = np.arange(0.05, 1.0, 0.05)
            crps_sum_denom = np.sum(np.abs(trues_save), dtype=np.float64)
            crps_sum_q_losses = np.zeros(len(quantiles), dtype=np.float64)
            for shard_start in range(0, len(trues_save), 256):
                shard_end = min(shard_start + 256, len(trues_save))
                target_batch = np.asarray(trues_save[shard_start:shard_end])
                forecast_batch = np.asarray(preds_save[shard_start:shard_end])
                q_pred = np.quantile(forecast_batch, quantiles, axis=1)
                errors = q_pred - target_batch[None, ...]
                weights = (
                    (target_batch[None, ...] <= q_pred)
                    - quantiles[:, None, None]
                )
                crps_sum_q_losses += 2 * np.sum(
                    np.abs(errors * weights), axis=(1, 2)
                )
            shard_dir = os.path.dirname(shard_output)
            if shard_dir:
                os.makedirs(shard_dir, exist_ok=True)
            np.savez(
                shard_output,
                total_mse=np.float64(total_mse),
                total_mae=np.float64(total_mae),
                total_samples=np.float64(total_samples),
                sum_crps=np.float64(sum_crps),
                crps_sum_q_losses=crps_sum_q_losses,
                crps_sum_denom=np.float64(crps_sum_denom),
                test_batch_start=np.int64(test_batch_start),
                test_batch_end=np.int64(test_batch_end),
            )
            print('TEST_SHARD_OUTPUT {}'.format(shard_output), flush=True)
        else:
            np.save(folder_path + 'pred.npy', preds_save)
            np.save(folder_path + 'true.npy', trues_save)
