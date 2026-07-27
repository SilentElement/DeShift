import os
import hashlib
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from chronos import BaseChronosPipeline
from utils.condition_norm_adapter import (
    attach_chronos2_moment_norm_adapters,
    mark_only_moment_norm_adapters_as_trainable,
    moment_norm_adapter_state_dict,
    set_moment_norm_adapters_enabled,
)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        self.pred_len = configs.pred_len
        self.context_length = getattr(configs, "chronos_context_length", configs.seq_len)
        self.batch_size = getattr(configs, "chronos_batch_size", 256)
        self.cache = {}
        enc_in = getattr(configs, "enc_in", None)
        self.norm_adapter_delta = (
            nn.Parameter(torch.zeros(1, self.pred_len, int(enc_in))) if enc_in is not None else None
        )
        if self.norm_adapter_delta is not None:
            self.norm_adapter_delta.requires_grad = False
        self.output_norm_adapter_enabled = False
        self.layernorm_moment_adapter_enabled = False
        self.layernorm_moment_adapter_params = []
        self.layernorm_moment_checkpointing_enabled = False
        model_path = getattr(configs, "chronos_model_path", "amazon/chronos-2")
        device_map = getattr(configs, "chronos_device_map", "cuda")
        self.pipeline = BaseChronosPipeline.from_pretrained(model_path, device_map=device_map)
        self.pipeline.model.eval()
        for param in self.pipeline.model.parameters():
            param.requires_grad = False

    def train(self, mode=True):
        super().train(False)
        self.pipeline.model.eval()
        return self

    def enable_output_norm_adapter(self):
        if self.norm_adapter_delta is None:
            raise ValueError("Chronos2 output adapter requires configs.enc_in")
        self.output_norm_adapter_enabled = True
        self.norm_adapter_delta.requires_grad = True
        return ["chronos_output_norm_adapter"]

    def attach_validation_layernorm_moment_adapters(self):
        if not self.layernorm_moment_adapter_params:
            attached = attach_chronos2_moment_norm_adapters(self.pipeline.model)
            self.layernorm_moment_adapter_params = mark_only_moment_norm_adapters_as_trainable(
                self.pipeline.model
            )
            self._enable_layernorm_moment_gradient_checkpointing()
        else:
            attached = []
        self.set_validation_layernorm_moment_adapters_enabled(False)
        return attached, self.layernorm_moment_adapter_params

    def _enable_layernorm_moment_gradient_checkpointing(self):
        """Checkpoint encoder blocks only during autograd-enabled adapter calibration."""
        if self.layernorm_moment_checkpointing_enabled:
            return
        owner = self
        for block in self.pipeline.model.encoder.block:
            original_forward = block.forward

            def checkpointed_forward(
                block_self,
                hidden_states,
                *,
                position_ids,
                attention_mask,
                group_time_mask,
                output_attentions=False,
                _original_forward=original_forward,
            ):
                if output_attentions or not (
                    torch.is_grad_enabled() and owner.layernorm_moment_adapter_enabled
                ):
                    return _original_forward(
                        hidden_states,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        group_time_mask=group_time_mask,
                        output_attentions=output_attentions,
                    )

                def forward_hidden(states):
                    return _original_forward(
                        states,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        group_time_mask=group_time_mask,
                        output_attentions=False,
                    )[0]

                checkpointed_hidden = checkpoint(
                    forward_hidden,
                    hidden_states,
                    use_reentrant=False,
                )
                return (checkpointed_hidden, None, None)

            block.forward = MethodType(checkpointed_forward, block)
        self.layernorm_moment_checkpointing_enabled = True

    def set_validation_layernorm_moment_adapters_enabled(self, enabled):
        set_moment_norm_adapters_enabled(self.pipeline.model, enabled)
        for param in self.layernorm_moment_adapter_params:
            param.requires_grad = enabled
        self.layernorm_moment_adapter_enabled = enabled

    def validation_layernorm_moment_adapter_state_dict(self):
        return moment_norm_adapter_state_dict(self.pipeline.model)

    def load_validation_layernorm_moment_adapter_state_dict(self, state):
        self.pipeline.model.load_state_dict(state, strict=False)

    def _predict_step_with_grad(
        self,
        context,
        group_ids,
        future_covariates,
        num_output_patches,
    ):
        kwargs = {}
        if future_covariates is not None:
            output_size = num_output_patches * self.pipeline.model_output_patch_size
            if output_size > future_covariates.shape[1]:
                padding = torch.full(
                    (len(future_covariates), output_size - future_covariates.shape[1]),
                    fill_value=torch.nan,
                    device=future_covariates.device,
                )
                future_covariates = torch.cat([future_covariates, padding], dim=1)
            else:
                future_covariates = future_covariates[..., :output_size]
            kwargs['future_covariates'] = future_covariates
        return self.pipeline.model(
            context=context,
            group_ids=group_ids,
            num_output_patches=num_output_patches,
            **kwargs,
        ).quantile_preds.to(context)

    def _predict_point_with_layernorm_moment_adapters(self, chronos_input):
        """Run Chronos2 without its inference-only no_grad wrappers during val updates."""
        original_predict_step = self.pipeline._predict_step
        self.pipeline._predict_step = MethodType(
            lambda pipeline, **kwargs: self._predict_step_with_grad(**kwargs),
            self.pipeline,
        )
        try:
            predict_impl = self.pipeline.predict.__wrapped__
            predictions = predict_impl(
                self.pipeline,
                chronos_input,
                prediction_length=self.pred_len,
                batch_size=self.batch_size,
                context_length=self.context_length,
            )
        finally:
            self.pipeline._predict_step = original_predict_step

        median_index = self.pipeline.quantiles.index(0.5)
        point = torch.stack(predictions, dim=0)[:, :, median_index, :]
        return point.permute(0, 2, 1).to(
            device=self.pipeline.model.device,
            dtype=chronos_input.dtype,
        )

    def forward(self, x, batch_x_mark, dec_inp, batch_y_mark, vq_details=True):
        device = x.device
        # Adapter calibration needs an autograd-enabled Chronos forward. Once
        # calibration fixes the scalar adapters, the exact adapted forecasts
        # are immutable and can safely reuse the normal inference cache.
        adapter_requires_grad = any(
            parameter.requires_grad for parameter in self.layernorm_moment_adapter_params
        )
        if self.layernorm_moment_adapter_enabled and adapter_requires_grad:
            means = x.mean(1, keepdim=True)
            centered = x.sub(means)
            stdev = torch.sqrt(torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5)
            normalized = centered.div(stdev)
            # Chronos2's DataLoader pins CPU tensors before moving them to the model device.
            # Inputs are not adapted, so detaching this boundary preserves all adapter gradients.
            chronos_input = normalized.permute(0, 2, 1).detach().cpu()
            point = self._predict_point_with_layernorm_moment_adapters(chronos_input)
            point = point * stdev[:, 0, :].unsqueeze(1)
            point = point + means[:, 0, :].unsqueeze(1)
            return point, None, point

        with torch.no_grad():
            x_cpu = x.detach().cpu().contiguous().numpy().astype("float32", copy=False)
            keys = [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in x_cpu]
            cached = [self.cache.get(key) for key in keys]
            missing = [idx for idx, value in enumerate(cached) if value is None]

            if missing:
                x_missing = x[missing]
                means = x_missing.mean(1, keepdim=True).detach()
                centered = x_missing.sub(means)
                stdev = torch.sqrt(torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5)
                normalized = centered.div(stdev)

                chronos_input = normalized.permute(0, 2, 1).detach().cpu().numpy().astype("float32")
                _, point_forecasts = self.pipeline.predict_quantiles(
                    chronos_input,
                    prediction_length=self.pred_len,
                    quantile_levels=[0.1, 0.5, 0.9],
                    batch_size=self.batch_size,
                    context_length=self.context_length,
                )
                point_missing = torch.stack(point_forecasts, dim=0).to(device)
                point_missing = point_missing.permute(0, 2, 1)
                point_missing = point_missing * stdev[:, 0, :].unsqueeze(1)
                point_missing = point_missing + means[:, 0, :].unsqueeze(1)
                point_missing_np = point_missing.detach().cpu().numpy().astype("float32")
                for output_idx, sample_idx in enumerate(missing):
                    cached[sample_idx] = point_missing_np[output_idx]
                    self.cache[keys[sample_idx]] = cached[sample_idx]

            point_np = np.stack(cached, axis=0)
            point = torch.from_numpy(point_np).to(device=device, dtype=x.dtype)

        if self.output_norm_adapter_enabled and self.norm_adapter_delta is not None:
            point = point + self.norm_adapter_delta.to(device=device, dtype=x.dtype)
        return point, None, point
