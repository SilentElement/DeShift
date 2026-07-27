import torch
from torch import nn


class ForecastMomentAdapterMixin:
    """Two-scalar validation adapter for frozen deterministic forecasters.

    The parameters are registered only after the original checkpoint has been
    loaded, so strict loading of Time-Series-Library checkpoints is preserved.
    Zero initialization exactly reproduces the pretrained forecast.
    """

    def attach_validation_layernorm_moment_adapters(self):
        if not hasattr(self, 'forecast_moment_adapter_mean_delta'):
            self.register_parameter(
                'forecast_moment_adapter_mean_delta', nn.Parameter(torch.zeros(()))
            )
            self.register_parameter(
                'forecast_moment_adapter_log_variance_scale', nn.Parameter(torch.zeros(()))
            )
        params = [
            self.forecast_moment_adapter_mean_delta,
            self.forecast_moment_adapter_log_variance_scale,
        ]
        self.set_validation_layernorm_moment_adapters_enabled(False)
        return ['forecast_output'], params

    def set_validation_layernorm_moment_adapters_enabled(self, enabled):
        self.forecast_moment_adapter_enabled = bool(enabled)
        for name in (
            'forecast_moment_adapter_mean_delta',
            'forecast_moment_adapter_log_variance_scale',
        ):
            parameter = getattr(self, name, None)
            if parameter is not None:
                parameter.requires_grad = bool(enabled)

    def validation_layernorm_moment_adapter_state_dict(self):
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.named_parameters()
            if 'forecast_moment_adapter_' in name
        }

    def load_validation_layernorm_moment_adapter_state_dict(self, state):
        self.load_state_dict(state, strict=False)

    def apply_forecast_moment_adapter(self, forecast):
        if not getattr(self, 'forecast_moment_adapter_enabled', False):
            return forecast
        scale = torch.exp(0.5 * self.forecast_moment_adapter_log_variance_scale)
        return forecast * scale + self.forecast_moment_adapter_mean_delta

    def train(self, mode=True):
        # Keep dropout/batch-normalization deterministic while allowing the
        # two external adapter scalars to receive gradients.
        nn.Module.train(self, False)
        return self
