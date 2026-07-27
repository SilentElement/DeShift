import torch
from torch import nn


class AdditiveNormAdapter(nn.Module):
    def __init__(self, base_norm, hidden_size):
        super().__init__()
        self.base_norm = base_norm
        self.hidden_size = hidden_size
        self.enabled = True
        self.norm_adapter_delta = nn.Parameter(torch.zeros(hidden_size))

        for param in self.base_norm.parameters():
            param.requires_grad = False

    def forward(self, x):
        y = self.base_norm(x)
        if not self.enabled:
            return y
        shape = [1] * y.dim()
        shape[-1] = self.hidden_size
        return y + self.norm_adapter_delta.view(*shape)


class MomentNormAdapter(nn.Module):
    """Validation-time mean/variance correction around a LayerNorm module.

    Both corrections are scalar per normalization layer.  A zero mean shift and
    zero log-variance scale reproduce the wrapped LayerNorm exactly, while the
    log parameterization keeps the adjusted variance positive.
    """

    def __init__(self, base_norm):
        super().__init__()
        if not isinstance(base_norm, nn.LayerNorm):
            raise TypeError('MomentNormAdapter only supports nn.LayerNorm modules')
        self.base_norm = base_norm
        self.enabled = False
        self.moment_adapter_mean_delta = nn.Parameter(torch.zeros(()))
        self.moment_adapter_log_variance_scale = nn.Parameter(torch.zeros(()))

        for param in self.base_norm.parameters():
            param.requires_grad = False

    def forward(self, x):
        if not self.enabled:
            return self.base_norm(x)

        normalized_dims = tuple(range(x.dim() - len(self.base_norm.normalized_shape), x.dim()))
        work_x = x.float()
        mean = work_x.mean(dim=normalized_dims, keepdim=True)
        variance = (work_x - mean).square().mean(dim=normalized_dims, keepdim=True)
        adjusted_variance = variance * torch.exp(self.moment_adapter_log_variance_scale)
        y = (work_x - mean - self.moment_adapter_mean_delta) * torch.rsqrt(
            adjusted_variance + self.base_norm.eps
        )
        y = y.to(dtype=x.dtype)

        if self.base_norm.elementwise_affine:
            y = y * self.base_norm.weight
            if self.base_norm.bias is not None:
                y = y + self.base_norm.bias
        return y


class Chronos2LayerNormMomentAdapter(nn.Module):
    """Frozen Chronos2 RMSNorm with scalar validation-time moment corrections."""

    def __init__(self, base_norm):
        super().__init__()
        if not _is_chronos2_layer_norm(base_norm):
            raise TypeError('Chronos2LayerNormMomentAdapter requires Chronos2LayerNorm')
        self.base_norm = base_norm
        self.enabled = False
        # Chronos2 normalizes each token across all hidden features.  Keep one
        # scalar correction per layer so the adapter changes that statistic,
        # rather than acting as a hidden-channel bias.
        self.layernorm_moment_adapter_mean_delta = nn.Parameter(
            torch.zeros((), device=base_norm.weight.device, dtype=base_norm.weight.dtype)
        )
        self.layernorm_moment_adapter_log_variance_scale = nn.Parameter(
            torch.zeros((), device=base_norm.weight.device, dtype=base_norm.weight.dtype)
        )

        for param in self.base_norm.parameters():
            param.requires_grad = False

    def forward(self, hidden_states):
        if not self.enabled:
            return self.base_norm(hidden_states)

        adjusted_states = hidden_states.to(torch.float32) - self.layernorm_moment_adapter_mean_delta
        variance = adjusted_states.square().mean(-1, keepdim=True)
        variance = variance * torch.exp(self.layernorm_moment_adapter_log_variance_scale)
        adjusted_states = adjusted_states * torch.rsqrt(variance + self.base_norm.variance_epsilon)
        if self.base_norm.weight.dtype in [torch.float16, torch.bfloat16]:
            adjusted_states = adjusted_states.to(self.base_norm.weight.dtype)
        return self.base_norm.weight * adjusted_states


class LayerOutputNormAdapter(nn.Module):
    def __init__(self, base_layer, hidden_size):
        super().__init__()
        self.base_layer = base_layer
        self.hidden_size = hidden_size
        self.enabled = True
        self.layer_output_adapter_delta = nn.Parameter(torch.zeros(hidden_size))

    def _adapt(self, y):
        if not self.enabled:
            return y
        shape = [1] * y.dim()
        shape[-1] = self.hidden_size
        return y + self.layer_output_adapter_delta.view(*shape)

    def forward(self, *args, **kwargs):
        result = self.base_layer(*args, **kwargs)
        if isinstance(result, tuple):
            return (self._adapt(result[0]),) + result[1:]
        return self._adapt(result)


def _find_parent_module(model, module_name):
    parts = module_name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _matches_target(module_name, targets):
    return any(module_name == target or module_name.endswith('.' + target) for target in targets)


def _is_chronos2_layer_norm(module):
    return (
        module.__class__.__name__ == 'Chronos2LayerNorm'
        and hasattr(module, 'weight')
        and hasattr(module, 'variance_epsilon')
    )


def _infer_hidden_size(module):
    if isinstance(module, nn.LayerNorm):
        return int(module.normalized_shape[-1])
    if isinstance(module, nn.BatchNorm1d):
        return int(module.num_features)
    if isinstance(module, nn.Sequential):
        for child in module.modules():
            if child is module:
                continue
            hidden_size = _infer_hidden_size(child)
            if hidden_size is not None:
                return hidden_size
    if isinstance(module, AdditiveNormAdapter):
        return module.hidden_size
    if isinstance(module, LayerOutputNormAdapter):
        return module.hidden_size
    if hasattr(module, 'self_attn') and hasattr(module.self_attn, 'W_Q'):
        return int(module.self_attn.W_Q.in_features)
    return None


def attach_moment_norm_adapters(model, targets):
    """Wrap selected LayerNorm modules with validation-time moment adapters."""
    targets = [target.strip() for target in targets if target.strip()]
    if not targets:
        raise ValueError('At least one moment adapter target must be provided')

    attached = []
    for name, module in list(model.named_modules()):
        if isinstance(module, (AdditiveNormAdapter, MomentNormAdapter)):
            continue
        if not isinstance(module, nn.LayerNorm) or not _matches_target(name, targets):
            continue
        parent, child_name = _find_parent_module(model, name)
        setattr(parent, child_name, MomentNormAdapter(module))
        attached.append(name)

    if not attached:
        raise ValueError('No matching LayerNorm modules found for targets: {}'.format(','.join(targets)))
    return attached


def attach_chronos2_moment_norm_adapters(model):
    """Attach one adapter to every actual Chronos2 LayerNorm module."""
    attached = []
    for name, module in list(model.named_modules()):
        if isinstance(module, Chronos2LayerNormMomentAdapter):
            continue
        if not _is_chronos2_layer_norm(module):
            continue
        parent, child_name = _find_parent_module(model, name)
        setattr(parent, child_name, Chronos2LayerNormMomentAdapter(module))
        attached.append(name)

    if not attached:
        raise ValueError('No Chronos2LayerNorm modules found for moment adapters')
    return attached


def attach_norm_adapters(model, targets):
    targets = [target.strip() for target in targets if target.strip()]
    if not targets:
        raise ValueError('At least one norm adapter target must be provided')

    attached = []
    for name, module in list(model.named_modules()):
        if isinstance(module, AdditiveNormAdapter):
            continue
        if not _matches_target(name, targets):
            continue
        hidden_size = _infer_hidden_size(module)
        if hidden_size is None:
            continue
        parent, child_name = _find_parent_module(model, name)
        setattr(parent, child_name, AdditiveNormAdapter(module, hidden_size))
        attached.append(name)

    if not attached:
        raise ValueError('No matching normalization modules found for targets: {}'.format(','.join(targets)))
    return attached


def attach_layer_output_norm_adapters(model, name_fragment='encoder.layers'):
    attached = []
    for name, module in list(model.named_modules()):
        if isinstance(module, LayerOutputNormAdapter):
            continue
        if name_fragment not in name:
            continue
        if not (hasattr(module, 'self_attn') and hasattr(module.self_attn, 'W_Q')):
            continue
        hidden_size = _infer_hidden_size(module)
        if hidden_size is None:
            continue
        parent, child_name = _find_parent_module(model, name)
        setattr(parent, child_name, LayerOutputNormAdapter(module, hidden_size))
        attached.append(name)

    if not attached:
        raise ValueError('No matching encoder layer modules found for output norm adapters')
    return attached


def mark_only_norm_adapters_as_trainable(model):
    trainable = []
    for name, param in model.named_parameters():
        param.requires_grad = 'norm_adapter_delta' in name or 'layer_output_adapter_delta' in name
        if param.requires_grad:
            trainable.append(param)
    return trainable


def mark_only_moment_norm_adapters_as_trainable(model):
    trainable = []
    for name, param in model.named_parameters():
        param.requires_grad = (
            'moment_adapter_mean_delta' in name
            or 'moment_adapter_log_variance_scale' in name
        )
        if param.requires_grad:
            trainable.append(param)
    return trainable


def set_norm_adapters_enabled(model, enabled=True):
    for module in model.modules():
        if isinstance(module, (AdditiveNormAdapter, LayerOutputNormAdapter)):
            module.enabled = enabled


def set_moment_norm_adapters_enabled(model, enabled=True):
    for module in model.modules():
        if isinstance(module, (MomentNormAdapter, Chronos2LayerNormMomentAdapter)):
            module.enabled = enabled


def norm_adapter_state_dict(model):
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if 'norm_adapter_delta' in name or 'layer_output_adapter_delta' in name
    }


def moment_norm_adapter_state_dict(model):
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if 'moment_adapter_mean_delta' in name
        or 'moment_adapter_log_variance_scale' in name
    }
