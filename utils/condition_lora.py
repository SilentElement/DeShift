import math

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=4, alpha=8.0, dropout=0.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError('LoRALinear can only wrap nn.Linear')
        if rank <= 0:
            raise ValueError('LoRA rank must be positive')

        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = False

        self.lora_A = nn.Parameter(torch.empty(rank, base_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        for param in self.base_layer.parameters():
            param.requires_grad = False

    def forward(self, x):
        result = self.base_layer(x)
        if not self.enabled:
            return result
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return result + delta * self.scaling


def _find_parent_module(model, module_name):
    parts = module_name.split('.')
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _matches_target(module_name, targets):
    return any(module_name == target or module_name.endswith('.' + target) for target in targets)


def attach_lora_adapters(model, targets, rank=4, alpha=8.0, dropout=0.0):
    targets = [target.strip() for target in targets if target.strip()]
    if not targets:
        raise ValueError('At least one LoRA target must be provided')

    attached = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not _matches_target(name, targets):
            continue
        parent, child_name = _find_parent_module(model, name)
        if isinstance(getattr(parent, child_name), LoRALinear):
            attached.append(name)
            continue
        setattr(parent, child_name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
        attached.append(name)

    if not attached:
        raise ValueError('No matching nn.Linear modules found for LoRA targets: {}'.format(','.join(targets)))
    return attached


def mark_only_lora_as_trainable(model):
    trainable = []
    for name, param in model.named_parameters():
        param.requires_grad = 'lora_' in name
        if param.requires_grad:
            trainable.append(param)
    return trainable


def set_lora_enabled(model, enabled=True):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.enabled = enabled


def lora_state_dict(model):
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if 'lora_' in name
    }
