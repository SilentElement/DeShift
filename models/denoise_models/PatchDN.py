

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import Attention, Mlp
import torch.nn.functional as F
import argparse
from einops import repeat
from .dm_layers.embedders import Time_series_PatchEmbed
from .dm_layers.PatchTST_layers import positional_encoding
# from model9_NS_transformer.ns_layers.RevIN import RevIN

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, d_model, hidden_size):
        super().__init__()
        self.embedding_table = nn.Linear(d_model, hidden_size , bias=True)

    def forward(self, y):
        embeddings=self.embedding_table(y)

        return embeddings


#################################################################################
#                                 Core PatchDN Model                                #
#################################################################################

class PatchDNBlock(nn.Module):
    """
    A PatchDN block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of PatchDN.
    """
    def __init__(self, hidden_size, patch_num, context_window):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(hidden_size*patch_num, context_window , bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        c : condition, [bsz, d_model]
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.flatten(x)
        x = self.linear(x)
        return x


class PatchDN(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        MTS_args,
        depth=2,
        mlp_ratio=4.0,
        learn_sigma=False,
        pe='zeros',
        learn_pe=True,

    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels =MTS_args.enc_in
        self.out_channels =self.in_channels * 2 if learn_sigma else self.in_channels
        self.num_heads = MTS_args.n_heads_d
        self.context_window= MTS_args.pred_len
        self.condition_hidden_size= MTS_args.d_model_c
        self.hidden_size= MTS_args.d_model_d
        self.use_pretraining_condition = MTS_args.use_pretraining_condition
        self.condition_prototype_fusion = getattr(MTS_args, 'condition_prototype_fusion', 'prototype_only')
        if self.condition_prototype_fusion not in {'prototype_only', 'additive'}:
            raise ValueError('condition_prototype_fusion must be prototype_only or additive')
        self.condition_prototype_num = getattr(MTS_args, 'condition_prototype_num', 40)
        if self.condition_prototype_num < 0:
            raise ValueError('condition_prototype_num must be non-negative')
        self.condition_prototype_scope = getattr(MTS_args, 'condition_prototype_scope', 'global')
        self.condition_prototype_mode = getattr(MTS_args, 'condition_prototype_mode', 'hard')
        self.condition_prototype_temperature = getattr(MTS_args, 'condition_prototype_temperature', 1.0)
        self.condition_prototype_swav_weight = getattr(MTS_args, 'condition_prototype_swav_weight', 0.0)
        self.condition_prototype_swav_temperature = getattr(
            MTS_args, 'condition_prototype_swav_temperature', 0.1
        )
        self.condition_prototype_swav_sinkhorn_epsilon = getattr(
            MTS_args, 'condition_prototype_swav_sinkhorn_epsilon', 0.05
        )
        self.condition_prototype_swav_sinkhorn_iterations = getattr(
            MTS_args, 'condition_prototype_swav_sinkhorn_iterations', 3
        )
        self.condition_prototype_swav_view_dropout = getattr(
            MTS_args, 'condition_prototype_swav_view_dropout', 0.1
        )
        self.use_condition_prototypes = self.condition_prototype_num > 0
        if self.condition_prototype_scope not in {'global', 'per_variable'}:
            raise ValueError('condition_prototype_scope must be global or per_variable')

        ###patch parameters
        self.patch_size = MTS_args.patch_size
        self.stride = MTS_args.stride
        self.padding_patch = MTS_args.padding_patch

        self.x_embedder = Time_series_PatchEmbed( self.context_window,self.patch_size,self.stride,self.padding_patch,self.hidden_size)
        patch_num= self.x_embedder.patch_num

        self.t_embedder = TimestepEmbedder(self.hidden_size)
        if self.use_pretraining_condition:
          self.y_embedder = LabelEmbedder(self.context_window, self.hidden_size)
        else:
          condition_patch_num = int(
              (MTS_args.seq_len - self.patch_size) / self.stride + 1
          )
          if self.padding_patch == 'end':
              condition_patch_num += 1
          self.y_embedder = LabelEmbedder(
              condition_patch_num * self.condition_hidden_size,
              self.hidden_size,
          )

        if self.use_condition_prototypes:
            if self.condition_prototype_scope == 'global':
                self.condition_prototypes = nn.Parameter(
                    torch.empty(self.condition_prototype_num, self.hidden_size)
                )
                self.condition_prototype_projector = nn.Sequential(
                    nn.Linear(self.in_channels * self.hidden_size, self.hidden_size),
                    nn.GELU(),
                    nn.Linear(self.hidden_size, self.hidden_size),
                )
            else:
                self.condition_prototypes = nn.Parameter(
                    torch.empty(self.in_channels, self.condition_prototype_num, self.hidden_size)
                )
                self.condition_prototype_projector = nn.Sequential(
                    nn.Linear(self.hidden_size, self.hidden_size),
                    nn.GELU(),
                    nn.Linear(self.hidden_size, self.hidden_size),
                )
            self.last_condition_prototype_weights = None
            self.last_condition_prototype_swav_assignments = None
        self.prototype_swav_loss = None

        # self.pos_embed = nn.Parameter(torch.zeros(1, patch_num, self.hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            PatchDNBlock(self.hidden_size, self.num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(self.hidden_size, patch_num, self.context_window)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.patch_num ** 0.5))
        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        nn.init.normal_(self.x_embedder.value_embedding.weight, std=0.02)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        if self.use_condition_prototypes:
            nn.init.normal_(self.condition_prototypes, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)


    def _condition_prototype_logits(self, prototype_query, temperature):
        query = F.normalize(prototype_query, dim=-1)
        prototypes = F.normalize(self.condition_prototypes, dim=-1)
        if self.condition_prototype_scope == 'global':
            return torch.matmul(query, prototypes.transpose(0, 1)) / temperature
        return torch.einsum('bnd,nkd->bnk', query, prototypes) / temperature

    @torch.no_grad()
    def _sinkhorn_assignments(self, logits):
        """Compute batch-balanced SwAV assignments from detached prototype logits."""
        epsilon = max(float(self.condition_prototype_swav_sinkhorn_epsilon), 1e-6)
        iterations = max(int(self.condition_prototype_swav_sinkhorn_iterations), 1)
        batch_size, prototype_num = logits.shape

        # Work in float32 so the exponential normalization remains stable under AMP.
        normalized_logits = logits.float() / epsilon
        normalized_logits = normalized_logits - normalized_logits.max(dim=1, keepdim=True).values
        assignments = torch.exp(normalized_logits).transpose(0, 1)
        assignments = assignments / assignments.sum().clamp_min(1e-12)

        for _ in range(iterations):
            assignments = assignments / assignments.sum(dim=1, keepdim=True).clamp_min(1e-12)
            assignments = assignments / prototype_num
            assignments = assignments / assignments.sum(dim=0, keepdim=True).clamp_min(1e-12)
            assignments = assignments / batch_size

        return (assignments * batch_size).transpose(0, 1).to(dtype=logits.dtype)

    def _prototype_sinkhorn_assignments(self, logits):
        """Balance assignments per prototype pool, preserving variable-specific pools."""
        if logits.dim() == 2:
            return self._sinkhorn_assignments(logits)
        if logits.dim() == 3:
            return torch.stack(
                [self._sinkhorn_assignments(logits[:, variable_index, :])
                 for variable_index in range(logits.size(1))],
                dim=1,
            )
        raise ValueError('Prototype logits must have shape [batch, prototypes] or [batch, variables, prototypes]')

    def _condition_prototype_swav_loss(self, y):
        """Use two MLP views of each complete multivariate condition for SwAV updates."""
        if not self.training or self.condition_prototype_swav_weight <= 0.0:
            return y.new_zeros(())

        dropout = float(self.condition_prototype_swav_view_dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError('condition_prototype_swav_view_dropout must be in [0, 1)')

        if self.condition_prototype_scope == 'global':
            prototype_input = y.reshape(y.size(0), -1)
        else:
            prototype_input = y
        view_one = F.dropout(prototype_input, p=dropout, training=True)
        view_two = F.dropout(prototype_input, p=dropout, training=True)
        logits_one = self._condition_prototype_logits(
            self.condition_prototype_projector(view_one),
            max(float(self.condition_prototype_swav_temperature), 1e-6),
        )
        logits_two = self._condition_prototype_logits(
            self.condition_prototype_projector(view_two),
            max(float(self.condition_prototype_swav_temperature), 1e-6),
        )

        assignments_one = self._prototype_sinkhorn_assignments(logits_one.detach())
        assignments_two = self._prototype_sinkhorn_assignments(logits_two.detach())
        loss_one = -(assignments_one * F.log_softmax(logits_two, dim=-1)).sum(dim=-1).mean()
        loss_two = -(assignments_two * F.log_softmax(logits_one, dim=-1)).sum(dim=-1).mean()
        self.last_condition_prototype_swav_assignments = assignments_one.detach()
        return 0.5 * (loss_one + loss_two)

    def _apply_condition_prototypes(self, y):
        """Select from the forecast embeddings, then form the non-time conditioning term."""
        if y.dim() != 3:
            raise ValueError('Expected condition embeddings with shape [batch, variables, hidden]')
        temperature = max(float(self.condition_prototype_temperature), 1e-6)
        if self.condition_prototype_scope == 'global':
            # Preserve the full ordered multivariate condition for one sample-level assignment.
            prototype_query = self.condition_prototype_projector(y.reshape(y.size(0), -1))
        else:
            prototype_query = self.condition_prototype_projector(y)
        logits = self._condition_prototype_logits(prototype_query, temperature)

        if self.condition_prototype_mode == 'hard':
            prototype_ids = torch.argmax(logits, dim=-1)
            hard_weights = F.one_hot(
                prototype_ids,
                num_classes=self.condition_prototype_num,
            ).to(dtype=logits.dtype)
            soft_weights = torch.softmax(logits, dim=-1)
            # Keep a discrete prototype in the forward pass while retaining gradients for the projector.
            if self.condition_prototype_fusion == 'prototype_only':
                # Cancel the soft term first so equal IDs give identical forward values.
                weights = hard_weights + (soft_weights - soft_weights.detach())
            else:
                # Preserve the original evaluation order for historical checkpoints.
                weights = hard_weights + soft_weights - soft_weights.detach()
            if self.condition_prototype_scope == 'global':
                prototype_condition = torch.matmul(weights, self.condition_prototypes)
            else:
                prototype_condition = torch.einsum('bnk,nkd->bnd', weights, self.condition_prototypes)
        elif self.condition_prototype_mode == 'weighted':
            weights = torch.softmax(logits, dim=-1)
            if self.condition_prototype_scope == 'global':
                prototype_condition = torch.matmul(weights, self.condition_prototypes)
            else:
                prototype_condition = torch.einsum('bnk,nkd->bnd', weights, self.condition_prototypes)
        else:
            raise ValueError('Unknown condition_prototype_mode: {}'.format(self.condition_prototype_mode))

        self.last_condition_prototype_weights = weights.detach()
        if self.condition_prototype_scope == 'global':
            prototype_condition = prototype_condition.unsqueeze(1)
        if self.condition_prototype_fusion == 'prototype_only':
            # The forecast selects the prototype. Only its shape is needed here.
            return prototype_condition.expand_as(y)
        return y + prototype_condition


    def forward(self,x,t,y):
        # print(f'y.shape: {y.shape}')
        """
        Forward pass of DiT.
        x: y^k or r^k, [bsz, pred_len, n_vars]
        t: time step,  [bsz, ]
        y: condition,  [bsz, pred_len, n_vars] if self.use_pretraining_condition else [bsz, n_vars, patch_num, d_model]

        """
        self.prototype_swav_loss = x.new_zeros(())
        x = x.permute(0,2,1)                 # [bsz, n_vars, pred_len]
        bsz, n_vars, pred_len=x.shape

        # patching
        x = self.x_embedder(x)               # [bsz*n_vars, patch_num, d_model]
        # time step embedding
        t = repeat(t, "b -> b d", d=n_vars).reshape(-1)                           # t: [bsz * n_vars]
        t = self.t_embedder(t)                                                    # t: [bsz * n_vars, D]

        if self.use_pretraining_condition:
            # y:[bsz, pred_len, n_vars]
            y = y.permute(0,2,1).reshape(bsz * n_vars, pred_len)
        else:
            # y:[bsz, n_vars, patch_num, d_model]
            _, _, patch_num, d_model = y.shape
            y = y.reshape(bsz * n_vars, patch_num * d_model)

        # print(f'y.shape: {y.shape}')
        y = self.y_embedder(y).reshape(bsz, n_vars, self.hidden_size)             # y: [bs, n_vars, D]
        if self.use_condition_prototypes:
            self.prototype_swav_loss = self._condition_prototype_swav_loss(y)
            y = self._apply_condition_prototypes(y)
        y = y.reshape(bsz * n_vars, self.hidden_size)
        c = t + y                                                                 # c: [bs * n_vars, D]

        for block in self.blocks:
            x = block(x, c)                                                       # u: [bs * n_vars x patch_num x d_model]

        x = self.final_layer(x, c)                                                # x: [bs * n_vars x context_window]

        x = x.reshape(bsz, n_vars, pred_len).permute(0,2,1)                       # x: [bs, n_vars, pred_len]
        return x
