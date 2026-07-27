import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from utils.condition_norm_adapter import (
    attach_moment_norm_adapters,
    mark_only_moment_norm_adapters_as_trainable,
    moment_norm_adapter_state_dict,
    set_moment_norm_adapters_enabled,
)
import numpy as np


class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.layernorm_moment_adapter_enabled = False
        self.layernorm_moment_adapter_params = []
        d_model = getattr(configs, 'd_model', configs.d_model_c)
        n_heads = getattr(configs, 'n_heads', configs.n_heads_c)
        e_layers = getattr(configs, 'e_layers', configs.e_layers_c)
        factor = getattr(configs, 'factor', configs.factor_c)
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.class_strategy = getattr(configs, 'class_strategy', 'projection')
        # Encoder-only architecture
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(mask_flag=False, factor=factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), d_model, n_heads),
                    d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.projector = nn.Linear(d_model, configs.pred_len, bias=True)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Accept Time-Series-Library checkpoints that name the head ``projection``."""
        state_dict = state_dict.copy()
        for suffix in ('weight', 'bias'):
            source = 'projection.{}'.format(suffix)
            target = 'projector.{}'.format(suffix)
            if source in state_dict and target not in state_dict:
                state_dict[target] = state_dict.pop(source)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def train(self, mode=True):
        # The pretrained point predictor remains deterministic and frozen;
        # moment-adapter parameters still receive gradients in eval mode.
        super().train(False)
        return self

    def attach_validation_layernorm_moment_adapters(self):
        if not self.layernorm_moment_adapter_params:
            attached = attach_moment_norm_adapters(
                self,
                targets=('norm1', 'norm2', 'norm'),
            )
            self.layernorm_moment_adapter_params = mark_only_moment_norm_adapters_as_trainable(self)
        else:
            attached = []
        self.set_validation_layernorm_moment_adapters_enabled(False)
        return attached, self.layernorm_moment_adapter_params

    def set_validation_layernorm_moment_adapters_enabled(self, enabled):
        set_moment_norm_adapters_enabled(self, enabled)
        for parameter in self.layernorm_moment_adapter_params:
            parameter.requires_grad = enabled
        self.layernorm_moment_adapter_enabled = enabled

    def validation_layernorm_moment_adapter_state_dict(self):
        return moment_norm_adapter_state_dict(self)

    def load_validation_layernorm_moment_adapter_state_dict(self, state):
        self.load_state_dict(state, strict=False)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        B, _, N = x_enc.shape # B L N
        # B: batch_size;    E: d_model;
        # L: seq_len;       S: pred_len;
        # N: number of variate (tokens), can also includes covariates

        # Embedding
        # B L N -> B N E                (B L N -> B L E in the vanilla Transformer)
        # enc_out = self.enc_embedding(x_enc, x_mark_enc) # covariates (e.g timestamp) can be also embedded as tokens
        enc_out = self.enc_embedding(x_enc)

        # B N E -> B N E                (B L E -> B L E in the vanilla Transformer)
        # the dimensions of embedded time series has been inverted, and then processed by native attn, layernorm and ffn modules
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # B N E -> B N S -> B S N
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N] # filter the covariates

        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out, enc_out[:,:N].unsqueeze(2)


    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out, enc_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :], torch.tensor([0.0]), enc_out  # [B, L, D]
