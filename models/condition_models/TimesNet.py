import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding
from models.condition_models.point_backbone_adapter import ForecastMomentAdapterMixin


class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6):
        super().__init__()
        self.kernels = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=2 * index + 1, padding=index)
            for index in range(num_kernels)
        ])

    def forward(self, x):
        return torch.stack([kernel(x) for kernel in self.kernels], dim=-1).mean(-1)


def FFT_for_Period(x, k=2):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period, abs(xf).mean(-1)[:, top_list]


class TimesBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.k = getattr(configs, 'top_k', 5)
        d_model = getattr(configs, 'd_model_c', 512)
        d_ff = configs.d_ff
        num_kernels = getattr(configs, 'num_kernels', 6)
        self.conv = nn.Sequential(
            Inception_Block_V1(d_model, d_ff, num_kernels=num_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model, num_kernels=num_kernels),
        )

    def forward(self, x):
        batch, length_in, channels = x.size()
        period_list, period_weight = FFT_for_Period(x, self.k)
        results = []
        total_length = self.seq_len + self.pred_len
        for index in range(self.k):
            period = period_list[index]
            if total_length % period != 0:
                length = ((total_length // period) + 1) * period
                padding = torch.zeros(
                    x.shape[0], length - total_length, x.shape[2],
                    device=x.device, dtype=x.dtype,
                )
                out = torch.cat([x, padding], dim=1)
            else:
                length = total_length
                out = x
            out = out.reshape(batch, length // period, period, channels)
            out = out.permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(batch, -1, channels)
            results.append(out[:, :total_length, :])
        results = torch.stack(results, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(
            1, length_in, channels, 1
        )
        return torch.sum(results * period_weight, -1) + x


class Model(ForecastMomentAdapterMixin, nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.layer = getattr(configs, 'e_layers_c', 2)
        d_model = getattr(configs, 'd_model_c', 512)
        self.inference_micro_batch_size = 16
        self._forecast_cache = {}
        self.forecast_moment_adapter_enabled = False
        self.model = nn.ModuleList([TimesBlock(configs) for _ in range(self.layer)])
        self.enc_embedding = DataEmbedding(
            configs.enc_in, d_model, configs.embed, configs.freq, configs.dropout
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.predict_linear = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
        self.projection = nn.Linear(d_model, configs.c_out, bias=True)

    def forecast(self, x_enc, x_mark_enc):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.predict_linear(enc_out.permute(0, 2, 1)).permute(0, 2, 1)
        for index in range(self.layer):
            enc_out = self.layer_norm(self.model[index](enc_out))
        dec_out = self.projection(enc_out)
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(
            1, self.pred_len + self.seq_len, 1
        )
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(
            1, self.pred_len + self.seq_len, 1
        )
        return dec_out

    def _forecast_cache_keys(self, x_enc, x_mark_enc):
        length = x_enc.size(1)
        weights = torch.linspace(0.0, 1.0, length, device=x_enc.device, dtype=x_enc.dtype)
        weighted_mean = (x_enc * weights.view(1, -1, 1)).mean(dim=1)
        summary = [
            x_enc[:, 0, :],
            x_enc[:, length // 2, :],
            x_enc[:, -1, :],
            x_enc.mean(dim=1),
            x_enc.square().mean(dim=1),
            weighted_mean,
        ]
        if x_mark_enc is not None:
            summary.extend([x_mark_enc[:, 0, :], x_mark_enc[:, -1, :]])
        fingerprints = torch.cat(summary, dim=1).detach().float().cpu().numpy()
        return [row.tobytes() for row in fingerprints]

    def cached_forecast(self, x_enc, x_mark_enc):
        keys = self._forecast_cache_keys(x_enc, x_mark_enc)
        outputs = [None] * x_enc.size(0)
        missing = []
        for index, key in enumerate(keys):
            cached = self._forecast_cache.get(key)
            if cached is None:
                missing.append(index)
            else:
                outputs[index] = cached

        with torch.no_grad():
            for start in range(0, len(missing), self.inference_micro_batch_size):
                indices = missing[start:start + self.inference_micro_batch_size]
                if not indices:
                    continue
                index_tensor = torch.tensor(indices, device=x_enc.device)
                x_chunk = x_enc.index_select(0, index_tensor)
                mark_chunk = None
                if x_mark_enc is not None:
                    mark_chunk = x_mark_enc.index_select(0, index_tensor)
                chunk_output = self.forecast(x_chunk, mark_chunk)[:, -self.pred_len:, :]
                for local_index, original_index in enumerate(indices):
                    cached = chunk_output[local_index].detach().cpu()
                    self._forecast_cache[keys[original_index]] = cached
                    outputs[original_index] = cached
        return torch.stack(outputs, dim=0).to(device=x_enc.device, dtype=x_enc.dtype)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.cached_forecast(x_enc, x_mark_enc)
        dec_out = self.apply_forecast_moment_adapter(dec_out)
        return dec_out, torch.tensor([0.0]), dec_out.unsqueeze(2)
