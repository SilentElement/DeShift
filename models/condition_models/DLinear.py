import torch
from torch import nn

from layers.Autoformer_EncDec import series_decomp
from models.condition_models.point_backbone_adapter import ForecastMomentAdapterMixin


class Model(ForecastMomentAdapterMixin, nn.Module):
    def __init__(self, configs, individual=False):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.decompsition = series_decomp(configs.moving_avg)
        self.individual = bool(getattr(configs, 'individual', individual))
        self.channels = configs.enc_in
        self.forecast_moment_adapter_enabled = False

        if self.individual:
            self.Linear_Seasonal = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)
            ])
            self.Linear_Trend = nn.ModuleList([
                nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)
            ])
        else:
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def forecast(self, x_enc):
        seasonal_init, trend_init = self.decompsition(x_enc)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)
        if self.individual:
            seasonal_output = torch.zeros(
                seasonal_init.size(0), seasonal_init.size(1), self.pred_len,
                device=seasonal_init.device, dtype=seasonal_init.dtype,
            )
            trend_output = torch.zeros_like(seasonal_output)
            for index in range(self.channels):
                seasonal_output[:, index, :] = self.Linear_Seasonal[index](
                    seasonal_init[:, index, :]
                )
                trend_output[:, index, :] = self.Linear_Trend[index](
                    trend_init[:, index, :]
                )
        else:
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
        return (seasonal_output + trend_output).permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.apply_forecast_moment_adapter(self.forecast(x_enc))
        return dec_out[:, -self.pred_len:, :], torch.tensor([0.0]), dec_out.unsqueeze(2)
