import torch
from torch import nn

from model.block import SpatialTemporalTransformerBlock, TemporalTransformerBlock, DecompositionBlock
from model.embedding import DataEmbedding, PositionEmbedding, TimeEmbedding, FrequencyEmbedding
from model.subtraction import OffsetSubtraction


class LearnableSpectralTrend(nn.Module):

    def __init__(self, window_size, feature_num):
        super(LearnableSpectralTrend, self).__init__()
        self.window_size = window_size
        self.freq_len = window_size // 2 + 1
        

        self.spectral_weight = nn.Parameter(torch.randn(1, self.freq_len, feature_num))
        

        with torch.no_grad():
            decay = torch.linspace(5, -5, self.freq_len)
            decay = decay.view(1, -1, 1).repeat(1, 1, feature_num)
            self.spectral_weight.copy_(decay)

    def forward(self, x):
        # x: [Batch, Length, Feature]

        x_fft = torch.fft.rfft(x, dim=1)
        
        mask = torch.sigmoid(self.spectral_weight)
        
        x_filtered = x_fft * mask.to(x.device)
        
        trend = torch.fft.irfft(x_filtered, n=self.window_size, dim=1)
        
        return trend




class DataEncoder(nn.Module):
    def __init__(self, window_size, model_dim, ff_dim, atten_dim, feature_num, block_num, head_num, dropout):
        super(DataEncoder, self).__init__()
        self.data_embedding = DataEmbedding(model_dim, feature_num)
        self.position_embedding = PositionEmbedding(model_dim)
        self.freq_embedding = FrequencyEmbedding(window_size, model_dim, feature_num)

        self.encoder_blocks = nn.ModuleList()
        for i in range(block_num):
            dp = 0 if i == block_num - 1 else dropout
            self.encoder_blocks.append(
                SpatialTemporalTransformerBlock(window_size, model_dim, ff_dim, atten_dim, head_num, dp)
            )

    def forward(self, x):

        x = self.data_embedding(x) + self.position_embedding(x) + self.freq_embedding(x)

        for block in self.encoder_blocks:
            x = block(x)

        return x
        


class TimeEncoder(nn.Module):
    def __init__(self, model_dim, ff_dim, atten_dim, time_num, block_num, head_num, dropout):
        super(TimeEncoder, self).__init__()
        self.time_embed = TimeEmbedding(model_dim, time_num)

        self.encoder_blocks = nn.ModuleList()
        for i in range(block_num):
            dp = 0 if i == block_num - 1 else dropout
            self.encoder_blocks.append(
                TemporalTransformerBlock(model_dim, ff_dim, atten_dim, head_num, dp)
            )

    def forward(self, x):
        x = self.time_embed(x)

        for block in self.encoder_blocks:
            x = block(x)

        return x


class DynamicDecomposition(nn.Module):
    def __init__(self, window_size, model_dim, ff_dim, atten_dim, feature_num, time_num, block_num, head_num, dropout,
                 d):
        super(DynamicDecomposition, self).__init__()
        self.data_encoder = DataEncoder(window_size, model_dim, ff_dim, atten_dim, feature_num, block_num,
                                        head_num, dropout)
        self.time_encoder = TimeEncoder(model_dim, ff_dim, atten_dim, time_num, block_num, head_num, dropout)

        self.decomposition_blocks = nn.ModuleList()
        for i in range(block_num):
            dp = 0 if i == block_num - 1 else dropout
            self.decomposition_blocks.append(
                DecompositionBlock(model_dim, ff_dim, atten_dim, feature_num, head_num, dp)
            )

        self.minus = OffsetSubtraction(window_size, feature_num, d)

    def forward(self, data, time):
        residual = data.clone()

        data = self.data_encoder(data)
        time = self.time_encoder(time)
        stable = torch.zeros_like(residual).to(data.device)

        for block in self.decomposition_blocks:
            tmp_stable, data = block(data, time)
            stable = stable + tmp_stable

        remaining = self.minus(residual, stable)
        trend = torch.mean(self.minus(residual, stable), dim=1).unsqueeze(1).repeat(1, data.shape[1], 1)
        return stable, trend
