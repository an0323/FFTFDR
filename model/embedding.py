import math

import torch
from torch import nn


class PositionEmbedding(nn.Module):
    def __init__(self, model_dim, max_len=5000):
        super(PositionEmbedding, self).__init__()
        pe = torch.zeros(max_len, model_dim)
        pe.require_grad = False

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, model_dim, 2).float() * (-math.log(10000.0) / model_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        x = self.pe[:, : x.size(1), :]

        return self.norm(x)


class TimeEmbedding(nn.Module):
    def __init__(self, model_dim, time_num):
        super(TimeEmbedding, self).__init__()
        self.conv = nn.Conv1d(in_channels=time_num, out_channels=model_dim, kernel_size=(1,))
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="leaky_relu")

        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)

        return self.norm(x)


class DataEmbedding(nn.Module):
    def __init__(self, model_dim, feature_num):
        super(DataEmbedding, self).__init__()
        self.conv = nn.Conv1d(in_channels=feature_num, out_channels=model_dim, kernel_size=(1,))
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)

        return x



class FrequencyEmbedding(nn.Module):
    """
    【新增模块】频域嵌入
    将输入的频域幅值特征映射到时域维度，作为全局上下文注入。
    """
    def __init__(self, window_size, model_dim, feature_num):
        super(FrequencyEmbedding, self).__init__()
        # rfft 的输出长度是 floor(N/2) + 1
        self.freq_len = window_size // 2 + 1
        
        # 1. 将频域长度映射回时域长度 (Learned Spectral Basis)
        # 这允许模型学习哪些频率分量对应哪些时间位置的激活
        self.freq_to_time = nn.Linear(self.freq_len, window_size)
        
        # 2. 特征维度投影
        self.feature_projection = nn.Linear(feature_num, model_dim)
        
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x):
        # x: [Batch, Length, Feature]
        
        # 1. 计算 FFT 并取幅值 (Amplitude)
        # rfft 结果是复数，abs() 得到模长
        x_fft = torch.fft.rfft(x, dim=1).abs() # [Batch, Freq_Len, Feature]
        
        # 2. 维度变换以进行映射
        x_fft = x_fft.permute(0, 2, 1) # [Batch, Feature, Freq_Len]
        
        # 3. 映射回时域长度
        # 这里相当于学习了一组基函数，将频谱分布转换回时间序列的形状
        x_time_context = self.freq_to_time(x_fft) # [Batch, Feature, Window_Size]
        
        # 4. 调整回标准形状
        x_time_context = x_time_context.permute(0, 2, 1) # [Batch, Window_Size, Feature]
        
        # 5. 投影到模型维度
        x_emb = self.feature_projection(x_time_context) # [Batch, Window_Size, Model_Dim]
        
        return self.norm(x_emb)