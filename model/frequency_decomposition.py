import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.fft import fft, ifft, fftfreq, rfft, irfft


class FrequencyAnalyzer(nn.Module):

    def __init__(self, window_size, feature_num):
        super(FrequencyAnalyzer, self).__init__()
        self.window_size = window_size
        self.feature_num = feature_num
        
        self.freq_feature_extractor = nn.Sequential(
            nn.Linear(window_size // 2 + 1, window_size),
            nn.GELU(),
            nn.Linear(window_size, window_size),
            nn.LayerNorm(window_size)
        )
        
    def forward(self, x):
        # x: [Batch, Length, Feature]
        batch_size, seq_len, feat_num = x.shape
        freq_features_list = []
        for i in range(feat_num):
            x_freq_complex = rfft(x[:, :, i], dim=1) # [Batch, seq_len // 2 + 1]
            x_mag = torch.abs(x_freq_complex) # [Batch, seq_len // 2 + 1]
            
            freq_feat = self.freq_feature_extractor(x_mag) # [Batch, window_size]
            freq_features_list.append(freq_feat)
        
        freq_output = torch.stack(freq_features_list, dim=-1)
        return freq_output


class SpectralDecomposition(nn.Module):
    
    def __init__(self, window_size, feature_num, model_dim):
        super(SpectralDecomposition, self).__init__()
        self.window_size = window_size
        self.feature_num = feature_num
        self.model_dim = model_dim
        
        self.low_freq_extractor = nn.Sequential(
            nn.Linear(feature_num, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim)
        )
        
        self.high_freq_extractor = nn.Sequential(
            nn.Linear(feature_num, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim)
        )
        
        self.mid_freq_extractor = nn.Sequential(
            nn.Linear(feature_num, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim)
        )
        
    def frequency_filter(self, x_freq_complex, freq_type='low'):
        # x_freq_complex: [Batch, Length, Feature] 
        batch_size, seq_len, feat_num = x_freq_complex.shape
        freqs = fftfreq(seq_len, d=1.0).to(x_freq_complex.device) # [seq_len]
        
        if freq_type == 'low':
            mask = torch.abs(freqs) < 0.1
        elif freq_type == 'high':
            mask = torch.abs(freqs) > 0.3
        else:  # mid
            mask = (torch.abs(freqs) >= 0.1) & (torch.abs(freqs) <= 0.3)
        
        mask = mask.unsqueeze(0).unsqueeze(-1)
        
        filtered_freq = x_freq_complex.clone()
        filtered_freq = torch.where(mask, filtered_freq, torch.zeros_like(filtered_freq))
        return filtered_freq
    
    def forward(self, freq_features):
        # freq_features: [Batch, Length, Feature] ( FrequencyAnalyzer)
        
        x_freq_complex = fft(freq_features, dim=1) # [Batch, Length, Feature] 
        
        low_freq_complex = self.frequency_filter(x_freq_complex, 'low')
        mid_freq_complex = self.frequency_filter(x_freq_complex, 'mid')
        high_freq_complex = self.frequency_filter(x_freq_complex, 'high')
        
        # low_time, mid_time, high_time: [Batch, Length, Feature]
        low_time = torch.real(ifft(low_freq_complex, dim=1))
        mid_time = torch.real(ifft(mid_freq_complex, dim=1))
        high_time = torch.real(ifft(high_freq_complex, dim=1))
        
          # low_features, mid_features, high_features: [Batch, Length, Model_Dim]
        low_features = self.low_freq_extractor(low_time)
        mid_features = self.mid_freq_extractor(mid_time)
        high_features = self.high_freq_extractor(high_time)
        
        return low_features, mid_features, high_features


class FrequencyDomainDecomposition(nn.Module):
   
    def __init__(self, window_size, feature_num, model_dim):
        super(FrequencyDomainDecomposition, self).__init__()
        
        self.frequency_analyzer = FrequencyAnalyzer(window_size, feature_num)
        self.spectral_decomposition = SpectralDecomposition(window_size, feature_num, model_dim)
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(3 * model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.LayerNorm(model_dim)
        )

        
    def forward(self, x):

        freq_features = self.frequency_analyzer(x)
        
        low_freq, mid_freq, high_freq = self.spectral_decomposition(freq_features)
        
        combined_features = torch.cat([low_freq, mid_freq, high_freq], dim=-1) # [B, L, 3*M]
        fused_features = self.feature_fusion(combined_features) # [B, L, M]
        
        return fused_features, low_freq, mid_freq, high_freq