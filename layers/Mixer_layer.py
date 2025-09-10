import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt, ptwt
import math
from torch.nn.functional import gelu as gelu


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout, device):
        """
        Single MLP, as defined in the paper, contains two fully-connected layers
        and a GELU nonlinearity.

        num_hidden_dim * mlp_dim_factor: hidden mlp width in token mixing/channel mixing.
        """
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, device=device)
        self.fc2 = nn.Linear(hidden_dim, in_dim, device=device)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout(gelu(self.fc1(x)))
        x = self.dropout(self.fc2(x))
        return x


class ChannelMixer(nn.Module):
    def __init__(self, in_dim, channel_in, hidden_dim, dropout, device):
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_dim, device=device)
        self.mlp = MLP(channel_in, hidden_dim, dropout, device)

    def forward(self, x):
        residual = x  # [B, P, C, D]
        x = self.layer_norm(x)
        x = x.transpose(-1, -2)  # [B, P, D, C]
        x = self.mlp(x)  # [B, P, D, C]
        x = x.transpose(-1, -2)  # [B, P, C, D]
        x = x + residual
        return x


class TemporalMixer(nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout, device):
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_dim, device=device)
        self.mlp = MLP(in_dim, hidden_dim, dropout, device)

    def forward(self, x):
        residual = x  # [B, P, C, D]
        x = self.layer_norm(x)
        x = self.mlp(x)  # [B, P, C, D]
        x = x + residual
        return x


class MixerLayer(nn.Module):
    def __init__(self, temporal_dim, channel_dim, D_c, D_t, dropout, device='cpu'):
        super().__init__()
        self.channel_mixer = ChannelMixer(temporal_dim, channel_dim, D_c, dropout, device)
        self.temporal_mixer = TemporalMixer(temporal_dim, D_t, dropout, device)

    def forward(self, x):
        # x: [B, P, C, D]
        x = self.temporal_mixer(x)  # [B, P, C, D]
        x = self.channel_mixer(x)  # [B, P, C, D]
        return x
