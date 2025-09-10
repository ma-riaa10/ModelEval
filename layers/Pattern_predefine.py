import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
import os
import math
import pywt, ptwt
from statsmodels.tsa.seasonal import seasonal_decompose
from layers.RevIN import RevIN
import numpy as np


def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=1)
    # find period by amplitudes
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[1] // top_list
    return period


class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class PatternExtractor:
    """
    Pattern Extractor class
        Seasonality
        Trend
        Outlier
    """

    def __init__(self, configs, trend_type='encode'):
        """
        x: Tensor [1, L, N] or [B, L, N]
        """
        self.configs = configs
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.series_decomp = series_decomp(configs.moving_avg)
        self.trend_type = trend_type

    def __norm_stationary(self, x, norm_type='norm'):
        if norm_type == 'norm':
            # Normalization from Non-stationary Transformer
            self.means = x.mean(1, keepdim=True).detach()
            x = x - self.means
            self.stdev = torch.sqrt(torch.var(x, dim=0, keepdim=True, unbiased=False) + 1e-5)
            x /= self.stdev
        elif norm_type == 'denorm':
            # De-Normalization from Non-stationary Transformer
            x = x * (self.stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
            x = x + (self.means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return x

    def generate_pattern(self, x):
        self.seq_len = x.shape[1]
        seasonal_series, trend_series = self.series_decomp(x)
        seasonal_rule = self.__generate_seasonal_rule(seasonal_series)
        seasonal_rule = seasonal_rule.permute(0, 2, 1).reshape(x.shape[0] * x.shape[2], -1).detach().cpu().numpy()
        if self.trend_type == 'encode':
            trend_rule = self.__generate_trend_rule(trend_series)
            trend_rule = trend_rule.permute(0, 2, 1).reshape(x.shape[0] * x.shape[2], -1).detach().cpu().numpy()
        elif self.trend_type == 'diff':
            trend_rule = self.__generate_trend_rule2(trend_series)
            trend_rule = trend_rule.permute(0, 2, 1).reshape(x.shape[0] * x.shape[2], -1).detach().cpu().numpy()
        else:
            raise ValueError('Trend type only support encode or diff')
        outlier_rule = self.__generate_outlier_rule(x)
        outlier_rule = outlier_rule.permute(0, 2, 1).reshape(x.shape[0] * x.shape[2], -1).detach().cpu().numpy()

        # rules = np.concatenate((seasonal_rule, trend_rule, outlier_rule), axis=1)
        rules = trend_rule
        return rules

    def __generate_seasonal_rule(self, x, k=1):
        # [B, T, C]
        xf = torch.fft.rfft(x, dim=1)
        # find period by amplitudes
        frequency_list = abs(xf)
        frequency_list[:, 0, :] = 0
        _, top_list = torch.topk(frequency_list.permute(0, 2, 1), k)
        top_list = top_list.permute(0, 2, 1)
        # seasonal_rule = None
        # for i in range(k):
        #     top = top_list[:, i, :]
        #     ones = torch.ones_like(top)
        #     period = torch.div(ones, top)
        #     if seasonal_rule is None:
        #         seasonal_rule = period
        #     else:
        #         seasonal_rule = torch.stack((seasonal_rule, period), dim=1)
        return top_list

    def __generate_trend_rule2(self, x):
        x = torch.diff(x, dim=1)
        x[x > 0] = 1  # increasing trend
        x[x <= 0] = 0  # decreasing trend
        return x

    def __generate_trend_rule(self, trend_series):
        # trend style define
        STABLE = 0
        INCREASING = 1
        DECREASING = 2
        CONCAVE = 3
        CONVEX = 4

        series_len = self.seq_len
        START = torch.zeros(trend_series.shape[0], trend_series.shape[2], device=trend_series.device)
        END = (series_len - 1) * torch.ones(trend_series.shape[0], trend_series.shape[2], device=trend_series.device)
        _, MAX_INDEX = torch.max(trend_series, dim=1)
        _, MIN_INDEX = torch.min(trend_series, dim=1)
        trend_rule = torch.zeros(trend_series.shape[0], trend_series.shape[2], device=trend_series.device)

        INCREASING_MASK = (MIN_INDEX == START) & (MAX_INDEX == END)
        CONCAVE_MASK = (MIN_INDEX == START) & (MAX_INDEX != END)
        CONVEX_MASK = (MIN_INDEX != START) & (MAX_INDEX == END)
        DECREASING_MASK = (MAX_INDEX == START) & (MIN_INDEX == END)
        CONVEX_MASK2 = (MAX_INDEX == START) & (MIN_INDEX != END)
        CONCAVE_MASK2 = (MAX_INDEX != START) & (MIN_INDEX == END)

        trend_rule[INCREASING_MASK] = INCREASING
        trend_rule[CONCAVE_MASK] = CONCAVE
        trend_rule[CONVEX_MASK] = CONVEX
        trend_rule[DECREASING_MASK] = DECREASING
        trend_rule[CONVEX_MASK2] = CONVEX
        trend_rule[CONCAVE_MASK2] = CONCAVE

        # 其他情况视为 STABLE
        STABLE_MASK = ~ (INCREASING_MASK | CONCAVE_MASK | CONVEX_MASK | DECREASING_MASK | CONVEX_MASK2 | CONCAVE_MASK2)
        trend_rule[STABLE_MASK] = STABLE
        return trend_rule.unsqueeze(1)

    def __generate_outlier_rule(self, data):
        mean = data.mean(1)
        stdev = torch.sqrt(torch.var(data, dim=1, unbiased=False) + 1e-5)
        up_threshold = mean + stdev
        down_threshold = mean - stdev
        outlier_rule = torch.stack([up_threshold, down_threshold], dim=1)
        return outlier_rule
