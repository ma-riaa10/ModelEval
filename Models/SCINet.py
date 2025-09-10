# Models/SCINet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Splitting(nn.Module):
    def __init__(self):
        super(Splitting, self).__init__()

    def even(self, x):
        # x: [B, T, C] -> take even time steps
        return x[:, ::2, :]

    def odd(self, x):
        # x: [B, T, C] -> take odd time steps
        return x[:, 1::2, :]

    def forward(self, x):
        return self.even(x), self.odd(x)


class CausalConvBlock(nn.Module):
    def __init__(self, d_model, kernel_size=5, dropout=0.0):
        super(CausalConvBlock, self).__init__()
        self.causal_conv = nn.Sequential(
            # 1st conv (causal, length preserving)
            nn.ReplicationPad1d((kernel_size - 1, 0)),
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(dropout),
            # 2nd conv (also causal, length preserving)
            nn.ReplicationPad1d((kernel_size - 1, 0)),
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size),
            nn.Tanh(),
        )

    def forward(self, x):
        # x: [B, C, T]
        return self.causal_conv(x)



class SCIBlock(nn.Module):
    """
    One SCI block: split (even/odd), cross interactions, and updates.
    Expects input [B, T, C] and returns two sequences [B, T/2, C] each.
    """
    def __init__(self, d_model, kernel_size=5, dropout=0.0):
        super(SCIBlock, self).__init__()
        self.splitting = Splitting()
        self.modules_even = CausalConvBlock(d_model, kernel_size, dropout)
        self.modules_odd = CausalConvBlock(d_model, kernel_size, dropout)
        self.interactor_even = CausalConvBlock(d_model, kernel_size, dropout)
        self.interactor_odd = CausalConvBlock(d_model, kernel_size, dropout)

    def forward(self, x):
        x_even = x[:, ::2, :]  # even timesteps
        x_odd = x[:, 1::2, :]  # odd timesteps

        # prepare for Conv1d
        x_even = x_even.transpose(1, 2)  # [B, C, seq_len/2]
        x_odd = x_odd.transpose(1, 2)  # [B, C, seq_len/2]

        # apply convolution-based modules
        x_even_update = x_even * torch.exp(self.modules_even(x_odd))
        x_odd_update = x_odd * torch.exp(self.modules_odd(x_even))

        # back to [B, seq_len/2, C]
        x_even_update = x_even_update.transpose(1, 2)
        x_odd_update = x_odd_update.transpose(1, 2)

        return x_even_update, x_odd_update


class SCINet(nn.Module):
    """
    Recursive SCINet tree. Preserves input time length (with one-step pad if odd).
    Input/Output: [B, T, C]
    """
    def __init__(self, d_model, current_level=3, kernel_size=5, dropout=0.0):
        super(SCINet, self).__init__()
        self.current_level = current_level
        self.working_block = SCIBlock(d_model, kernel_size, dropout)

        if current_level != 0:
            self.SCINet_Tree_odd = SCINet(d_model, current_level - 1, kernel_size, dropout)
            self.SCINet_Tree_even = SCINet(d_model, current_level - 1, kernel_size, dropout)

    def forward(self, x):
        # x: [B, T, C]
        odd_flag = False
        if x.shape[1] % 2 == 1:
            odd_flag = True
            x = torch.cat((x, x[:, -1:, :]), dim=1)  # pad last timestep to make even length

        x_even_update, x_odd_update = self.working_block(x)

        if odd_flag:
            # remove the padded step from the odd branch safely
            x_odd_update = x_odd_update[:, :-1, :]

        if self.current_level == 0:
            return self.zip_up_the_pants(x_even_update, x_odd_update)
        else:
            return self.zip_up_the_pants(
                self.SCINet_Tree_even(x_even_update),
                self.SCINet_Tree_odd(x_odd_update),
            )

    @staticmethod
    def zip_up_the_pants(even, odd):
        """
        Interleave even/odd time steps back to the original temporal order.
        even, odd: [B, Te, C], [B, To, C]
        returns: [B, T, C]
        """
        even = even.permute(1, 0, 2)  # [Te, B, C]
        odd = odd.permute(1, 0, 2)    # [To, B, C]
        even_len, odd_len = even.shape[0], odd.shape[0]
        min_len = min(even_len, odd_len)

        zipped = []
        for i in range(min_len):
            zipped.append(even[i].unsqueeze(0))
            zipped.append(odd[i].unsqueeze(0))
        if even_len > odd_len:
            zipped.append(even[-1].unsqueeze(0))

        return torch.cat(zipped, dim=0).permute(1, 0, 2)  # [B, T, C]


class Model(nn.Module):
    """
    Wrapper model:
      - normalization
      - positional encoding (added to inputs)
      - 1 or 2 SCINet stacks
      - time-length projection via Conv1d (seq_len -> pred_len)
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.num_stacks = configs.d_layers  # number of SCINet stacks
        d_model = configs.enc_in           # number of features/channels

        if self.num_stacks == 1:
            self.sci_net_1 = SCINet(d_model, dropout=configs.dropout)
            self.projection_1 = nn.Conv1d(self.seq_len, self.pred_len, kernel_size=1, stride=1, bias=False)
        else:
            self.sci_net_1 = SCINet(d_model, dropout=configs.dropout)
            self.sci_net_2 = SCINet(d_model, dropout=configs.dropout)
            self.projection_1 = nn.Conv1d(self.seq_len, self.pred_len, kernel_size=1, stride=1, bias=False)
            self.projection_2 = nn.Conv1d(self.seq_len, self.pred_len, kernel_size=1, stride=1, bias=False)

        # ----- Positional encoding setup -----
        self.pe_hidden_size = d_model
        if self.pe_hidden_size % 2 == 1:
            self.pe_hidden_size += 1  # make it even

        num_timescales = self.pe_hidden_size // 2
        max_timescale = 10_000.0
        min_timescale = 1.0
        # log timescale increment
        log_timescale_increment = math.log(max_timescale / min_timescale) / max(num_timescales - 1, 1)
        inv_timescales = min_timescale * torch.exp(
            torch.arange(num_timescales, dtype=torch.float32) * (-log_timescale_increment)
        )
        # buffer lives on module; will be moved to device with .to(...)
        self.register_buffer("inv_timescales", inv_timescales, persistent=False)

    def get_position_encoding(self, x):
        """
        x: [B, T, C]
        returns pe: [1, T, pe_hidden_size] (broadcastable to x)
        """
        max_length = x.size(1)
        position = torch.arange(max_length, dtype=torch.float32, device=x.device)  # [T]
        scaled_time = position.unsqueeze(1) * self.inv_timescales.to(x.device).unsqueeze(0)  # [T, num_timescales]
        signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)          # [T, pe_hidden_size or pe_hidden_size-1]

        # If pe_hidden_size is odd in original enc_in, we padded to even; ensure final width matches
        extra = self.pe_hidden_size - signal.size(1)
        if extra > 0:
            signal = F.pad(signal, (0, extra))  # pad columns, not rows

        signal = signal.view(1, max_length, self.pe_hidden_size)  # [1, T, pe_hidden_size]
        return signal

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name in ("long_term_forecast", "short_term_forecast"):
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return None

    def forecast(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        """
        x_enc: [B, seq_len, C]
        returns: [B, pred_len, C]
        """
        # ----- normalize over time dimension -----
        means = x_enc.mean(dim=1, keepdim=True).detach()  # [B, 1, C]
        x = x_enc - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)  # [B, 1, C]
        x = x / stdev

        # ----- add positional encoding -----
        pe = self.get_position_encoding(x)  # [1, seq_len, pe_hidden_size]
        if pe.shape[2] > x.shape[2]:
            x = x + pe[:, :, : x.shape[2]]
        else:
            x = x + pe

        # ----- SCINet stack(s) -----
        y = self.sci_net_1(x)                      # [B, seq_len, C]
        y = self.projection_1(y)                   # Conv1d over channel=seq_len -> [B, pred_len, C]

        if self.num_stacks == 2:
            y = self.sci_net_2(y)                  # [B, pred_len, C]
            y = self.projection_2(y)               # [B, pred_len, C]

        # ----- de-normalize -----
        y = y * stdev[:, 0:1, :].repeat(1, self.pred_len, 1)
        y = y + means[:, 0:1, :].repeat(1, self.pred_len, 1)

        return y
