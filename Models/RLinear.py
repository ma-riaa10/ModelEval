import torch
import torch.nn as nn
from layers.StandardNorm import myNormalize


class RLinear(nn.Module):
    def __init__(self, configs, num_previous_layers=0):
        super(RLinear, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.fc = nn.Linear(self.seq_len, self.pred_len)
        if num_previous_layers > 0:
            self.project = nn.Linear(num_previous_layers + 1, 1)
        self.instance_norm = myNormalize(configs.enc_in, affine=True)


    def forward(self, x_enc, previous_layer_results=None, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x_enc = self.instance_norm(x_enc, mode='norm')
        x_out = self.fc(x_enc.permute(0, 2, 1)).permute(0, 2, 1)
        x_out = x_out[:, -self.pred_len:, -1:]
        if previous_layer_results is not None:
            x_out = torch.concat([previous_layer_results, x_out], dim=-1)
            x_out = self.project(x_out)
        x_out = self.instance_norm(x_out, mode='denorm')
        return x_out

