import torch.nn as nn
from layers.StandardNorm import myNormalize


class LSTM(nn.Module):
    def __init__(self, configs):
        super(LSTM, self).__init__()
        self.name = 'LSTM'
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.e_layers = configs.e_layers
        self.hidden_size = configs.d_model
        self.dropout = configs.dropout if configs.e_layers > 1 else 0.0
        self.enc_in = configs.enc_in   # number of features

        self.base_model = nn.LSTM(
            input_size=self.enc_in,
            hidden_size=self.hidden_size,
            num_layers=self.e_layers,
            dropout=self.dropout,
            batch_first=True
        )
        self.project = nn.Linear(self.hidden_size, self.pred_len)
        self.instance_norm = myNormalize(configs.enc_in, affine=True)

    def forward(self, x_enc, *args, **kwargs):
        # Normalize across features
        x_enc = self.instance_norm(x_enc, mode='norm')   # [batch, seq_len, features]

        # Pass through LSTM
        x_out, _ = self.base_model(x_enc)                # [batch, seq_len, hidden_size]

        # Take last timestep
        last_hidden = x_out[:, -1, :]                    # [batch, hidden_size]

        # Project to prediction
        out = self.project(last_hidden)                  # [batch, pred_len]

        return out
