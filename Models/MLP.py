# MLP.py
import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, configs):
        super(MLP, self).__init__()
        self.name = 'MLP'
        self.input_size = configs.enc_in  # Number of features
        self.hidden_size = configs.d_model
        self.dropout = configs.dropout

        # Simplified MLP architecture
        self.net = nn.Sequential(
            nn.Linear(self.input_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_size // 2, 1)  # Single output
        )

    def forward(self, x, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        # x shape: [batch, seq_len, features]
        # We'll use only the last time step's features
        if x.shape[1] > 1:  # If sequence length > 1
            x = x[:, -1:, :]  # Take last time step
        x = x.squeeze(1)  # [batch, features]
        return self.net(x).unsqueeze(1)  # [batch, 1, 1]