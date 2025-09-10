import torch
import torch.nn as nn

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Linear(nn.Module):
    def __init__(self, configs):
        super(Linear, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.fc = nn.Linear(self.seq_len, self.pred_len, device=device)

    def forward(self, x_enc):
        # x_enc: [batch, seq_len, features]
        # Take the first feature (Dengue_fever_rates) or sum/mean if multiple
        x = x_enc[:, :, 0]  # shape: [batch, seq_len]
        x_out = self.fc(x)  # shape: [batch, pred_len]
        return x_out

