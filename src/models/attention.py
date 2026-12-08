import math
import torch
import torch.nn as nn

class ECA(nn.Module):
    """ Efficient Channel Attention via 1D Conv (replaces heavy SE Blocks).""" 
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        #Dynamically calculate kernal size based on channel depth
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # bxcxhxw -> bxcx1x1 -> bx1xc
        y = self.avg_pool(x).squeeze(-1).transpose(-1,-2)
        y = self.conv(y).transpose(-1,-2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SpatialAttention(nn.Module):
    """Highlights Spatial Tumor Boundaries"""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(x_cat))