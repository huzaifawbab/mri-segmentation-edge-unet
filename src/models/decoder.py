import torch
import torch.nn as nn 
import torch.nn.functional as F 
from src.models.attention import ECA, SpatialAttention 

class DSConv2d(nn.Module):
    """Depthwise Seperable Convolution for Edge Efficiency"""
    def __init__(self, in_channels, out_channels, final_activation=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)
        # When False, the block stays linear after the final BN (no ReLU6) —
        # required when this block's output feeds directly into a residual
        # add, so the add isn't summing two already-clipped [0,6] tensors
        self.final_activation = final_activation
    
    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.bn2(self.pointwise(x))
        if self.final_activation:
            x = self.relu(x)
        return x

class DecoderBlockDS(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_attention=True):
        super().__init__()
        total_in = in_channels + skip_channels

        self.conv1 = DSConv2d(total_in, out_channels)
        # Linear output (no ReLU6) — residual add happens before activation,
        # ResNet/MobileNetV2-style, not after        
        self.conv2 = DSConv2d(out_channels, out_channels, final_activation=False)
        self.post_residual_relu = nn.ReLU6(inplace=True)
        self.eca = ECA(out_channels) if use_attention else nn.Identity()
        self.sa = SpatialAttention() if use_attention else nn.Identity()
    
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)

        x = self.conv1(x)
        x = self.post_residual_relu(x + self.conv2(x))

        x = self.eca(x)
        x = self.sa(x)

        return x



