import torch
import torch.nn as nn
from src.models.decoder import DSConv2d, DecoderBlockDS
from src.models.attention import ECA, SpatialAttention

def test_dsconv2d_shape_and_channel_change():
    x = torch.randn(2, 32, 32, 32)
    block = DSConv2d(32, 64)
    out = block(x)
    assert out.shape == (2, 64, 32, 32)

def test_dsconv2d_final_activation_toggle_allows_negatives():
    # With final_activation=False, output must be able to go negative
    # (ReLU6 is NOT applied) -- this is the property the residual-add fix
    # depends on. If this ever regresses, the residual math silently breaks.
    torch.manual_seed(0)
    x = torch.randn(4, 16, 32, 32) * 5  # scaled up to make negatives likely post-BN
    block_linear = DSConv2d(16, 16, final_activation=False)
    block_relu = DSConv2d(16, 16, final_activation=True)
    block_relu.load_state_dict(block_linear.state_dict())

    out_linear = block_linear(x)
    out_relu = block_relu(x)

    assert (out_linear < 0).any(), "final_activation=False should allow negative outputs"
    assert (out_relu >= 0).all(), "final_activation=True must clip to non-negative"

def test_decoder_block_shapes():
    x = torch.randn(2, 128, 16, 16)
    skip = torch.randn(2, 64, 32, 32)
    block = DecoderBlockDS(in_channels=128, skip_channels=64, out_channels=64)
    out = block(x, skip)
    assert out.shape == (2, 64, 32, 32)

def test_decoder_block_handles_odd_skip_size():
    # Regression test for off-by-one mismatches between upsampled x and skip
    x = torch.randn(2, 128, 15, 15)
    skip = torch.randn(2, 64, 31, 31)
    block = DecoderBlockDS(in_channels=128, skip_channels=64, out_channels=64)
    out = block(x, skip)
    assert out.shape == (2, 64, 31, 31)

def test_decoder_block_attention_toggle():
    block_off = DecoderBlockDS(in_channels=128, skip_channels=64, out_channels=64, use_attention=False)
    # use_attention=False must:
    #   1. swap eca/sa for nn.Identity (flag actually wired, not ignored)
    #   2. still run forward end-to-end with the right output shape
    # nn.Identity passes the tensor through unchanged, so shape alone proves it.
    assert isinstance(block_off.eca, nn.Identity)
    assert isinstance(block_off.sa, nn.Identity)
    x = torch.randn(2, 128, 16, 16)
    skip = torch.randn(2, 64, 32, 32)
    out = block_off(x, skip)
    
    assert out.shape == (2, 64, 32, 32)
    # use_attention=True -> real attention modules are actually wired in
    block_on = DecoderBlockDS(in_channels=128, skip_channels=64, out_channels=64, use_attention=True)
    assert isinstance(block_on.eca, ECA)
    assert isinstance(block_on.sa, SpatialAttention) 

def test_decoder_block_gradient_flows_to_all_params():
    # Catches a dead/disconnected submodule (e.g. an attention branch
    # accidentally bypassed in forward()) -- every param should get a grad.  
    block = DecoderBlockDS(in_channels=32, skip_channels=16, out_channels=16, use_attention=True)
    x = torch.randn(1, 32, 8, 8, requires_grad=True)
    skip = torch.randn(1, 16, 16, 16)
    out = block(x, skip)
    out.sum().backward()
    for name, p in block.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"  