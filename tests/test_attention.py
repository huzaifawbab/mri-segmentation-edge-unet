import torch
from src.models.attention import ECA, SpatialAttention

def test_eca_preserves_shape():
    x = torch.randn(2, 64, 28, 28)
    out = ECA(channels=64)(x) # eca = ECA(channels=64) -> out = eca(x)
    assert out.shape == x.shape

def test_spatial_attention_preserves_shape():
    x = torch.randn(2, 64, 28, 28)
    out = SpatialAttention()(x)
    assert out.shape == x.shape 

def test_eca_kernel_size_is_odd_across_channel_range():
    # The adaptive kernel formula must never produce an even kernel size --
    # Conv1d would still run with an even kernel, but "same" padding
    # (k-1)//2 would silently shift the output by half a position instead
    # of raising an error, which is a much harder bug to catch later.
    # Range limited to channel widths this decoder actually uses (32/64/128/256).
    for channels in [32, 64, 128, 256]:
        eca = ECA(channels=channels)
        k = eca.conv.kernel_size[0]
        assert k % 2 == 1, f"kernel size {k} is even for channels={channels}"

def test_eca_gate_varies_across_channels():
    # Guards against a degenerate gate that's uniform across channels (e.g.
    # stuck at a constant like 0.5 or 1.0 for every channel) -- that would
    # make ECA equivalent to one global scalar multiply, not real per-channel
    # attention. Checking output != input is NOT sufficient for this: a
    # uniform gate of 0.5 still makes output differ from input while still
    # being degenerate, so the gate itself must be inspected directly.
    torch.manual_seed(0)
    x = torch.randn(2, 64, 16, 16)
    eca = ECA(channels=64)

    # Replicate forward()'s pre-multiply steps to inspect the gate directly
    #y = eca.avg_pool(x).squeeze(-1).transpose(-1,-2)
    #y = eca.conv(y).transpose(-1,-2).unsqueeze(-1)
    #gate = eca.sigmoid(y)  # shape (B, C, 1, 1)
    # Capture the real gate via a forward hook on eca.sigmoid, instead of
    # retyping forward()'s pre-multiply steps -- this stays correct even if
    # ECA's internals (pooling/reshape order) change later, since it reads
    # whatever the module actually computes rather than a duplicated copy.
    captured = {}
    handle = eca.sigmoid.register_forward_hook(lambda m, i, o : captured.update(gate=o))
    try:
        eca(x)
    finally:
        handle.remove()
    gate = captured['gate'] # shape (B, C, 1, 1)

    channel_std = gate.std(dim=1).mean().item()
    assert channel_std > 1e-4, f"ECA gate is uniform across channels (std={channel_std})"


def test_spatial_attention_gate_varies_across_positions():
    # Same logic as the ECA gate-variance test, along the spatial axis
    # instead of the channel axis: a gate uniform across H,W (stuck at one
    # constant everywhere) is degenerate -- no real spatial selectivity --
    # even though output != input would still hold for any non-1.0 constant.
    torch.manual_seed(0)
    x = torch.randn(2, 64, 16, 16)
    sa = SpatialAttention()
    # Replicate forward()'s pre-multiply steps to inspect the gate directly
    #avg_out = torch.mean(x, dim=1, keepdim=True)
    #max_out,_ = torch.max(x, dim=1, keepdim=True)
    #x_cat =
    # Capture the real gate via a forward hook on sa.sigmoid, instead of
    # retyping forward()'s pre-multiply steps -- same reasoning as the ECA
    # test above: stays correct even if SpatialAttention's internals change. 
    captured = {}
    handle = sa.sigmoid.register_forward_hook(lambda m, i, o : captured.update(gate=o))
    try:
        sa(x)
    finally:
        handle.remove()
    gate = captured['gate']

    spatial_std = gate.std(dim=(2,3)).mean().item()
    assert spatial_std > 1e-4, f"SpatialAttention gate is uniform across positions (std={spatial_std})"


def test_eca_gradient_flows_to_all_params():
    eca = ECA(channels=32)
    x = torch.randn(1, 32, 8, 8, requires_grad=True)
    out = eca(x)
    out.sum().backward()
    for name, p in eca.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"

def test_spatial_attention_gradient_flows_to_all_params():
    sa = SpatialAttention()
    x = torch.randn(1, 32, 8, 8, requires_grad=True)
    out = sa(x)
    out.sum().backward()
    for name, p in sa.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"

    