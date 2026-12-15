"""Unit tests for src/models/repvit_unet.py (HyperEdgeLMAUNet).

All tests use pretrained=False to avoid a network fetch -- these verify
architecture/control-flow correctness, not pretrained-weight quality.
"""
import pytest
import torch
import torch.nn as nn

from src.models.repvit_unet import HyperEdgeLMAUNet


@pytest.fixture(scope="module")
def model():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    m.eval()
    return m


def test_forward_output_shape(model):
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 256, 256)


def test_forward_output_is_raw_logits_not_probabilities(model):
    # Output should NOT already be sigmoid-squashed into [0, 1] -- the
    # documented output contract is raw logits for BCEWithLogitsLoss.
    x = torch.randn(1, 3, 256, 256) * 5  # scaled up to make out-of-[0,1] likely
    with torch.no_grad():
        out = model(x)
    assert (out < 0).any() or (out > 1).any(), (
        "output looks squashed into [0,1] -- check a sigmoid wasn't "
        "accidentally added to forward()"
    )


def test_gradient_flows_to_all_trainable_params():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    x = torch.randn(2, 3, 256, 256)
    loss = m(x).sum()
    loss.backward()
    unused = [name for name, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"parameters received no gradient: {unused}"


def test_reparameterize_is_numerically_lossless():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    m.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        before = m(x)
    m.reparameterize()
    m.eval()
    with torch.no_grad():
        after = m(x)
    max_diff = (before - after).abs().max().item()
    assert torch.allclose(before, after, atol=1e-4), f"reparameterize() changed output, max_diff={max_diff}"


def test_reparameterize_is_idempotent():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    m.eval()
    x = torch.randn(1, 3, 256, 256)
    m.reparameterize()
    with torch.no_grad():
        out_once = m(x)
    m.reparameterize()  # second call should be a safe no-op, not an error
    with torch.no_grad():
        out_twice = m(x)
    assert torch.equal(out_once, out_twice)


def test_reparameterize_without_fuse_method_raises():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    # Simulate an encoder that lacks fuse() (e.g. a future refactor that
    # reintroduces features_only=True, which strips it).
    if hasattr(m.encoder, "fuse"):
        del type(m.encoder).fuse
    with pytest.raises(AttributeError):
        m.reparameterize()


@pytest.mark.parametrize(
    "decoder_attention",
    [(True, True, False), (False, False, False), (True, True, True)],
)
def test_decoder_attention_ablation_toggle_affects_wiring(decoder_attention):
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False, decoder_attention=decoder_attention)
    stages = [m.decoder3, m.decoder2, m.decoder1]
    for stage, attn_on in zip(stages, decoder_attention):
        expected_type = nn.Identity if not attn_on else type(stage.eca)
        if attn_on:
            assert not isinstance(stage.eca, nn.Identity)
            assert not isinstance(stage.sa, nn.Identity)
        else:
            assert isinstance(stage.eca, nn.Identity)
            assert isinstance(stage.sa, nn.Identity)


def test_decoder_attention_ablation_still_produces_correct_shape():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False, decoder_attention=(False, False, False))
    m.eval()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = m(x)
    assert out.shape == (1, 1, 256, 256)


def test_encoder_stage_count_assertion_matches_actual_encoder():
    # If this ever fails, either the RepViT encoder's feature-stage count
    # changed (a different backbone/timm version) or the hardcoded decoder
    # wiring assumption (4 stages) in __init__ is stale -- the model's own
    # internal assertion should have caught this at construction time
    # already, so simply constructing it successfully is the real check.
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False)
    stage_channels = m._probe_stage_channels(in_channels=3)
    assert len(stage_channels) == 4


def test_custom_backbone_tag_is_used(monkeypatch):
    # Confirms the backbone string actually reaches timm.create_model
    # rather than being silently ignored in favor of a hardcoded default.
    import src.models.repvit_unet as arch_module

    captured = {}
    real_create_model = arch_module.timm.create_model

    def spy_create_model(name, **kwargs):
        captured["name"] = name
        return real_create_model(name, **kwargs)

    monkeypatch.setattr(arch_module.timm, "create_model", spy_create_model)
    HyperEdgeLMAUNet(in_channels=3, n_classes=1, pretrained=False, backbone="repvit_m0_9.dist_300e_in1k")
    assert captured["name"] == "repvit_m0_9.dist_300e_in1k"


def test_different_batch_sizes_and_n_classes():
    m = HyperEdgeLMAUNet(in_channels=3, n_classes=3, pretrained=False)
    m.eval()
    for batch_size in (1, 4):
        x = torch.randn(batch_size, 3, 256, 256)
        with torch.no_grad():
            out = m(x)
        assert out.shape == (batch_size, 3, 256, 256)
