"""Edge-efficient U-Net for MRI tumor segmentation (BRISC 2025).

Encoder: RepViT-M0.9, a reparameterizable ConvNet-ViT hybrid. Chosen over
MobileOne after direct comparison: RepViT outperforms MobileOne at matched
latency on both ImageNet classification and downstream dense-prediction
tasks (segmentation/detection), per the RepViT paper's own head-to-head
tables (Wang et al., "RepViT: Revisiting Mobile CNN From ViT Perspective").

Decoder: depthwise-separable convs with stage-selective ECA (channel) and
CBAM-style spatial attention, budgeted toward the deepest (lowest-resolution,
cheapest-to-attend) decoder stages only.
"""

import logging
from typing import List, Tuple

import torch
import torch.nn as nn 
import torch.nn.functional as F 
import timm

from src.models.decoder import DSConv2d, DecoderBlockDS

logger = logging.getLogger(__name__)

_EXPECTED_ENCODER_STAGES = 4 #RepViT exposes 4 stage reduction (4/8/16/32)
                             #as verified in timm, contrary to mObileOne's 5 stage reduction
                    
class HyperEdgeLMAUNet(nn.Module):
    """Lightweight, edge-targeted U-Net for binary MRI tumor segmentation.

    Args:
        in_channels: Number of input image channels (3 for rgb-converted MRI 
            slices, as produced by BRISCDataset)
        n_classes: Number of output segmentation classes. 1 for  binary 
            tumor/background segmentation with BCE=style loss.
        backbone: Full timm model name including the exact pretrained weights tag
            (e.g., "repvit_m0_9.dist_450e_in1k"). Using just the short name
            ("repvit_m0_9") lets timm auto-pick default weights, which can
            change in future updates. Pinning the full tag ensures reproducible results.
        pretrained: Whether to initialize the RepViT encoder with ImageNet pretrained 
            weights. Should be True for actual training; tests that only check shapes/
            control-flow should use False to avoid a network Fetch.
            decoder_attention: Per Stage (Deepest -> shallowest) toggle for ECA + spatial
                attention in each decoder block, exposed here (rather than hardcoded) so 
                the attention-redundancy ablation against RepViT's internal SE blocks can
                be run without editing model code -- Just Pass a different tuple.
    """
    
    def __init__(
        self,
        in_channels : int = 3,
        n_classes: int = 1,
        backbone: str = "repvit_m0_9.dist_450e_in1k",
        pretrained: bool = True,
        decoder_attention: Tuple[bool, bool, bool] = (True, True, False),
    ):
        super().__init__()
        self.in_channels =in_channels
        self.n_classes = n_classes
        self._reparameterized = False

        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0
        )

        stage_channels = self._probe_stage_channels(in_channels)
        assert len(stage_channels) == _EXPECTED_ENCODER_STAGES, (
            f"Expected {_EXPECTED_ENCODER_STAGES} feature stages from the "
            f"RepViT encoder, got {len(stage_channels)} : {stage_channels} "
            "A timm/model-name change may have altered the stage count "
            "decoder worong below assumes exactly 4 stages and will "
            "misindex skip connections, if this assertion ever fires"
        )
    
        c = stage_channels
        attn3, attn2, attn1 = decoder_attention
        # Decoder: The 4 encoder stages provide 1 bottleneck and 3 skip connections,
        # so we use 3 decoder blocks. Which blocks use attention is passed in via
        # `decoder_attention` (instead of being hardcoded) so we can easily test
        # different attention setups (e.g., checking if decoder ECA is redundant
        # alongside encoder SE) without editing this file.
        self.decoder3 = DecoderBlockDS(c[3], c[2], 256, use_attention=attn3)
        self.decoder2 = DecoderBlockDS(256, c[1], 128, use_attention=attn2)
        self.decoder1 = DecoderBlockDS(128, c[0], 64, use_attention=attn1)
        # Head: Uses DSConv2d instead of a standard 3x3 Conv2d because this layer
        # runs at full image resolution (after upsampling), where large H*W makes
        # standard 3x3 convolutions very expensive. At 256x256, a standard Conv2d(64, 32)
        # takes ~1.21 GMACs (more than the entire RepViT encoder at ~1.11 GMACs), whereas
        # DSConv2d takes only ~0.20 GMACs (~6x cheaper).
        self.head = nn.Sequential(
            DSConv2d(64, 32),
            nn.Conv2d(32, n_classes, kernel_size=1),
        )
    
    def _probe_stage_channels(self, in_channels: int) -> List[int]:
        """Passes a single fake image through the encoder to automatically detect
        the output channel sizes at each stage, avoiding hardcoded decoder widths.
        Temporarily switches to eval() mode during this check so the encoder's
        BatchNorm layers don't overwrite their pre-trained statistics with random
        noise before real training even begins.
        """
        was_training = self.encoder.training
        self.encoder.eval()
        try:
            with torch.no_grad():
                dummy = torch.randn(1, in_channels, 256, 256)
                features = self.encoder.forward_intermediates(dummy, intermediates_only=True)
                return [f.shape[1] for f in features]
        finally:
            self.encoder.train(was_training)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw, unnormalized scores (logits) of shape (B, n_classes, H, W).
        
        Note: No sigmoid/softmax is applied here. Use a logits-compatible loss
        (like BCEWithLogitsLoss) during training, and apply sigmoid/softmax
        yourself before computing metrics or predictions.
        """
        input_shape = x.shape[2:]

        features = self.encoder.forward_intermediates(x, intermediates_only=True)
        bottleneck = features[-1]
        skip = features[:-1][::-1]

        x = self.decoder3(bottleneck, skip[0])
        x = self.decoder2(x, skip[1])
        x = self.decoder1(x, skip[2])

        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
        x = self.head(x)
        return x
    
    def reparameterize(self) -> None:
        """Merges RepViT's multi-branch training blocks into single-branch convolutions
            for faster inference using the encoder's built-in `fuse()` method.

            - Exact math (no accuracy loss): Because Conv + BatchNorm are linear operations,
            parallel branches can be combined into one equivalent Conv layer without changing
            the model's predictions (verified within ~1e-6 floating-point precision).
            - Mode-independent: Works identically whether called in train() or eval() mode.
            - Safe to repeat (idempotent): Calling this more than once safely does nothing
            and logs a message instead of crashing.

            Raises:
                AttributeError: If the encoder lacks a `fuse()` method (for example, if loaded
                    with `features_only=True`, which hides `fuse()`).
        """


        if self._reparameterized:
            logger.warning("Model is already reparameterized; skipping fuse().")
            return
        if not hasattr(self.encoder, "fuse"):
            raise AttributeError(
                "Encoder is missing a `.fuse()` method. If `features_only=True` was used when "
                "creating the timm model, its wrapper hides `.fuse()`—load the standard model "
                "without `features_only=True` and extract stages with `forward_intermediates()` instead."

            )
        self.encoder.fuse()
        self._reparameterized = True
        logger.info("Encoder structurally re-parameterized for edge inference (fuse())")



