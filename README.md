# HyperEdgeLMAUNet: Explainable Lightweight Attention U-Net for Edge MRI Brain Tumor Segmentation

Official PyTorch implementation of **HyperEdgeLMAUNet**, a structurally reparameterizable ViT-inspired lightweight attention U-Net for T1-weighted MRI brain tumor segmentation on **BRISC 2025** with **Grad-CAM++** visual interpretability.

![Grad-CAM++ Qualitative Predictions](assets/figures/qualitative_gradcam_grid.png)

## Architecture Highlights

![HyperEdgeLMAUNet Architecture](assets/figures/architecture.jpeg)

- **Reparameterizable Edge Encoder (`repvit_m0_9`):** Uses a stride-4 stem (`64² → 32² → 16² → 8²` feature pyramid for `256×256` inputs) and collapses multi-branch depthwise token mixers (`3×3 DW Conv + 1×1 DW Conv + Identity`) while folding BatchNorm layers into single fused convolutions at inference via `model.reparameterize()`, retaining lightweight Squeeze-and-Excitation (`SE`) blocks in alternating layers.
- **Full Multi-Scale Skips with Stage-Selective Attention `(1, 1, 0)`:** Preserves all three encoder–decoder skip concatenations (`64²×48`, `32²×96`, `16²×192`) for boundary localization while enabling `ECA + Spatial Attention` exclusively in the two deeper semantic decoder stages (Stages 3 and 2)—avoiding high-resolution memory-access overhead in the shallowest stage (Stage 1).
- **Lightweight Bilinear Decoder & Interpretability:** Combines `2×` bilinear upsampling and depthwise-separable residual blocks (`DecoderBlockDS`, outputting `256 → 128 → 64` channels), followed by a `4×` bilinear upsample and `DSConv2d (32) → 1×1 Conv` segmentation head, paired with `SegmentationGradCAMPlusPlus` to generate tumor-discriminative saliency overlays alongside predicted masks.

---

## BRISC 2025 Benchmark Results

Evaluated on the official **BRISC 2025** segmentation test split (860 T1 MRI slices across Glioma, Meningioma, and Pituitary tumors; Fateh et al., *Scientific Data*, 2026). Complexity (`Params`, `GFLOPs`) and single-image forward latency (`256×256`, `bs=1`, FP16 + CUDA Graph replay, excluding I/O and pre/post-processing) are profiled identically on an **NVIDIA Tesla T4** in `notebooks/`.

| Architecture | Params (M) ↓ | GFLOPs ↓ | Latency (ms/img) ↓ | Weighted mIoU (%) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| LinkNet *(ResNet-34)* | 21.77 | 10.06 | 3.17 | 75.3 |
| U-Net *(ResNet-34)* | 24.44 | 15.63 | 3.64 | 75.7 |
| DeepLabV3+ *(ResNet-50)* | 26.68 | 18.28 | 3.54 | 76.3 |
| BASNet | 87.06† | — | — | 77.9 |
| SaberNet | — | — | — | **80.6** |
| **HyperEdgeLMAUNet (Ours, Fused)** | **4.99** | **2.87** | **2.55** | **79.4** *(Dice: 86.41%)* |

*Note: Baseline Weighted mIoU values are reported from Fateh et al. (2026). ResNet-based baselines were re-profiled identically on Tesla T4; †BASNet's parameter count is taken from the published reference, and T4 GFLOPs/latency were not profiled for BASNet or SaberNet.*

- **BRISC Test Breakdown:** **86.41%** Overall Dice, **78.74%** Macro mIoU, **79.4%** Weighted mIoU, and `106.9 MB` peak GPU memory (`bs=1`, `256×256`, FP16).
- **Stage-Selective Attention Ablation:** Enabling `(1, 1, 0)` decoder attention improves test Dice over the `(0, 0, 0)` no-attention baseline (**86.41%** vs. **85.91%**) without adding shallow-stage memory overhead.
- **Edge Efficiency:** **4.4×–5.3× fewer parameters**, **3.5×–6.4× lower GFLOPs**, and **1.24×–1.43× faster** T4 inference than official ResNet-based BRISC baselines, with **+3.1 to +4.1 pp** higher Weighted mIoU.

![Training & Validation Learning Curves](assets/figures/learning_curves.png)

---

## Repository Layout

```text
mri-segmentation-edge-unet/
├── assets/figures/           # Architecture diagram, learning curves & Grad-CAM++ overlays
├── notebooks/                # Colab training & T4 FP16 CUDA Graph benchmark notebook
├── results/                  # Logged configs, histories & test metrics (1,1,0 vs 0,0,0)
├── src/
│   ├── data/                 # BRISC 2025 dataset & dataloader
│   ├── models/               # HyperEdgeLMAUNet, attention blocks & decoder
│   └── training/             # train.py, evaluate.py, losses.py, visualize.py
└── tests/                    # Unit tests for shapes, losses, attention & fusion
```

---

## Setup

*Tested with Python 3.10+ and PyTorch 2.x on CUDA 12.x.*

```bash
git clone https://github.com/huzaifawbab/mri-segmentation-edge-unet.git
cd mri-segmentation-edge-unet
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download **BRISC 2025** from [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025) or [Figshare](https://doi.org/10.6084/m9.figshare.30533120) and place `segmentation_task/` under `data/raw/brisc2025/`.

---

## Usage

```bash
# Run unit tests
pytest -q

# Train HyperEdgeLMAUNet with stage-selective (1, 1, 0) decoder attention
python -m src.training.train \
  --data-dir data/raw/brisc2025/segmentation_task \
  --output-dir runs/repvit_attn_110 \
  --decoder-attention 1,1,0

# Evaluate test metrics and eager-mode latency
# (For the 2.55 ms FP16 + CUDA Graph benchmark, run the profiling cells in notebooks/)
python -m src.training.evaluate \
  --checkpoint runs/repvit_attn_110/best_model.pt \
  --data-dir data/raw/brisc2025/segmentation_task \
  --split test \
  --amp-dtype fp16

# Generate learning curves and Grad-CAM++ overlays
python -m src.training.visualize \
  --output-dir assets/figures \
  --history results/repvit_attn_110/history.json \
  --compare-history results/repvit_attn_000/history.json \
  --checkpoint runs/repvit_attn_110/best_model.pt \
  --data-dir data/raw/brisc2025/segmentation_task \
  --metrics-csv results/repvit_attn_110/per_sample_metrics.csv
```

> **Pretrained Weights:** Download the fused deployment checkpoint (`fused_model.pt`) from the [GitHub Releases](https://github.com/huzaifawbab/mri-segmentation-edge-unet/releases) page. Because `fused_model.pt` stores post-reparameterization weights, instantiate `HyperEdgeLMAUNet` with `decoder_attention=(True, True, False)` and call `model.reparameterize()` before loading its state dict in PyTorch.

---

## Citation

If you use this codebase or architecture, please cite this repository and the BRISC 2025 dataset:

```bibtex
@software{saeed2026hyperedgelmaunet,
  author  = {Saeed, Malik Huzaifa},
  title   = {HyperEdgeLMAUNet: Explainable Lightweight Attention U-Net for Edge MRI Brain Tumor Segmentation},
  year    = {2026},
  url     = {https://github.com/huzaifawbab/mri-segmentation-edge-unet}
}

@article{fateh2026brisc,
  author  = {Fateh, Amirreza and Rezvani, Yasin and Moayedi, Sara and Rezvani, Sadjad and Fateh, Fatemeh and Fateh, Mansoor and Abolghasemi, Vahid},
  title   = {BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification},
  journal = {Scientific Data},
  volume  = {13},
  number  = {1},
  pages   = {361},
  year    = {2026},
  doi     = {10.1038/s41597-026-06753-y}
}
```

---

## License

See the [LICENSE](LICENSE) file for details.