# HyperEdgeLMAUNet: Explainable Lightweight Attention U-Net for Edge MRI Brain Tumor Segmentation

Official PyTorch implementation of **HyperEdgeLMAUNet**, a reparameterizable hybrid CNN–Transformer segmentation architecture designed for single-modality T1-weighted MRI brain tumor segmentation on **BRISC 2025** with **Grad-CAM++** clinical interpretability.

![Architecture Overview](assets/architecture.png)

## Key Highlights

- **Reparameterizable Edge Encoder (`repvit_m0_9`):** Exploits structural reparameterization (`model.reparameterize()`) to collapse multi-branch training blocks into single fused convolutions at deployment.
- **Full Multi-Scale Skips with Stage-Selective Attention `(1, 1, 0)`:** Preserves all three encoder–decoder skip connections for boundary localization while applying Efficient Channel Attention (ECA) and Spatial Attention exclusively to the two deeper semantic decoder stages—avoiding high-resolution memory-access overhead and preserving unfiltered low-level glioma margins.
- **Clinical Interpretability:** Built-in **Grad-CAM++** saliency mapping highlights tumor-discriminative decoder activations alongside predicted segmentation masks.

---

## BRISC 2025 Benchmark Results

Evaluated on the official **BRISC 2025** segmentation test split (860 T1 MRI slices across Glioma, Meningioma, and Pituitary tumors; Fateh et al., *Scientific Data*, 2026). Complexity (`Params`, `GFLOPs`) and model-only forward-pass latency (`256×256`, `bs=1`, FP16 with CUDA Graph replay, excluding I/O and pre/post-processing) are profiled identically on an **NVIDIA Tesla T4**.

| Architecture | Params (M) ↓ | GFLOPs ↓ | Latency (ms/img) ↓ | Weighted mIoU (%) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| LinkNet *(ResNet-34)* | 21.77 | 10.06 | 3.17 | 75.3 |
| U-Net *(ResNet-34)* | 24.44 | 15.63 | 3.64 | 75.7 |
| DeepLabV3+ *(ResNet-50)* | 26.68 | 18.28 | 3.54 | 76.3 |
| BASNet | 87.06 | — | — | 77.9 |
| SaberNet | — | — | — | **80.6** |
| **HyperEdgeLMAUNet (Ours, Fused)** | **4.99** | **2.87** | **2.55** | **79.4** *(Dice: 86.4)* |

- **Per-Class BRISC Performance:** **90.0%** Meningioma IoU, **78.74%** Macro mIoU, and **86.41%** Overall Dice.
- **Efficiency Gains:** **4.4×–5.3× fewer parameters**, **3.5×–6.4× fewer GFLOPs**, and **1.24×–1.43× faster** single-image forward latency than official ResNet-based BRISC baselines.

---

## Installation

```bash
git clone [https://github.com/malik-huzaifa/HyperEdgeLMAUNet.git](https://github.com/malik-huzaifa/HyperEdgeLMAUNet.git)
cd HyperEdgeLMAUNet
pip install -r requirements.txt
