# Conditional GANs for Chest X-Ray Synthesis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andresespinoza-inf/cgan-chest-xray-synthesis/blob/main/notebooks/cgan_chest_xray_synthesis.ipynb)

🌐 **Language:** **English** | [Español](README.es.md)

**From mode collapse to recovered diversity, privacy/memorization auditing, and downstream classifier utility under low-data regimes.**

> ⚠️ **Disclaimer:** This is an academic and experimental research project. Synthetic chest radiographs have **no clinical validity** and must not be used for medical diagnosis.

---

## Overview & Motivation

Medical imaging datasets are typically small, expensive to annotate, and restricted by patient privacy. Conditional Generative Adversarial Networks (cGANs) are often proposed to synthesize labeled training examples, yet training GANs on only a few hundred images frequently leads to **mode collapse** or **training-set memorization**—and visually diverse samples do not automatically improve downstream classifiers.

This project investigates three concrete questions on **800 chest X-rays** (Normal vs. Tuberculosis/Abnormal, `64×64` grayscale, combining the Montgomery and Shenzhen datasets):

1. **Failure diagnosis & mitigation:** How does mode collapse manifest in a small-data cGAN, and what cumulative architectural/loss defenses fix it?
2. **Quality & memorization:** Are the recovered synthetic radiographs diverse, close to the real distribution (FID), and free from training-set copying?
3. **Downstream utility:** Does augmenting a CNN classifier with synthetic X-rays improve performance on an independent real test set—both with **100% (`N = 640`)** and **25% (`N = 160`)** of the real training data?

---

## Key Visual Result: Fixing Mode Collapse

The baseline cDCGAN (**A**) collapsed to essentially a single template per class despite stable-looking loss curves. Adding **Minibatch Standard Deviation (B)**, **Mode-Seeking Loss (C)**, and **Nearest-Neighbor Upsampling + 3×3 Conv (D)** recovered visual diversity and reduced checkerboard artifacts:

![Comparison of generated samples across cGAN ablation variants A through D](assets/03_variant_comparison.png)

---

## Methodology & Experimental Rigor

- **Leakage-free splitting:** 80/20 train/test split (`640` / `160` images) **stratified jointly by class and hospital source** (Montgomery vs. Shenzhen). The real test set is strictly held out for final evaluation.
- **Model selection without test peeking:** The best GAN variant (**D**) is selected via `FID vs. train`, never using test metrics.
- **Strict low-data regime (25%):** When evaluating the 25% scenario (`160` real training images), the cGAN is **retrained from scratch using only that 25% subset** so no information leaks from the excluded 75%.
- **Statistical uncertainty:** Every downstream classifier experiment uses the exact same 4-block CNN architecture across **5 random seeds** (`mean ± std`), evaluated alongside the test-set standard error (`±0.032` for `N = 160`).

---

## Results

### 1. Ablation Study: Diversity & FID (100% Training Data)

*Real-data reference: pixel-wise diversity `0.390` (Normal) / `0.350` (Abnormal); real train vs. real test FID = `37.9`.*

| Variant | Cumulative Defenses | Diversity (Normal) | Diversity (Abnormal) | FID vs. Train ↓ | FID vs. Test ↓ |
|---|---|---:|---:|---:|---:|
| **A** | Baseline cDCGAN (Spectral Norm + Label Smoothing + DiffAug) | `0.009` | `0.009` | `333.6` | `334.1` |
| **B** | A + Minibatch StdDev in Discriminator | `0.315` | `0.304` | `245.5` | `256.3` |
| **C** | B + Mode-Seeking Loss in Generator (`λ = 0.5`) | `0.384` | `0.354` | `134.9` | `155.5` |
| **D** | C + Upsample + 3×3 Conv (replaces ConvTranspose) | **`0.423`** | **`0.339`** | **`88.6`** | **`107.1`** |

<details>
<summary>View diversity chart and GAN loss curves</summary>

![Diversity across variants](assets/04_variant_diversity.png)
![Training loss curves across variants](assets/02_loss_curves.png)

</details>

### 2. Memorization / Data-Copying Audit (Inception Feature Space)

To test whether the generator memorizes training radiographs, we compute Euclidean nearest-neighbor distances from synthetic images to the training set in 2048-d Inception space and compare them against unseen real test images:

| Data Regime | Variant | Mean NN Dist. (Synthetic) | Mean NN Dist. (Real Test Ref.) | Synthetic `< 5th pct` of Test |
|---|---|---:|---:|---:|
| 100% Real | A (Baseline) | `15.87` | `9.20` | `0.0%` |
| 100% Real | B (+ Minibatch Std) | `15.31` | `9.20` | `0.0%` |
| 100% Real | C (+ Mode Seeking) | `13.26` | `9.20` | `0.0%` |
| 100% Real | D (+ Upsample) | `11.88` | `9.20` | `0.0%` |
| 25% Real | A (Baseline) | `16.67` | `9.86` | `0.0%` |
| 25% Real | D (+ Upsample) | `14.12` | `9.86` | `0.0%` |

No evidence of direct training-set copying was found (all synthetic images remained further from training samples than unseen real test images), though larger distances also reflect remaining visual artifacts and lower fidelity.

<details>
<summary>View closest synthetic–real nearest-neighbor pairs (Variant D)</summary>

![Closest synthetic-real nearest neighbor pairs](assets/05_nearest_neighbor_pairs.png)

</details>

### 3. Downstream Classifier Utility (Real Test Macro F1, 5 Seeds)

*Note: For `N = 160` test images at ~0.80 accuracy, the standard error is `±0.032`; smaller differences are within sampling noise.*

| Configuration | 100% Real — Variant A | 100% Real — Variant D | 25% Real — Variant A | 25% Real — Variant D |
|---|---|---|---|---|
| **Real only (Baseline)** | `0.801 ± 0.019` | `0.801 ± 0.019` | `0.754 ± 0.017` | `0.754 ± 0.017` |
| Real + `0.5×` synthetic | `0.796 ± 0.013` (`-0.006`) | `0.779 ± 0.008` (`-0.023`) | `0.736 ± 0.018` (`-0.018`) | `0.767 ± 0.013` (`+0.013`) |
| Real + `1.0×` synthetic | `0.772 ± 0.056` (`-0.029`) | `0.770 ± 0.047` (`-0.032`) | `0.749 ± 0.014` (`-0.005`) | `0.754 ± 0.014` (`+0.001`) |
| Real + `2.0×` synthetic | `0.779 ± 0.035` (`-0.022`) | `0.771 ± 0.020` (`-0.030`) | `0.743 ± 0.013` (`-0.011`) | `0.769 ± 0.009` (`+0.015`) |
| **Synthetic only (TSTR)** | `0.585 ± 0.014` (`-0.217`) | `0.653 ± 0.023` (`-0.149`) | `0.418 ± 0.063` (`-0.336`) | **`0.683 ± 0.017`** (`-0.070`) |

![Classifier utility with 25% real data](assets/08_utility_25pct.png)

<details>
<summary>View 100% real data utility chart and 25% regime generated samples</summary>

![Classifier utility with 100% real data](assets/06_utility_100pct.png)
![Generated samples trained on 25% real data](assets/07_variant_comparison_25pct.png)

</details>

---

## Key Takeaways

1. **Adversarial losses hide mode collapse:** Variant A's loss curves looked well-behaved while diversity collapsed to `0.009`. Explicitly monitoring sample diversity during training is essential.
2. **Diversity ≠ clinical-grade quality or guaranteed downstream gain:** Variant D cut FID from `333.6` to `88.6`, yet still showed visual artifacts (softening and occasional black borders likely linked to zero-padded translation augmentation).
3. **Synthetic data preserves class signal, but augmentation gains are limited:**
   - With **100% real data**, synthetic augmentation did not outperform the real-only baseline.
   - With **25% real data**, Variant D showed a consistent upward trend (`+0.013` to `+0.015` F1, improving in 4/5 seeds for `0.5×` and `2×`), but still below the `±0.032` test standard error—an **inconclusive trend** rather than proof of gain.
   - Under **TSTR (synthetic only)**, Variant D achieved `0.683` F1 (vs. `0.418` for collapsed Variant A), proving the recovered generator captures real discriminative structure.

---

## Repository Structure

```text
├── README.md                                  # Project overview (English)
├── README.es.md                               # Project overview (Spanish)
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── notebooks/
│   └── cgan_chest_xray_synthesis.ipynb        # Full reproducible notebook (with outputs)
├── assets/                                    # Exported high-res figures from experiments
└── paper/
    └── cgan_chest_xray_paper_es.pdf           # Accompanying 9-page IEEE-format paper (Spanish)
```

---

## How to Reproduce

### Option 1: Google Colab (Recommended — Free T4 GPU)
1. Open [`notebooks/cgan_chest_xray_synthesis.ipynb`](notebooks/cgan_chest_xray_synthesis.ipynb) in Google Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Add your Kaggle API token as a Colab Secret named `KAGGLE_API_TOKEN` (from Kaggle *Settings → API → Create New Token*).
3. Run all cells top to bottom. Checkpoints and processed `.npz` files are automatically cached in Google Drive (`MyDrive/cgan_xray`).

### Option 2: Local Environment (GPU Recommended)
```bash
git clone https://github.com/andresespinoza-inf/cgan-chest-xray-synthesis.git
cd cgan-chest-xray-synthesis
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/cgan_chest_xray_synthesis.ipynb
```
Make sure `~/.kaggle/kaggle.json` or `KAGGLE_API_TOKEN` is configured to download the [Pulmonary Chest X-Ray Abnormalities](https://www.kaggle.com/datasets/kmader/pulmonary-chest-xray-abnormalities) dataset (Jaeger et al., 2014).

---

## Author

**Andres Maximiliano Espinoza Romero**  
Computer Science — Universidad Mayor de San Andrés (UMSA), La Paz, Bolivia  
Licensed under the [MIT License](LICENSE).
