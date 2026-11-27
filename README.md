<div align="center">

# SphereFlow: Missing Modality Imputation via Geometric Transport on Hypersphere

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-312e81?style=for-the-badge)](https://neurips.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.04414-b31b1b?style=for-the-badge&logo=arxiv)](https://arxiv.org/abs/2611.04414)
[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Lab-4338ca?style=for-the-badge)](https://wthh031230.github.io/SphereFlow/)
[![Live Demo](https://img.shields.io/badge/HF_Space-Live_ZeroGPU_Demo-9333ea?style=for-the-badge&logo=huggingface)](https://huggingface.co/spaces/WTHH031230/sphereflow-04414)
[![Weights & Data](https://img.shields.io/badge/HuggingFace-Weights_%26_Data-d97706?style=for-the-badge&logo=huggingface)](https://huggingface.co/WTHH031230/SphereFlow)

**Huihan Wang**<sup>1,\*</sup>, **Juncheng Wang**<sup>1,\*</sup>, **Yuxiang Feng**<sup>2,3</sup>, **Wenlong Hou**<sup>1</sup>, **Guoqi Yu**<sup>1</sup>, **Chao Xu**<sup>3,4</sup>, **Yang Liu**<sup>3,4</sup>, **Baigui Sun**<sup>3,4</sup>, **Shujun Wang**<sup>1,5,&dagger;</sup>

<sup>1</sup>Dept. of Biomedical Engineering &amp; Sports Technology (BEST), The Hong Kong Polytechnic University &nbsp;&middot;&nbsp; <sup>2</sup>Zhejiang University<br>
<sup>3</sup>IROOTECH Technology &nbsp;&middot;&nbsp; <sup>4</sup>Wolf 1069 b Lab, Sany Group &nbsp;&middot;&nbsp; <sup>5</sup>Dept. of Data Science &amp; AI, PolyU<br>
<sup>\*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author

<br>

<a href="https://wthh031230.github.io/SphereFlow/">
  <img src="docs/assets/readme_hero.jpg" alt="SphereFlow Overview — NeurIPS 2026" width="100%">
</a>

<sub><em><b>NeurIPS 2026:</b> Projecting all modalities onto a shared frozen DINOv2 hypersphere turns cross-modal imputation into short-range chord transport — achieving <b>35.88 dB</b> BraTS N-to-N PSNR, <b>0.7473</b> 3D tumor segmentation Dice (&minus;59% HD95), and <b>2-step</b> Euler ODE inference. <a href="https://wthh031230.github.io/SphereFlow/">Open the Interactive Project Page</a> to play with the live Hypersphere Lab &amp; 2.5&times; clinical loupe.</em></sub>

<br><br>

<a href="https://wthh031230.github.io/SphereFlow/#film">
  <img src="docs/assets/sphereflow_teaser.gif" alt="SphereFlow 34-Second Overview Film Preview" width="90%">
</a>

<sub><em><b>&#9654; 34-Second Overview Film:</b> Disjoint Manifolds vs. DINOv2 S<sup>d&minus;1</sup> &rarr; Resolving Geometric Conflicts I &amp; II &rarr; BraTS MRI / SynthRAD CT &amp; 3D Tumor Segmentation &rarr; 2-Step SOTA. <a href="https://wthh031230.github.io/SphereFlow/#film">Watch full 1080p MP4 with audio on the Project Page</a>.</em></sub>

</div>

---

## Interactive Live Demo (Hugging Face Spaces · ZeroGPU)

Try SphereFlow directly in your browser on free **ZeroGPU** — supporting both **BraTS** any-to-any MRI imputation (`T1n / T1c / T2w / FLAIR`, 2-step Euler ODE) and **SynthRAD** `MRI ↔ CT` translation (4-step Euler ODE):

👉 **[Launch SphereFlow Interactive Demo on Hugging Face Spaces](https://huggingface.co/spaces/WTHH031230/sphereflow-04414)** *(also embedded on the [Project Page](https://wthh031230.github.io/SphereFlow/#live-demo))*

> Special thanks to **Apolinário ([@apolinario](https://github.com/apolinario) / [@multimodalart](https://huggingface.co/multimodalart))** and the **Hugging Face** open-source team for building this interactive Gradio demo and supporting it with a free [ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) grant!

## Highlights

- **Shared Hyperspherical Representation (DINOv2 S<sup>d&minus;1</sup>):** Pilot studies show frozen DINOv2 uniquely combines cross-modal compactness (`d_pair / d_cross = 0.406` vs. `7.962` for VAE) with sharp hyperspherical norm regularity (`||z|| ≈ 1`), placing paired modalities of the same subject nearby on one shared manifold.
- **Resolving Two Geometric Conflicts:**
  - *Cross-Modal Flow Matching (Data-as-Source):* Replaces Gaussian noise (`||ε|| ≈ √d ≫ 1`) with the observed-modality latent `z_s ∈ S^{d-1}`, reducing worst-case off-manifold deviation from `Θ(√d)` to a dimension-independent bound `Δ = 1 − cos(α/2)` (**Proposition 1**) and enabling **2-step Euler ODE** sampling (`35.7 dB` vs. `17 dB` for 1-step Gaussian FM).
  - *Manifold-Expanded Decoder (`L_expand`) + Encoder Alignment:* Time-weighted reconstruction along the chord `z_τ = τ z_t + (1−τ) z_s` collapses the chord-vs-on-manifold rFID gap from **`13.4 → 0.3`** (`44.06 dB` on-manifold PSNR).
- **SOTA Clinical Fidelity &amp; Downstream Utility:** Beats 7 strong baselines across **BraTS 2023** (1-to-1 &amp; N-to-N MRI) and **SynthRAD2023** (CT &harr; MRI), while downstream 3D U-Net brain tumor segmentation reaches **`0.7473` Dice** (`+15.4%` over runner-up, closing **~80%** of the gap to full-modality oracle `0.8554`) and slashes HD95 by **`59%`** (`46.27 → 19.02 mm`).

## Headline Results

| Benchmark Suite | Key Metric | Runner-Up | **SphereFlow (Ours)** | Gain |
|---|---|---:|---:|---|
| **BraTS 1-to-1** (12 directions avg) | PSNR &uarr; / rFID &darr; | 33.72 dB / 29.99 *(Zhang)* | **34.83 dB / 19.93** | `+1.11 dB` · `−33.6% rFID` |
| **BraTS N-to-N** (14 combos avg) | PSNR &uarr; / rFID &darr; | 35.13 dB / 19.98 *(Zhang)* | **35.88 dB / 19.68** | `+0.75 dB` · `#1 SSIM/IS` |
| **SynthRAD CT &rarr; MRI** | rFID &darr; | 30.91 *(Zhang)* | **13.65** | `−55.8% rFID` |
| **SynthRAD MRI &rarr; CT** | PSNR &uarr; / rFID &darr; | 27.52 dB / 38.61 *(Zhang)* | **27.82 dB / 13.99** | `+0.30 dB` · `−63.8% rFID` |
| **3D Tumor Segmentation** (14 combos) | Dice &uarr; / HD95 &darr; | 0.5930 *(CodeBrain)* / 46.27 *(MMT)* | **0.7473 / 19.02 mm** | `+15.4% Dice` · `−58.9% HD95` |

<p align="center">
  <img src="docs/assets/figures/fig4_tradeoff.webp" alt="Main Quantitative Trade-off Across All 5 Evaluation Suites" width="100%">
</p>

---

## Usage

1. Clone this repo and create the environment:
```bash
git clone https://github.com/WTHH031230/SphereFlow.git
cd SphereFlow
conda env create -f environment.yml
conda activate sphereflow
```

2. Prepare the data. Download the preprocessed data from [Hugging Face](https://huggingface.co/WTHH031230/SphereFlow):
```bash
hf download WTHH031230/SphereFlow --include "data/*" --local-dir .
for f in data/*.tar; do tar -xf "$f" -C /path/to/processed; done
```
or build it from the raw data, where `MRICT_RAW_DIR` holds the SynthRAD2023 (brain) 2D slices in `A_norm/` (MRI), `B_norm/` (CT) and `C_norm/` (mask), in `[-1, 1]`:
```bash
BRATS_RAW_DIR=/path/to/brats DATA_ROOT=/path/to/processed bash scripts/preprocess/brats.sh
MRICT_RAW_DIR=/path/to/synthrad DATA_ROOT=/path/to/processed bash scripts/preprocess/mri_ct.sh
```
Then write the splits:
```bash
DATA_ROOT=/path/to/processed bash scripts/preprocess/make_splits.sh --check
```

3. Download the pretrained weights into `./checkpoints/` (layout in [checkpoints/README.md](checkpoints/README.md)). For training, also download the DINO discriminator:
```bash
hf download WTHH031230/SphereFlow --include "checkpoints/*" --local-dir .
hf download nyu-visionx/RAE-collections discs/dino_vit_small_patch8_224.pth --local-dir models
```

4. Training on BraTS:
```bash
bash scripts/train/brats/step1_single_decoder.sh
bash scripts/train/brats/step2_interp_decoder.sh
bash scripts/train/brats/step3_shared_encoder.sh
bash scripts/train/brats/finetune_decoder.sh  # optional
bash scripts/train/brats/step4_flow.sh
```
Training on MRI &harr; CT:
```bash
bash scripts/train/mri_ct/step1_single_decoder.sh
bash scripts/train/mri_ct/step2_interp_decoder.sh
bash scripts/train/mri_ct/step3_shared_encoder.sh
bash scripts/train/mri_ct/step4_flow.sh
```

5. Testing:
```bash
bash scripts/eval/brats.sh
bash scripts/eval/mri_ct.sh
```

---

## Baselines &amp; Downstream Segmentation

We also release the code of the baselines (`MMSyn`, `MMGAN`, `MMT`, `ModImp`, `M2DN`, `Zhang`) and of the downstream 3D U-Net segmentation. For `CodeBrain` we followed the authors' [open-source code](https://github.com/ycwu1997/CodeBrain), adapted to our data and evaluation.

1. Create the environment:
```bash
conda env create -f baseline/environment.yml
conda activate sphereflow_baseline
```
2. Training and testing (`<method>`: `MMSyn`, `MMGAN`, `MMT`, `ModImp`, `M2DN`, `Zhang`):
```bash
bash baseline/scripts/<method>/train_brats.sh
bash baseline/scripts/<method>/eval_brats.sh
bash baseline/scripts/<method>/train_mri_ct.sh
bash baseline/scripts/<method>/eval_mri_ct.sh
```
3. Downstream segmentation:
```bash
bash downstream/scripts/train.sh
bash downstream/scripts/eval.sh
```

---

## NeurIPS 2026 Poster

<p align="center">
  <a href="https://wthh031230.github.io/SphereFlow/#visuals">
    <img src="docs/assets/figures/sphereflow_poster.webp" alt="SphereFlow NeurIPS 2026 Poster" width="92%">
  </a>
  <br>
  <sub><em>Generated via <a href="https://github.com/WTHH031230/VASP">VASP Agent Skills</a> inside <strong>Antigravity (Gemini 4 Neon, xhigh)</strong>. Inspect at 2.5&times; magnification on the <a href="https://wthh031230.github.io/SphereFlow/#visuals">Project Page</a>.</em></sub>
</p>

---

## Citation

If SphereFlow is useful for your research, please consider citing:

```bibtex
@inproceedings{wang2026sphereflow,
  title         = {SphereFlow: Missing Modality Imputation via Geometric Transport on Hypersphere},
  author        = {Wang, Huihan and Wang, Juncheng and Feng, Yuxiang and Hou, Wenlong and Yu, Guoqi and Xu, Chao and Liu, Yang and Sun, Baigui and Wang, Shujun},
  booktitle     = {Advances in Neural Information Processing Systems (NeurIPS)},
  year          = {2026},
  eprint        = {2611.04414},
  archivePrefix = {arXiv}
}
```

## Acknowledgments

- Our codebase is adapted from [RAE](https://github.com/bytetriper/RAE). We thank the authors for their valuable open-source work.
- Special thanks to **Apolinário ([@apolinario](https://github.com/apolinario) / [@multimodalart](https://huggingface.co/multimodalart))** and the **Hugging Face** open-source team for building our interactive [Gradio Space demo](https://huggingface.co/spaces/WTHH031230/sphereflow-04414) and providing a free **ZeroGPU** grant, as well as **Niels Rogge ([@nielsr](https://huggingface.co/nielsr))** for Hugging Face Hub metadata support.

## Contact

If you have any questions, feel free to reach out at `wang2003huihan@gmail.com`.
