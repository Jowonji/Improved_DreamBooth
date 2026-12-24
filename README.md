# Improved DreamBooth

[**Improved DreamBooth: Enhanced Fine-Tuning through SNR Adjustment and Optimization of Noise Scheduler**](https://doi.org/10.29056/jdaem.2023.12.12)

Won-ji Jo, Sung-Wook Park, Se-hoon Jung, and Chun-bo Sim

*Journal of Digital Art Engineering and Multimedia*, **10**(4), 567–576 · December 2023

[Paper](https://doi.org/10.29056/jdaem.2023.12.12) · [KCI](https://www.kci.go.kr/kciportal/ci/sereArticleSearch/ciSereArtiView.kci?sereArticleSearchBean.artiId=ART003034381) · [Code guide](#code-guide) · [BibTeX](#citation)

This 2023 research archive preserves the TensorFlow and KerasCV scripts for personalizing Stable Diffusion by fine-tuning its U-Net.

[![Four sets of generated portraits comparing linear and sigmoid schedules with and without zero terminal SNR](assets/scheduler-comparison.png)](assets/scheduler-comparison.png)

<sub>[Figure 6](https://doi.org/10.29056/jdaem.2023.12.12) · Jo et al. (2023), reproduced unchanged under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).</sub>

In the paper’s visual comparison, combining a **sigmoid beta schedule** with **zero terminal signal-to-noise ratio (SNR)** produced the clearest portraits (bottom right).

## Code guide

The scripts use settings in the source files. Run them from the repository root after configuring the paths and scheduler. The training images and model weights are not included.

| File | Role |
|---|---|
| [dreambooth.py](dreambooth.py) | Fine-tune the U-Net with instance and class images. |
| [Noise_Scheduler.py](Noise_Scheduler.py) | Define the noise schedules and zero terminal SNR adjustment. |
| [image_generater.py](image_generater.py) | Generate class images. The saved example generates 20 cat images in `class-cat/`. |
| [inference.py](inference.py) | Load the diffusion weights and generate images from a prompt. |

### Historical environment

The paper reports Python 3.10.12, TensorFlow 2.12.0, CUDA 11.8, cuDNN 8.6.0 and an RTX 3090 Ti (24 GB) on Ubuntu 20.04.6 LTS.
The scripts also import KerasCV, NumPy, Matplotlib, imutils, Pillow and tqdm. The exact KerasCV version and any local modifications are undocumented. The original environment has not been independently reproduced.

### Choose the training scheduler

The archived [trainer](dreambooth.py#L363) instantiates the scheduler provided by KerasCV. It does not import the local implementation automatically.

To try the combined method in a working copy, add this import to `dreambooth.py`:

```python
from Noise_Scheduler import NoiseScheduler
```

Then replace the `noise_scheduler` argument in `DreamBoothTrainer(...)` with the following line:

```python
noise_scheduler=NoiseScheduler(train_timesteps=1000, beta_schedule="sigmoid"),
```

The [local sigmoid branch](Noise_Scheduler.py#L59-L62) already applies zero terminal SNR. This example shows how to select that branch without editing the installed KerasCV package.

### Training and inference

1. Prepare 3–5 subject images in `Instance-Images-01/` and 200 matching class images in `Class-Images-01/` for the paper’s setup. Use PNG files for the training loader. The optional generator saves JPEG files and defaults to a different class, count and directory.
2. Check `unique_id` and `class_label` in both scripts. The training defaults are `sks` and `person`. Run `python dreambooth.py` to train at 384 × 384 with a learning rate of `5e-6`.
3. Set `ckpt_path` in `inference.py` to the checkpoint you trained. Training writes `./dreambooth-SNR-only.h5`, while inference expects `./dreambooth-person6.h5` by default. Set `prompt` in the script, then run `python inference.py`.

## Citation

```bibtex
@article{jo2023improveddreambooth,
  author  = {Jo, Won-ji and Park, Sung-Wook and Jung, Se-hoon and Sim, Chun-bo},
  title   = {Improved {DreamBooth}: Enhanced Fine-Tuning through {SNR} Adjustment and Optimization of Noise Scheduler},
  journal = {Journal of Digital Art Engineering and Multimedia},
  year    = {2023},
  volume  = {10},
  number  = {4},
  pages   = {567--576},
  doi     = {10.29056/jdaem.2023.12.12},
  url     = {https://doi.org/10.29056/jdaem.2023.12.12}
}
```

## References

- Ruiz et al., "DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation", CVPR 2023
- Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022
- Lin et al., "Common Diffusion Noise Schedules and Sample Steps are Flawed"
- Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models", ICML 2021

---

*This research was supported by the Korea Creative Content Agency (KOCCA) under the Ministry of Culture, Sports and Tourism (Project No. R2022020014).*
