# MIRTO

MIRTO has two parts.

1. **Methods.** Nine published unsupervised anomaly segmentation methods for T2-weighted brain MRI, behind one command. They
   learn from healthy brains only. The weights of the paper are included, and every method can be trained or fine-tuned. For each scan they give an anomaly map, a segmentation, and a true/false answer per slice and per
   volume.
2. **Evaluation.** The protocol of the paper
   [*MIRTO: a registration-gated, multiverse-tested evaluation protocol for unsupervised anomaly segmentation in brain
   MRI*](https://arxiv.org/abs/2610.02136): registration gates, location diagnostics, thresholds and a multiverse analysis.

**MITRA Project: Multiverse Investigation of Training, Registration and Assessment choices**
([project page](https://soumickmj.github.io/MIRTO/), [code](https://github.com/soumickmj/MIRTO))

Research use only.

## Where to start

| You want to | Go to |
| --- | --- |
| See what you need | [Requirements](requirements.md) |
| Run, train or fine-tune the methods without installing Python packages | [Container](containers.md), then [quick start](quickstart.md) |
| Install MIRTO in Python | [Install](install.md) |
| Get a segmentation, or true/false per slice or per volume | [Results](results.md) |
| Choose a threshold, or calibrate a method on your dataset | [Thresholds and calibration](thresholds.md) |
| Know what to look out for | [Recommendations and limitations](limitations.md) |
| Know how each method works and what it was trained on | [Methods](methods.md) |
| Compare the results with labels | [Test](testing.md) |
| Train or fine-tune a method, with all weights or LoRA | [Train and fine-tune](training.md) |
| Evaluate your own anomaly maps | [Evaluation](evaluation.md) |

## Words used in these pages

| Word | Meaning |
| --- | --- |
| Weights | The numbers a network learnt during training |
| Container, image | One file that holds the program and everything it needs |
| Anomaly map | One number per voxel: how far the voxel is from healthy tissue |
| Segmentation, mask | The voxels whose map value is above a threshold |
| Voxel | One point of a 3-D image |
| Skull stripping | Removing everything but the brain from the image |
| Registration | Moving and scaling a scan so that it lies on top of a standard brain |
| SRI24 | The standard brain (atlas) used here; BraTS scans are stored in its space |
