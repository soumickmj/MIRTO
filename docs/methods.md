# Methods

All nine methods read a T2-weighted scan in SRI24 space (MIRTO brings raw scans there), and all were trained on healthy brains only.
They differ in how they decide what is unusual.

| Family | Idea | Methods |
| --- | --- | --- |
| Reconstruction | Rebuild a healthy version of the scan; the map is the difference to the scan | REFLECT, UCCD, cDDPM, MAD-AD, IterMask3D, StRegA |
| Features | Describe patches with a pretrained network; the map is the distance to healthy features | AnomalyDINO, SCRD4AD, Dinomaly2 |

The code of each method belongs to its authors and is used at a pinned version. The weights were trained for the MIRTO study;
[how](https://github.com/soumickmj/MIRTO/tree/HEAD/experiments/training) is described in the repository.

## Overview

| Method | Name | Works on | Looks at | Time per scan | GPU memory |
| --- | --- | --- | --- | --- | --- |
| REFLECT | `reflect` | 2-D slices, latent | all slices with brain | 21 to 31 s | 5 GB |
| UCCD | `uccd` | 2-D slices | central 100 slices | 4 to 13 s | 6 GB |
| cDDPM | `cddpm` | 2-D slices | central 100 slices | 3 s | 9 GB |
| AnomalyDINO | `anomalydino` | patches of 2-D slices | all slices | 2 s | 3 GB |
| SCRD4AD | `scrd4ad` | features of 2-D slices | central 60 % of the slices | 4 to 5 s | 1 GB |
| MAD-AD | `madad` | 2-D slices, latent | middle 70 % of the slices | 15 to 37 s | 5 GB |
| Dinomaly2 | `dinomaly2` | patches of 2-D slices | all slices | 2 s | 1 GB |
| IterMask3D | `itermask3d` | 3-D volume | whole brain | 28 to 59 s | 6 GB |
| StRegA | `strega` | 2-D slices of the tissue map | all slices | 2 s, and some minutes for FSL FAST | 7 GB |

Times are for a prepared scan on a Tesla V100. `mirto info <name>` prints the facts of one method.

**From the score to the result.** The score map of a method is brought back to the common grid, converted to standard deviations from
healthy tissue, and cut at a threshold. This gives the [segmentation](results.md#segmentation) and the answers
[per slice](results.md#true-or-false-per-slice) and [per volume](results.md#true-or-false-per-volume).

**Repeatable** below means that the same scan gives the same map on the same kind of device. Methods with random numbers use a fixed
seed; [CPU and GPU](limitations.md#cpu-and-gpu) can still give different maps.

## Orientation

The axis order of the T2 volumes from which the training slices of the released networks were cut. Follow it when you use a network in
your own code.

| Method | Orientation |
| --- | --- |
| REFLECT | RAS |
| UCCD | LAS |
| cDDPM | LAS |
| AnomalyDINO | LAS |
| SCRD4AD | LAS |
| MAD-AD | LAS |
| Dinomaly2 | LAS |
| IterMask3D | LAS |
| StRegA | LAS |

The letters give the direction in which the three array axes increase: `R` right or `L` left, `A` anterior, `S` superior.

## REFLECT (`reflect`)

Moves the latent code (a compressed form) of each slice towards healthy anatomy in one step and shows what changed.

- **Score:** mean of two differences, before and after: between the decoded images and between the latent codes
- **Trained on:** IXI, T2, 1.5 T (Guys) and 3 T (Hammersmith)
- **Looks at:** all slices with brain (at least 1 % of the slice)
- **Repeatable:** yes
- **Licence:** code: none stated by its authors; weights: CC BY-SA 4.0
- **Cite:** Beizaee et al., *REFLECT: Rectified Flows for Efficient Brain Anomaly Correction Transport*, MICCAI 2025, arXiv:2508.02889
- **Code:** [farzad-bz/REFLECT](https://github.com/farzad-bz/REFLECT)

## UCCD (`uccd`)

A diffusion model, guided by a contrastively trained encoder, rebuilds a healthy version of each slice. The map is the difference.

- **Score:** absolute difference to the slice, after erosion of the brain mask and a 3-D median filter
- **Trained on:** IXI, T2, 1.5 T (Guys) and 3 T (Hammersmith)
- **Looks at:** the central 100 slices, and the central 192 x 192 mm of each slice
- **Repeatable:** yes, the noise is seeded
- **Note:** the map is scaled within each scan, so every scan has some high values
- **Licence:** code: none stated by its authors; weights: CC BY-SA 4.0
- **Cite:** Patricio et al., *Unsupervised contrastive analysis for anomaly detection in brain MRIs via conditional diffusion models*, arXiv:2406.00772
- **Code:** [CristianoPatricio/unsupervised-contrastive-cond-diff](https://github.com/CristianoPatricio/unsupervised-contrastive-cond-diff)

## cDDPM (`cddpm`)

A diffusion model, conditioned on a code of the slice itself, rebuilds a healthy version of it. The map is the difference.

- **Score:** absolute difference to the slice, after erosion of the brain mask and a 3-D median filter
- **Trained on:** IXI, T2, 1.5 T (Guys) and 3 T (Hammersmith)
- **Looks at:** the central 100 slices, and the central 192 x 192 mm of each slice
- **Repeatable:** yes, the noise is seeded
- **Note:** the map is scaled within each scan, so every scan has some high values
- **Licence:** code: none stated by its authors; weights: CC BY-SA 4.0
- **Cite:** Behrendt et al., *Guided reconstruction with conditioned diffusion models for unsupervised anomaly detection in brain MRIs*, Computers in Biology and Medicine 2025, doi:10.1016/j.compbiomed.2025.109660
- **Code:** [FinnBehrendt/Conditioned-Diffusion-Models-UAD](https://github.com/FinnBehrendt/Conditioned-Diffusion-Models-UAD)

## AnomalyDINO (`anomalydino`)

Compares each image patch with a *memory bank* of patches from healthy brains, using features of the DINOv2 network.

- **Score:** cosine distance of a patch to its nearest neighbour in the memory bank
- **Trained on:** nothing is trained; the memory bank comes from 50 scans of IXI, T2, 1.5 T and 3 T
- **Looks at:** all slices
- **Repeatable:** yes
- **Licence:** code: Apache-2.0; memory bank: CC BY-SA 4.0; DINOv2: Apache-2.0
- **Cite:** Damm et al., *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*, WACV 2025, arXiv:2405.14529
- **Code:** [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO), [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)

## SCRD4AD (`scrd4ad`)

A decoder learnt to rebuild the image features of healthy slices. The map shows where it fails.

- **Score:** sum of the cosine distances between encoder and decoder features over three scales
- **Trained on:** IXI, T2, 3 T (Hammersmith)
- **Looks at:** the central 60 % of the brain slices
- **Repeatable:** yes
- **Licence:** code: "academic research use" according to its authors; weights: CC BY-SA 4.0
- **Cite:** Li et al., *Scale-Aware Contrastive Reverse Distillation for Unsupervised Medical Anomaly Detection*, ICLR 2025, arXiv:2503.13828
- **Code:** [MedAITech/SCRD4AD](https://github.com/MedAITech/SCRD4AD)

## MAD-AD (`madad`)

A masked diffusion model restores the latent code of each slice. The map is the difference before and after.

- **Score:** smoothed difference between the decoded latent codes before and after
- **Trained on:** IXI, T2, 1.5 T (Guys)
- **Looks at:** the slices from 15 % to 85 % of the height of the brain. Within a slice, it restores patches
  that are almost all brain
- **Repeatable:** yes, the noise is seeded
- **Note:** changes at the rim of the brain can be missed, because only patches that are almost all brain are restored
- **Licence:** code: none stated by its authors; weights: CC BY-SA 4.0
- **Cite:** Beizaee et al., *MAD-AD: Masked Diffusion for Unsupervised Brain Anomaly Detection*, IPMI 2025, arXiv:2502.16943
- **Code:** [farzad-bz/MAD-AD](https://github.com/farzad-bz/MAD-AD)

## Dinomaly2 (`dinomaly2`)

A small decoder learnt to reproduce the DINOv2 features of healthy slices. The map shows where it fails.

- **Score:** cosine distance between the DINOv2 features and their reproduction
- **Trained on:** MOOD T1, and IXI T1 and T2, 3 T (Hammersmith)
- **Looks at:** all slices
- **Repeatable:** yes
- **Licence:** code: Apache-2.0; weights: research use only (trained on MOOD and IXI)
- **Cite:** Guo et al., *One Dinomaly2 Detect Them All: A Unified Framework for Full-Spectrum Unsupervised Anomaly Detection*, arXiv:2510.17611
- **Code:** [guojiajeremy/Dinomaly2](https://github.com/guojiajeremy/Dinomaly2)

## IterMask3D (`itermask3d`)

A 3-D network fills in the brain from noise and gives back, step by step, what it can rebuild. The map is what stays wrong.

- **Score:** final squared error
- **Trained on:** IXI, T2, 1.5 T (Guys) and 3 T (Hammersmith)
- **Looks at:** the whole brain
- **Repeatable:** yes, the noise is seeded
- **Licence:** code: MIT; weights: CC BY-SA 4.0
- **Cite:** Liang et al., *IterMask3D: Unsupervised Anomaly Detection and Segmentation with Test-Time Iterative Mask Refinement in 3D Brain MR*, arXiv:2504.04911
- **Code:** [ZiyunLiang/IterMask3D](https://github.com/ZiyunLiang/IterMask3D)

## StRegA (`strega`)

An autoencoder rebuilds the tissue map (FSL FAST) of each slice as if it were healthy. The map shows what it added.

- **Score:** where the rebuilt tissue map exceeds the input
- **Trained on:** tissue maps of MOOD T1, and IXI T1 and T2, 1.5 T (Guys) and 3 T (Hammersmith)
- **Looks at:** all slices
- **Repeatable:** yes, the noise is seeded
- **Note:** the rebuilt tissue maps can be over-smooth, small lesions can be missed, and the result depends on the tissue map of FSL FAST
- **Needs:** FSL (non-commercial)
- **Licence:** code: see [NOTICE](https://github.com/soumickmj/MIRTO/blob/HEAD/NOTICE); weights: research use only (trained on MOOD and IXI)
- **Cite:** Chatterjee et al., *StRegA: Unsupervised anomaly detection in brain MRIs using a compact context-encoding variational autoencoder*, Computers in Biology and Medicine 2022, arXiv:2201.13271
- **Code:** [soumickmj/StRegA](https://github.com/soumickmj/StRegA)
