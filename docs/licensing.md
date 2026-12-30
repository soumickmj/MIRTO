# Licensing

Research use only. `mirto licences` prints the list of the methods.

## This repository

The code of MIRTO is Apache-2.0 ([LICENSE](https://github.com/soumickmj/MIRTO/blob/HEAD/LICENSE),
[NOTICE](https://github.com/soumickmj/MIRTO/blob/HEAD/NOTICE)). That licence does not cover the code of the method authors, the
weights, the atlas or FSL.

## Methods and weights

| Method | Code of the authors | Weights |
| --- | --- | --- |
| REFLECT | none stated | CC BY-SA 4.0 |
| UCCD | none stated | CC BY-SA 4.0 |
| cDDPM | none stated | CC BY-SA 4.0 |
| AnomalyDINO | Apache-2.0 (DINOv2: Apache-2.0) | memory bank: CC BY-SA 4.0 |
| SCRD4AD | "academic research use" according to its authors | CC BY-SA 4.0 |
| MAD-AD | none stated | CC BY-SA 4.0 |
| Dinomaly2 | Apache-2.0 | research use only (trained on MOOD and IXI) |
| IterMask3D | MIT | CC BY-SA 4.0 |
| StRegA | see NOTICE | research use only (trained on MOOD and IXI); needs FSL |

"None stated" means that the authors give no licence. It does not mean that the code is free to use. Ask the authors before you
pass their code on or use it beyond your own research.

## Networks that you train

A network fine-tuned from released weights, with or without LoRA, is derived from them, so their terms apply to it. For a network trained from the start, the terms of
the training code and of your scans apply.

## FSL

FSL may be used for **non-commercial purposes only**, and paid services to others count as commercial. The container includes
FSL with its source code. So **the containers as a whole are for non-commercial use**, whatever the other parts allow. Full text:
`/opt/fsl/LICENCE.FSL` in the image, and `licences/FSL.txt` in the repository.

## Other parts

| Part | Terms |
| --- | --- |
| SRI24 atlas | CC BY-SA 3.0, `licences/SRI24-atlas.txt` |
| IXI data (training; the scan used by `check`) | CC BY-SA 3.0, [brain-development.org](https://brain-development.org/ixi-dataset/) |
| MOOD data (training of StRegA and Dinomaly2) | terms of the challenge organisers |
| HD-BET | program: Apache-2.0; weights: CC BY 4.0 ([Zenodo](https://zenodo.org/records/14445620)) |
| Medical-VAE (used by REFLECT and MAD-AD) | MIT |
| Texture features for the training of REFLECT | published by the authors of REFLECT; none stated |
| DINOv2 ViT-S/14 (used by AnomalyDINO and Dinomaly2) | Apache-2.0 |
| WideResNet-50-2 of torchvision (part of the SCRD4AD weights; start of its training) | BSD-3-Clause |
| dcm2niix | BSD-2-Clause |
