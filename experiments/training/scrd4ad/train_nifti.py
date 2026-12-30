"""Train SCRD4AD on skull-stripped healthy NIfTI scans, or fine-tune the released weights with --weights.

    python train_nifti.py --nifti-dirs healthy --output run

Network, loss and noise are the authors' (`models/`, `utils.py`). The result is `final_model.pth`.
"""

import argparse
import random
import time
from pathlib import Path

import nibabel as nib
import numba
import numpy as np
import torch
import torch.nn.functional as F
from models.noise import Simplex_CLASS
from models.rd4ad_mlp import RdadAtten
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform
from utils import global_cosine_param

numba.config.THREADING_LAYER = "workqueue"  # the default (OpenMP) can hang in the workers of the data loader

SIZE = 256
SEED = 111
NOISE = 0.2
LOG_EVERY, SAVE_EVERY = 100, 10_000
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def slices(path, orientation):
    """Axial slices between 10 % and 90 % of the volume, each scaled between its minimum and maximum."""
    scan = nib.load(path)
    scan = scan.as_reoriented(ornt_transform(io_orientation(scan.affine), axcodes2ornt(orientation)))
    volume = torch.from_numpy(np.nan_to_num(scan.get_fdata(dtype=np.float32))).permute(2, 0, 1)
    depth = len(volume)
    volume = volume[int(depth * 0.1):int(depth * 0.9)]
    low, high = volume.amin((1, 2), keepdim=True), volume.amax((1, 2), keepdim=True)
    volume = (volume - low) / (high - low).clamp_min(1e-12)
    return F.interpolate(volume[:, None], (SIZE, SIZE), mode="bilinear", align_corners=True)[:, 0]


class HealthySlices(torch.utils.data.Dataset):
    """Pairs of a slice and the same slice with a small patch of simplex noise."""

    def __init__(self, scans, orientation):
        self.slices = torch.cat([slices(s, orientation) for s in scans])
        self.simplex = Simplex_CLASS()

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, index):
        clean = self.slices[index].repeat(3, 1, 1)
        noisy = clean.clone()
        height, width = np.random.randint(10, SIZE // 8, size=2)
        top, left = np.random.randint(1, SIZE - height), np.random.randint(1, SIZE - width)
        noise = self.simplex.rand_3d_octaves((3, height, width), octaves=6, persistence=0.6)
        noisy[:, top:top + height, left:left + width] += NOISE * torch.from_numpy(noise).float()
        return (clean - MEAN) / STD, (noisy - MEAN) / STD


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nifti-dirs", type=Path, nargs="+", required=True, help="folders with skull-stripped .nii.gz scans")
    parser.add_argument("--output", type=Path, required=True, help="folder for the checkpoints and the log")
    parser.add_argument("--weights", type=Path, help="released model.safetensors to start from (fine-tuning)")
    parser.add_argument("--lora", type=int, default=0, help="LoRA of this rank instead of training all weights")
    parser.add_argument("--iterations", type=int, default=40_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--orientation", default="LPS", help="array axes before slicing; LPS is what mirto shows the network")
    args = parser.parse_args()

    scans = [s for folder in args.nifti_dirs for s in sorted(folder.glob("*.nii.gz"))]
    if not scans:
        parser.error("no .nii.gz files in " + ", ".join(map(str, args.nifti_dirs)))
    if (args.output / "final_model.pth").exists():
        parser.error(f"{args.output} already holds a trained model: name another folder")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = HealthySlices(scans, args.orientation)
    loader = torch.utils.data.DataLoader(data, args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    model = RdadAtten()
    if args.weights:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(args.weights))
    if args.lora:
        from lora import add_lora
        add_lora(model, args.lora)
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))

    with open(args.output / "log.txt", "a") as log:
        def say(text):
            print(text, flush=True)
            print(text, file=log, flush=True)

        say(f"{len(scans)} scans, {len(data)} slices, {args.iterations} iterations on {device}")
        step, losses, start = 0, [], time.time()
        while step < args.iterations:
            for clean, noisy in loader:
                teacher, student, scale = model(clean.to(device))
                teacher_noisy = model(noisy.to(device))[0]
                # the student should be close to the teacher on the healthy slice and far from it on the noisy one
                loss = global_cosine_param(teacher, student, scale) / global_cosine_param(teacher_noisy, student, scale)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
                step += 1
                if step % LOG_EVERY == 0 or step == args.iterations:
                    say(f"iteration {step}/{args.iterations}  loss {np.mean(losses):.4f}  {time.time() - start:.0f} s")
                    losses = []
                if step % SAVE_EVERY == 0:
                    torch.save(model.state_dict(), args.output / f"checkpoint_{step}.pth")
                if step == args.iterations:
                    break
        torch.save(model.state_dict(), args.output / "final_model.pth")
        say(f"wrote {args.output / 'final_model.pth'}")


if __name__ == "__main__":
    main()
