"""Train StRegA on tissue maps of healthy brains, and calibrate a trained network on healthy scans it has not seen.

The loss and the default settings are those of the MIRTO study: variational and context-encoding part with equal weight, Adam at 1e-4,
batches of 64 axial slices, 90 % of the scans for training and 10 % for validation. The weights with the lowest validation loss are kept.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from mirto.core import calibration, geometry
from mirto.core.io import InputError, scratch_in
from mirto.core.lora import add_lora
from mirto.core.preprocess import Prepared, tissue
from mirto.registry import upstream_root

SIDE, SMALLEST_SLICE = 256, 500  # voxels of brain below which a slice is not used for training


def prepared_folders(root: Path) -> list[Path]:
    found = sorted(p.parent for p in root.glob("*/preprocessing/preprocessing.json"))
    if len(found) < 2:
        raise InputError(f"{root} holds {len(found)} prepared scan(s). Make them with: strega preprocess --input-folder ...")
    return [f for f in found if not (f.parent / "NOT_ANALYSED.txt").exists()]


class Slices(torch.utils.data.Dataset):
    """Axial tissue slices, each scaled to 0..1. All label maps stay in memory (about 9 MB per scan)."""

    def __init__(self, folders: list[Path]):
        self.volumes = [np.asarray(nib.load(f / "tissue_sri24.nii.gz").dataobj, np.uint8) for f in folders]
        self.index = [(i, k) for i, v in enumerate(self.volumes) for k in np.flatnonzero((v > 0).sum((0, 1)) >= SMALLEST_SLICE)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        i, k = self.index[n]
        x = self.volumes[i][:, :, k].astype(np.float32)
        return torch.from_numpy(np.pad(x / x.max(), [((SIDE - s) // 2, SIDE - s - (SIDE - s) // 2) for s in x.shape]))[None]


def _losses(model, x, ce: float, beta: float):
    from helpers import get_square_mask, kl_loss_fn, rec_loss_fn

    rebuilt, z = model(x)
    loss = (1 - ce) * (rec_loss_fn(rebuilt, x) + beta * kl_loss_fn(z))
    if ce > 0:  # the network must also fill in squares that were painted over
        squares = get_square_mask(x.shape, square_size=(0, SIDE // 2), noise_val=(x.min().item(), x.max().item()), n_squares=(0, 3))
        squares = torch.from_numpy(squares).float().to(x.device)
        loss = loss + ce * rec_loss_fn(model(torch.where(squares != 0, squares, x))[0], x)
    return loss


def train(data: Path, output: Path, epochs: int, batch: int, rate: float, ce: float, beta: float, device: str, seed: int,
          start: Path | None = None, lora: int = 0) -> int:  # fmt: skip
    """``start``: weights to go on from (fine-tuning). ``lora``: rank, or 0 to train all parameters."""
    from safetensors.torch import load_file, save_file

    sys.path.insert(0, str(upstream_root() / "strega"))
    from ccevae import VAE

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    folders = prepared_folders(data)
    output.mkdir(parents=True, exist_ok=True)
    scratch_in(output)
    for f in folders:
        if not (f / "tissue_sri24.nii.gz").exists():
            tissue(Prepared.load(f), f)
    random.shuffle(folders)
    held = max(1, round(0.1 * len(folders)))
    validation, training = folders[:held], folders[held:]
    (output / "split.json").write_text(json.dumps(dict(training=[f.parent.name for f in training], validation=[f.parent.name for f in validation]), indent=1))
    loaders = [torch.utils.data.DataLoader(Slices(f), batch, shuffle=s, num_workers=4, drop_last=False) for f, s in ((training, True), (validation, False))]
    print(f"{len(training)} scans for training ({len(loaders[0].dataset)} slices), {held} for validation, on {device}", flush=True)
    model = VAE(input_size=(1, SIDE, SIDE), z_dim=1024, fmap_sizes=(16, 64, 256, 1024), activation_op=torch.nn.PReLU).to(device)
    if start:
        model.load_state_dict(load_file(start))
        print("starting from trained weights")
    if lora:
        add_lora(model, lora)
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, first, state_file = float("inf"), 0, output / "last.pt"
    if state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scaler.load_state_dict(state["scaler"])
        best, first = state["best"], state["epoch"] + 1
        print(f"continuing after epoch {first}")
    for epoch in range(first, epochs):
        start, means = time.time(), []
        for loader, learn in zip(loaders, (True, False)):
            model.train(learn)
            total = count = 0
            for x in loader:
                with torch.set_grad_enabled(learn), torch.autocast(device.split(":")[0], enabled=amp):
                    loss = _losses(model, x.to(device), ce if learn else 0.0, beta)
                if learn:
                    optimiser.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimiser)
                    scaler.update()
                total, count = total + loss.item() * len(x), count + len(x)
            means.append(total / count)
        if not np.isfinite(means[0]):
            raise RuntimeError("the training loss is not a number: use a lower --rate")
        better = means[1] < best
        if better:
            best = means[1]
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, output / "model.safetensors")
        torch.save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(), scaler=scaler.state_dict(), best=best, epoch=epoch), state_file)
        print(f"epoch {epoch + 1}/{epochs}: training {means[0]:.5f}, validation {means[1]:.5f}{' (kept)' if better else ''}, "
              f"{time.time() - start:.0f} s", flush=True)  # fmt: skip
    del model
    calibrate(output, validation, device)
    return 0


def calibrate(weights: Path, folders: list[Path], device: str) -> dict[str, float]:
    """Table and thresholds of a network, from healthy scans that were not used to train it. Written next to the weights."""
    from mirto.methods.strega import Adapter

    adapter, maps = Adapter(weights, upstream_root() / "strega", torch.device(device)), []
    for f in folders:
        p = Prepared.load(f)
        z0, z1 = p.z
        bank = adapter.run(p.t2[:, :, z0:z1], {"tissue": tissue(p, f)[:, :, z0:z1]})
        maps.append(geometry.to_common_grid("strega", bank, p.brain[:, :, z0:z1], z0))
    cuts = calibration.fit("strega", maps, weights)
    print(f"Calibrated on {len(maps)} healthy scan(s). Threshold per mean false-positive volume (cm3): {cuts}")
    if len(maps) < 20:
        print("20 or more healthy scans are recommended for the thresholds. To add some: strega calibrate")
    return cuts
