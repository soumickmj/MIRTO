#!/usr/bin/env python
"""Registration: gate G1' per method and subject, with the method-level criterion (ii-a) over 56
candidate transforms, field-of-view coverage, round trip of the reference, and the through-plane
offset check (offset chosen on 20 subjects, replicated on the next 20, tested on the others).
The voxel volume in each reference header is compared with --voxel-mm3.

Needs own_ref/<method>.nii.gz (each method's own reference mapped to the common grid by the
transform under test). rt_ref and fov are used if present.

Output: registration_gate.csv, registration_method.csv, through_plane_offset.csv,
voxel_volume.csv.
"""

import hashlib

import _common as C
from _common import ev, mv, np

OFFSETS = range(-4, 5)


def shift(volume, dz):
    """Shift along z with zero fill."""
    if dz == 0:
        return volume
    out = np.zeros_like(volume)
    if dz > 0:
        out[dz:] = volume[:-dz]
    else:
        out[:dz] = volume[-dz:]
    return out


def candidate_dice(mapped, ref, fov, dz_range=3):
    """Dice of every candidate transform (8 in-plane orientations x axial offsets) inside the FOV."""
    out = {}
    target = ref & fov
    for tr in (0, 1) if ref.shape[1] == ref.shape[2] else (0,):
        x = mapped.transpose(0, 2, 1) if tr else mapped
        for f1 in (0, 1):
            y = x[:, ::-1, :] if f1 else x
            for f2 in (0, 1):
                z = y[:, :, ::-1] if f2 else y
                for dz in range(-dz_range, dz_range + 1):
                    out[tr, f1, f2, dz] = ev.dice(shift(z, dz) & fov, target)
    return out


def main(argv=None):
    p = C.parser(__doc__, data=True)
    p.add_argument("--n-boot", type=int, default=10000)
    args = C.parse(p, argv)
    ids = C.subjects(args, "test")
    methods = C.map_methods(args)
    gate, summary, offsets, voxels = [], [], [], []
    import nibabel as nib

    for sid in ids:
        zooms = nib.load(args.data / "test" / sid / "ref.nii.gz").header.get_zooms()[:3]
        check = ev.voxel_volume_check(args.voxel_mm3, float(np.prod(zooms)))
        voxels.append(dict(subject=sid, header_mm3=float(np.prod(zooms)), **check))
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(ids[i].encode()).hexdigest())
    for method in methods:
        own, candidates, curves = {}, [], []
        for sid in ids:
            gt, brain = C.load_masks(args, "test", sid)
            mapped = C.optional(args, "test", sid, "own_ref", f"{method}.nii.gz")
            amap, fov = C.load_map(args, "test", sid, method, gt.shape)
            m = C.normalise(amap, brain)
            curves.append([ev.auroc(gt[brain], shift(m, dz)[brain]) for dz in OFFSETS])
            if mapped is not None:
                own[sid] = (mapped > 0, gt, fov, C.optional(args, "test", sid, "rt_ref", f"{method}.nii.gz"))
                candidates.append(candidate_dice(mapped > 0, gt, fov))
        if candidates:
            means = {k: np.nanmean([c[k] for c in candidates]) for k in candidates[0]}
            applied_best = means[0, 0, 0, 0] >= max(means.values()) - mv.TIE
            for sid, (mapped, gt, fov, rt) in own.items():
                r = ev.g1_prime(mapped, gt, fov, cohort_best_is_applied=applied_best)
                r["best_alt"] = "|".join(map(str, r["best_alt"]))
                r["fixed_rule_g1"] = ev.g1_registration(mapped, gt, (1.0, 1.0, 1.0))["ok"]
                r["round_trip_dice"] = ev.dice(rt > 0, gt) if rt is not None else np.nan
                gate.append(dict(method=method, subject=sid, **r))
            summary.append(dict(method=method, n=len(own), applied_is_best=applied_best,
                                applied_mean_dice=means[0, 0, 0, 0],
                                next_best_mean_dice=max(v for k, v in means.items() if k != (0, 0, 0, 0))))
        x = np.array(curves)[order]
        chosen = list(OFFSETS)[int(np.nanargmax(x[:20].mean(0)))]
        replicated = list(OFFSETS)[int(np.nanargmax(x[20:40].mean(0)))] if len(x) > 20 else None
        rest = x[20:] if len(x) > 20 else x
        diff = rest[:, list(OFFSETS).index(chosen)] - rest[:, list(OFFSETS).index(0)]
        interval = C.boot_summary(diff, mv.subject_resamples(len(diff), args.n_boot, C.SEED))
        offsets.append(dict(method=method, offset_selected=chosen, offset_replication=replicated, n_tested=len(diff),
                            offset_real=bool(chosen != 0 and interval["lo"] > 0 and replicated == chosen), **interval))
    C.write(gate, args.results / "registration_gate.csv")
    C.write(summary, args.results / "registration_method.csv")
    C.write(offsets, args.results / "through_plane_offset.csv")
    C.write(voxels, args.results / "voxel_volume.csv")


if __name__ == "__main__":
    main()
