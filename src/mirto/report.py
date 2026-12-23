"""One page per case: checks, overlays and numbers. The images are inside the file, so it can be moved or opened offline."""
from __future__ import annotations

import base64
import csv
import html
import io
from pathlib import Path

import nibabel as nib
import numpy as np

STYLE = """body{font:15px/1.5 system-ui,sans-serif;margin:2rem auto;max-width:68rem;padding:0 1rem;color:#1c2733}
h1{font-size:1.5rem;margin-bottom:0}h2{font-size:1.15rem;margin-top:2rem}img{width:100%;background:#000}
table{border-collapse:collapse}td,th{padding:.25rem .9rem .25rem 0;text-align:left;vertical-align:top;border-bottom:1px solid #dde3e8}
.use{background:#fff3cd;padding:.6rem .9rem;border-left:4px solid #b7791f}.bad{color:#a32020}small{color:#5a6875}"""


def _picture(t2: np.ndarray, zmap: np.ndarray | None, cut: float | None) -> str:
    """Eight axial slices (SRI24), with the map above half of the threshold in colour and the mask outlined."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    has = np.flatnonzero((t2 > 0).sum(axis=(0, 1)) > 2000)
    levels = np.linspace(has[0], has[-1], 10)[1:-1].astype(int)
    if zmap is not None and (zmap > cut).any():  # the slice with the largest finding takes the place of its neighbour
        top = int((zmap > cut).sum(axis=(0, 1)).argmax())
        levels[np.abs(levels - top).argmin()] = top
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.45), dpi=80)
    for ax, k in zip(axes, levels):
        ax.imshow(t2[20:220, 5:235, k].T, cmap="gray", vmin=0, vmax=np.percentile(t2[t2 > 0], 99.5))
        if zmap is not None:
            z = zmap[20:220, 5:235, k].T
            ax.imshow(np.ma.masked_less(z, cut / 2), cmap="inferno", vmin=cut / 2, vmax=cut * 2, alpha=0.6)
            if (z > cut).any():
                ax.contour(z > cut, levels=[0.5], colors="#35d0ba", linewidths=0.9)
        ax.set_title(f"z {k}", color="white", fontsize=8, pad=2)
        ax.axis("off")
    fig.patch.set_facecolor("black")
    fig.subplots_adjust(0, 0, 1, 0.92, 0.01, 0)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", facecolor="black")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def _ranges(file: Path) -> str:
    """The anomalous slices in short form, for example ", z 41-63, 70"."""
    with file.open() as f:
        yes = [int(r["slice"]) for r in csv.DictReader(f) if r["anomaly"] == "true"]
    starts = [k for k in yes if k - 1 not in yes]
    ends = [k for k in yes if k + 1 not in yes]
    return "".join(f", {'z ' if i == 0 else ''}{a if a == b else f'{a}-{b}'}" for i, (a, b) in enumerate(zip(starts, ends)))


def write_report(folder: Path, case: str, p, results: list[dict]) -> None:
    from mirto import __version__

    e = html.escape
    out = [f"<!doctype html><html lang=en><meta charset=utf-8><title>{e(case)}</title><style>{STYLE}</style><h1>{e(case)}</h1>",
           f"<small>MIRTO {__version__}</small>",
           "<p class=use>Research use only.</p>"]  # fmt: skip
    out.append("<h2>Preprocessing</h2>")
    out += [f"<p class=bad><b>Failed check:</b> {e(x)}</p>" for x in p.problems] + [f"<p>Note: {e(x)}</p>" for x in p.warnings]
    names = dict(brain_cm3="Brain volume (cm³)", atlas_overlap="Overlap with the atlas brain (Dice)", slice_mm="Largest voxel edge (mm)",
                 scale="Volume change by the registration", fluid_to_white_matter="Fluid to white matter signal")  # fmt: skip
    out.append("<table>" + "".join(f"<tr><td>{names.get(k, k)}<td>{v}" for k, v in p.qc.items()) + "</table>")
    out.append(f'<p><img alt="T2 in SRI24 space" src="data:image/png;base64,{_picture(p.t2, None, None)}"></p>')
    for r in results:
        out.append(f"<h2>{e(r['name'])}</h2>")
        if "error" in r:
            out.append(f"<p class=bad>This method did not finish: {e(r['error'].splitlines()[-1])}</p>")
            continue
        z = np.asarray(nib.load(folder / r["method"] / "map_sri24.nii.gz").dataobj)
        out.append(f'<img alt="{e(r["name"])} map over the T2" src="data:image/png;base64,{_picture(p.t2, z, r["threshold"])}">')
        out.append(f"<p>Anomaly in this volume: <b>{str(r['anomaly']).lower()}</b> ({r['volume_sri24_cm3']} cm³ above the threshold in SRI24 "
                   f"space, limit {r['volume_limit_cm3']} cm³). Anomalous slices: <b>{r['slices_anomalous']} of {r['slices_analysed']}</b>"
                   f"{_ranges(folder / r['method'] / 'slices.csv')}.</p>")  # fmt: skip
        out.append(f"<p>Above the threshold ({r['threshold']}) on the original scan: <b>{r['volume_above_threshold_cm3']} cm³</b>. Highest value: {r['highest_value']}."
                   f"<br><small>Threshold: {e(r['threshold_origin'])}. Outlined: above the threshold. Unit of the values: "
                   f"{e(r['unit'])}.</small></p>")  # fmt: skip
        extra = [w for w in r["warnings"] if w not in p.warnings]
        out += [f"<p>Note: {e(w)}</p>" for w in extra]
        out.append(f"<small>Cite: {e(r['citation'])}. Licence: {e(r['licence'])}</small>")
    (folder / "report.html").write_text("\n".join(out) + "\n", encoding="utf-8")


def write_summary(file: Path, results: dict[str, list[dict]]) -> None:
    keys = ["anomaly", "slices_anomalous", "slices_analysed", "volume_sri24_cm3", "volume_limit_cm3", "volume_above_threshold_cm3", "threshold", "highest_value", "brain_analysed"]
    with file.open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["case", "method", *keys, "problem"])
        for case, items in results.items():
            for r in items:
                rows.writerow([case, r["method"], *(str(r[k]).lower() if k == "anomaly" and k in r else r.get(k, "") for k in keys), (r.get("error") or "-").splitlines()[-1]])
