"""For maintainers: write the Hugging Face page of every method, of the backbones and of the image, from registry/methods.yaml.

  python -m mirto.hub.cards dist/cards
"""
import sys
from pathlib import Path

from mirto import __version__
from mirto.registry import every_method, lock

CODE = "https://github.com/soumickmj/MIRTO"
OUTPUT = f"Output for each scan: an anomaly map, a segmentation, and true or false per slice and per volume ([results]({CODE}/blob/HEAD/docs/results.md))."
PAPER = "Paper: [arXiv:2610.02136](https://arxiv.org/abs/2610.02136). Code and documentation: [github.com/soumickmj/MIRTO](" + CODE + ")."
IMAGES = {
    "mirto": ("MIRTO", "Nine unsupervised anomaly segmentation methods for T2-weighted brain MRI, with their weights. Works without a network connection.",
              "infer --method reflect --input /data/t2.nii.gz --output results", f"[docs/containers.md]({CODE}/blob/HEAD/docs/containers.md)"),
}  # fmt: skip


def front(licence: str, *tags: str) -> str:
    listed = "".join(f"\n- {t}" for t in ("mri", "brain", "anomaly-segmentation", *tags))
    named = f"license: {licence}" if licence != "other" else "license: other\nlicense_name: see-page"
    return f"---\n{named}\npipeline_tag: image-segmentation\ntags:{listed}\n---\n\n"


def files_of(name: str) -> str:
    rows = "".join(f"| `{f}` | {v['bytes'] / 1e6:.0f} MB | `{v['sha256']}` |\n" for f, v in lock()[name]["files"].items())
    return "| File | Size | SHA-256 |\n| --- | --- | --- |\n" + rows


def method(card: dict) -> str:
    licence = "cc-by-sa-4.0" if "CC BY-SA 4.0" in card["licence"] else "other"
    needs = "".join(f" Also needs [{b}](https://huggingface.co/{lock()['backbones']['repo']})." for b in lock()[card["id"]].get("backbones", []))
    return f"""{front(licence, card["id"])}# {card["name"]}, trained for MIRTO

{card["what"]}

{OUTPUT} Research use only.

These are weights of the method trained by us, not by the authors of the method. {PAPER}

| | |
| --- | --- |
| Input | T2-weighted brain MRI, skull-stripped, in SRI24 space (MIRTO prepares raw scans) |
| Trained on | {card["training"]} |
| Looks at | {card["coverage"]} |
| Repeatable | {card["random"]} |
| Licence | {card["licence"]} |
| Code of the authors | [{card["url"].removeprefix("https://")}]({card["url"]}) |

## Use

```bash
mirto weights fetch --method {card["id"]} && mirto upstream fetch --method {card["id"]}
mirto infer --method {card["id"]} --input t2.nii.gz --output results
```

Or take the [container](https://huggingface.co/soumickmj/MIRTO-containers), which holds everything.{needs}

## Files

{files_of(card["id"])}
## Cite

{card["citation"]}, and the MIRTO paper.
"""


def backbones() -> str:
    return f"""{front("other")}# Networks shared by the methods of MIRTO

Copies of two published networks, unchanged, as safetensors. {PAPER}

| File | Origin | Licence | Used by |
| --- | --- | --- | --- |
| `vae_medical_kl_f8.safetensors` | [Medical-VAE](https://huggingface.co/farzadbz/Medical-VAE) | MIT | REFLECT, MAD-AD |
| `dinov2_vits14.safetensors` | [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) | Apache-2.0 | AnomalyDINO |

{files_of("backbones")}"""


def image(name: str) -> str:
    title, what, example, page = IMAGES[name]
    file, start = f"{name}-{__version__}.sif", "apptainer run --nv --bind /path/to/my/scans:/data:ro --bind $PWD:/work --pwd /work"
    return f"""{front("other", "apptainer", "singularity")}# {title} container

{what}

{OUTPUT}

Research use only, non-commercial (the image includes FSL).

```bash
apptainer pull https://huggingface.co/soumickmj/{title}-containers/resolve/main/{file}
{start} {file}                  # menu
{start} {file} {example}
```

Every method can also be trained and fine-tuned with the image, on T2 scans of healthy people. Nothing has to be installed:

```bash
{start} {file} finetune --method madad --data /data/healthy --output my_madad              # all weights
{start} {file} finetune --method madad --data /data/healthy --output my_madad_lora --lora  # LoRA
{start} {file} train --method madad --data /data/healthy --output my_madad_new             # from the start
{start} {file} infer --method madad --weights my_madad --input /data/t2.nii.gz --output results
```

LoRA is for all methods but AnomalyDINO, which has a memory bank in place of a trained network.
[Train and fine-tune]({CODE}/blob/HEAD/docs/training.md) has the settings.

`singularity` works in place of `apptainer`. Leave out `--nv` on a computer without an NVIDIA GPU. Compare `sha256sum {file}` with
`{file}.sha256`.

Documentation: {page}. {PAPER}

Licences: every part has its own. See them with `apptainer run {file} licences`, or in
[docs/licensing.md]({CODE}/blob/HEAD/docs/licensing.md). The source code of the FSL programs is in the image at `/opt/fsl/src`.
"""


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pages = {k: method(c) for k, c in every_method().items() if k in lock()}
    pages |= {"backbones": backbones()} | {f"{n}-containers": image(n) for n in IMAGES}
    for name, text in pages.items():
        (folder / f"{name}.md").write_text(text)
    print(f"{len(pages)} pages in {folder}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
