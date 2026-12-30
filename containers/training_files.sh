# Fixed networks and files of the training codes, with their SHA-256. Read by fetch_training.sh.
vae=cache/huggingface/hub/models--farzadbz--Medical-VAE sha=d2a06d748ca57d8c80d1e9e5f5e8c7b5a30d0bba
get 2625d3c02eb7606ae5c6eec386dba3335a9e49223d4b625138ec02ce001765de $vae/snapshots/$sha/VAE-Medical-klf8.pt \
    https://huggingface.co/farzadbz/Medical-VAE/resolve/$sha/VAE-Medical-klf8.pt      # REFLECT, MAD-AD
mkdir -p "$root/$vae/refs" && printf %s "$sha" > "$root/$vae/refs/main"
get 95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8 cache/torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth \
    https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth                  # SCRD4AD
get b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth    # AnomalyDINO
get f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb cache/dinov2_vits14_reg4_pretrain.pth \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth  # Dinomaly2
get df4c6ce7ee2b5e385045bfd555acb19e69eb846c4c762d404b1a72b1d723dde4 cache/dtd_embeddings_medical_kl_f8.npy \
    "https://drive.usercontent.google.com/download?id=1I7jmzsHxC5IBm719dNVpWl5_zGFSVsM4&export=download&confirm=t"  # REFLECT

# links with full paths, because every training works on a copy of the code
mkdir -p "$root/dinomaly2/backbones/weights" "$root/reflect/assets"
ln -sfn "$root/cache/dinov2_vits14_reg4_pretrain.pth" "$root/dinomaly2/backbones/weights/"
ln -sfn "$root/cache/dtd_embeddings_medical_kl_f8.npy" "$root/reflect/assets/"
ln -sfn "${MIRTO_UPSTREAM:-$HOME/.cache/mirto/upstream}/dinov2" "$root/cache/torch/hub/facebookresearch_dinov2_main"
