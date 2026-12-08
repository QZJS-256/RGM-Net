import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm

from Utils.Read_MIL_Datasets_UNI import Read_MIL_Datasets_UNI


def other_paras_cfg():
    """Parameters kept as close as possible to the original Swin-T extractor."""
    parser = argparse.ArgumentParser(description="UNI feature extraction for CLAM-SB")
    parser.add_argument("--bags_len", type=int, default=5000)
    parser.add_argument("--img_size", type=int, nargs=2, default=224)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--loader_random", action="store_true")
    parser.add_argument("--gpu_device", type=int, default=1)

    # Number of patches sent through UNI at one time.
    # UNI ViT-L is much larger than Swin-T, so start conservatively.
    parser.add_argument("--patch_batch_size", type=int, default=32)

    # If supplied, load the official pytorch_model.bin locally.
    # Otherwise timm loads MahmoodLab/UNI from the Hugging Face cache/hub.
    parser.add_argument("--uni_weights_path", type=str, default=None)

    # IMPORTANT:
    # Set this only if Read_MIL_Datasets returns tensors in [0, 1] WITHOUT
    # ImageNet normalization. If that dataset class already normalizes images,
    # do not normalize a second time.
    parser.add_argument("--apply_imagenet_norm", action="store_true")

    return parser.parse_args()


class UNIEncoder(nn.Module):
    """Official UNI (ViT-L/16) feature encoder. Output dimension: 1024."""

    def __init__(self, weights_path=None):
        super().__init__()

        if weights_path:
            # Architecture used by the official UNI repository.
            self.model = timm.create_model(
                "vit_large_patch16_224",
                img_size=224,
                patch_size=16,
                init_values=1e-5,
                num_classes=0,
                dynamic_img_size=True,
            )
            state_dict = torch.load(weights_path, map_location="cpu")

            # Official pytorch_model.bin is normally the raw state_dict.
            # The fallback below also tolerates checkpoints wrapped in a dict.
            if isinstance(state_dict, dict) and "model" in state_dict:
                state_dict = state_dict["model"]

            self.model.load_state_dict(state_dict, strict=True)
        else:
            # Requires access approval for MahmoodLab/UNI and a valid
            # Hugging Face login/cache on the machine.
            self.model = timm.create_model(
                "hf-hub:MahmoodLab/UNI",
                pretrained=True,
                init_values=1e-5,
                dynamic_img_size=True,
            )

    def forward(self, x):
        return self.model(x)


class ImageNetNormalize(nn.Module):
    """Normalize a BCHW float tensor from [0,1] using ImageNet statistics."""

    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std


def _extract_patch_features(model, patches, device, patch_batch_size, normalizer=None):
    """
    patches: [N, 3, 224, 224]
    returns: CPU tensor [N, 1024]
    """
    outputs = []

    for start in range(0, patches.shape[0], patch_batch_size):
        x = patches[start:start + patch_batch_size].to(
            device=device, dtype=torch.float32, non_blocking=True
        )

        if normalizer is not None:
            x = normalizer(x)

        feats = model(x)

        if feats.ndim != 2 or feats.shape[1] != 1024:
            raise RuntimeError(
                f"Unexpected UNI output shape {tuple(feats.shape)}; "
                "original UNI should output [batch, 1024]."
            )

        outputs.append(feats.detach().cpu())

    return torch.cat(outputs, dim=0)


def extract_features_for_uni(
    other_args=None,
    save_path=None,
    read_path=None,
):
    """
    Preserve the original project I/O convention:

        save_path/
          Feats/
            1.npy      # [num_patches, 1024]
            2.npy
            ...
          Labels/
            1.npy
            2.npy
            ...

    This makes the output directly consumable by the existing
    Read_Feats_Datasets + CLAM-SB pipeline after feat_dim is changed to 1024.
    """
    dataset = Read_MIL_Datasets_UNI(
        read_path=read_path,
        img_size=other_args.img_size,
        bags_len=other_args.bags_len,
    )

    loader = DataLoader(
        dataset,
        batch_size=other_args.batch_size,
        shuffle=other_args.loader_random,
        num_workers=other_args.num_workers,
    )

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{other_args.gpu_device}")
    else:
        device = torch.device("cpu")

    model = UNIEncoder(weights_path=other_args.uni_weights_path)
    model.eval()
    model.to(device)

    normalizer = None
    if other_args.apply_imagenet_norm:
        normalizer = ImageNetNormalize().to(device)

    feats_dir = os.path.join(save_path, "Feats")
    labels_dir = os.path.join(save_path, "Labels")
    os.makedirs(feats_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    count_save = 0

    with torch.inference_mode():
        # Verify model interface once before processing the dataset.
        dummy = torch.randn(1, 3, 224, 224, device=device)
        dummy_feature = model(dummy)
        print("UNI test output shape:", tuple(dummy_feature.shape))
        if dummy_feature.shape != (1, 1024):
            raise RuntimeError(
                f"UNI interface check failed: got {tuple(dummy_feature.shape)}, "
                "expected (1, 1024)."
            )
        del dummy, dummy_feature

        for img_data_list, img_label in loader:
            count_save += 1
            bag_features = []

            # This loop intentionally follows the structure of the original
            # extract_features_for_224.py. For batch_size=1, img_data_list
            # contains the patch tensor(s) belonging to one MIL bag/slide.
            for img_data in img_data_list:
                feats = _extract_patch_features(
                    model=model,
                    patches=img_data,
                    device=device,
                    patch_batch_size=other_args.patch_batch_size,
                    normalizer=normalizer,
                )
                bag_features.append(feats)

            if len(bag_features) == 0:
                raise RuntimeError(f"Empty bag encountered at sample {count_save}")

            uni_feats = torch.cat(bag_features, dim=0).numpy().astype(np.float32)
            label = img_label.detach().cpu().numpy()

            np.save(os.path.join(feats_dir, f"{count_save}.npy"), uni_feats)
            np.save(os.path.join(labels_dir, f"{count_save}.npy"), label)

            print(
                f"[{count_save}/{len(loader)}] "
                f"features={uni_feats.shape}, label_shape={label.shape}"
            )

    return 0


if __name__ == "__main__":
    args = other_paras_cfg()

    extract_features_for_uni(
        other_args=args,

        # Modify these two paths for your dataset.
        save_path=r"/data/user/Data/82_Ovarian_Bev_UNI_features/Train/",
        read_path=r"/data/user/Data/82_Ovarian_Bev_RA82_RD42ZH/Train/",
    )
