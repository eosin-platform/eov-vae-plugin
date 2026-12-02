#!/usr/bin/env python3
"""Reference tile errors for eovae's opt-in comparison test.

Samples 32 tissue tiles from a slide and scores them with HistoVAE's own
PyTorch checkpoint, through the wrapper its ONNX export used (mu, clamped,
decoded, clamped), so the reference shares no code with eovae's inference.
The tiles get HistoVAE's training preprocessing (RGBA composited onto
white, near-black pixels made white, RGB mapped to [-1, 1]; output
(x + 1) * 127.5). It writes:

    <out>/tile_NN.rgba   raw RGBA of each tile (256x256x4)
    <out>/ref.json       per-tile MAE

Then run, from the root of this repository:

    EOVAE_REFERENCE_TILES=<out> cargo test --release matches_the_pytorch_reference -- --ignored

which compares eovae on CUDA; add EOVAE_REFERENCE_DEVICE=cpu for the CPU.

Needs numpy, Pillow, openslide-python, torch and the HistoVAE submodule
(its pytorch/ code and pretrained/HistoVAE_trained.pt).
"""

import argparse
import json
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def has_content(arr):
    """HistoVAE's tile filter (pytorch/src/data.py)."""
    arr = arr.astype(np.float32)
    return not (arr.std() < 5 or arr.mean() < 10 or arr.mean() > 245)


def load_model(histovae, device):
    import torch
    from src.config import VAEConfig
    from src.model import VAE

    checkpoint = torch.load(
        histovae / "pretrained/HistoVAE_trained.pt", map_location="cpu", weights_only=False
    )
    saved = checkpoint["config"]
    # The checkpoint predates HistoVAE's latent_size/latent_depth split: its
    # `latent_channels` (32) is the latent depth, on the 64x64 feature map
    # (256 px over three stages, downsampled twice). This is the architecture
    # of the ONNX export; the strict load checks it.
    config = VAEConfig(
        img_channels=saved["img_channels"],
        img_size=saved["img_size"],
        base_channels=saved["base_channels"],
        channel_multipliers=tuple(saved["channel_multipliers"]),
        latent_size=64,
        latent_depth=saved["latent_channels"],
        downsample_factor=4,
        num_res_blocks_per_stage=2,
        use_attention_at=(32,),
    )
    model = VAE(config=config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("slide")
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument(
        "--histovae",
        type=pathlib.Path,
        default=ROOT / "HistoVAE",
        help="the HistoVAE checkout (default: the submodule)",
    )
    parser.add_argument("--device", default="cpu", help="where PyTorch runs (default: cpu)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.histovae / "pytorch"))

    import openslide
    import torch
    from PIL import Image
    from src.create_onnx import HistoVAEReconstructONNX

    slide = openslide.OpenSlide(args.slide)
    width, height = slide.dimensions
    random.seed(args.seed)
    tiles = []
    for _ in range(5000):
        if len(tiles) == 32:
            break
        col, row = random.randrange(width // 256), random.randrange(height // 256)
        img = slide.read_region((col * 256, row * 256), 0, (256, 256))
        rgba = np.array(img)
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        arr = np.array(background)
        dark = (arr[:, :, 0] < 4) & (arr[:, :, 1] < 4) & (arr[:, :, 2] < 4)
        arr[dark] = 255
        if has_content(arr):
            tiles.append((col, row, rgba, arr))
    if len(tiles) < 32:
        raise SystemExit("not enough tissue tiles found")

    inputs = np.stack([t[3] for t in tiles]).astype(np.float32)
    x = np.ascontiguousarray((inputs / 255.0 * 2 - 1).transpose(0, 3, 1, 2), dtype=np.float32)
    # Full float32: TF32 would move the reference by about 1e-3.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wrapper = HistoVAEReconstructONNX(load_model(args.histovae, args.device)).eval()
    with torch.no_grad():
        y = wrapper(torch.from_numpy(x).to(args.device)).cpu().numpy()
    recon = np.clip((y + 1) * 127.5, 0, 255).transpose(0, 2, 3, 1)
    mae = np.abs(recon - inputs).mean(axis=(1, 2, 3)) / 255.0

    records = []
    for i, (col, row, rgba, _) in enumerate(tiles):
        rgba.astype(np.uint8).tofile(args.out / f"tile_{i:02d}.rgba")
        records.append({"col": col, "row": row, "mae": float(mae[i])})
    (args.out / "ref.json").write_text(json.dumps(records, indent=1))
    print(f"mean MAE {float(mae.mean()):.6f} over {len(tiles)} tiles -> {args.out}")


if __name__ == "__main__":
    main()
