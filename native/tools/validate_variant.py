"""Compare a converted native model against the official FP32 depth output."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if args.tokens < 16 or args.tokens > 4096:
        parser.error("--tokens must be between 16 and 4096")
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from moge.model.v2 import MoGeModel

    torch.set_num_threads(2)
    # A square image makes the encoder rounding identical in both executors.
    rgb = np.array(Image.open(args.image).convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    encoder_size = round(args.tokens ** 0.5) * 14
    normalized = F.interpolate(image, (encoder_size, encoder_size), mode="bilinear",
                               align_corners=False, antialias=True)
    normalized = (normalized - torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)) / \
        torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
    input_path = args.output / "input.f32"
    normalized.numpy().tofile(input_path)
    model = MoGeModel.from_pretrained(str(args.checkpoint.resolve())).eval()
    with torch.no_grad():
        reference = model.infer(image, num_tokens=args.tokens, use_fp16=False)["depth"].numpy().reshape(-1).copy()
    valid = np.isfinite(reference)
    reference[~valid] = 50.0
    reference.tofile(args.output / "reference.f32")
    output_path = args.output / "native.f32"
    with (args.output / "native.log").open("w") as log:
        subprocess.run([str(args.probe.resolve()), str(args.derived.resolve()),
                        str(input_path.resolve()), str(output_path.resolve()),
                        str(encoder_size), str(encoder_size), "128", "128"],
                       check=True, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    actual = np.fromfile(output_path, dtype=np.float32)
    if actual.size != reference.size or not np.isfinite(actual).all():
        raise RuntimeError("native output has invalid dimensions or non-finite pixels")
    common = valid & (actual != 50.0)
    if not common.any():
        raise RuntimeError("comparison has no valid depth samples")
    relative = np.abs(actual[common] - reference[common]) / np.maximum(np.abs(reference[common]), 1e-6)
    report = {
        "reference": "official MoGe-2 PyTorch FP32",
        "canonicalCheckpointSha256": hashlib.file_digest(args.checkpoint.open("rb"), "sha256").hexdigest(),
        "numTokens": args.tokens, "input": [128, 128],
        "encoderInput": [encoder_size, encoder_size], "samples": int(common.sum()),
        "finiteMaskAgreement": float(np.mean((actual != 50.0) == valid)),
        "maximumRelativeError": float(relative.max()),
        "meanRelativeError": float(relative.mean()),
    }
    (args.output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["finiteMaskAgreement"] < .99 or report["maximumRelativeError"] > .01:
        raise RuntimeError("native depth failed the 99% mask / 1% relative-error gate")


if __name__ == "__main__":
    main()
