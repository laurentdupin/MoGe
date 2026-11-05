"""Check variant routing and the native configuration receipt without downloads."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import torch


EXPORTER = Path(__file__).resolve().parents[1] / "tools/export_model.py"


class ExportVariants(unittest.TestCase):
    def test_configuration_receipts_and_wrong_backbone(self):
        cases = [
            ("vits-normal", 384, 12, [5, 11], 1, [384, 6, 12, 5, 11]),
            ("vitb-normal", 768, 12, [5, 11], 1, [768, 12, 12, 768, 2, 5, 11, 1, 1]),
            ("vitl-normal", 1024, 24, [5, 11, 17, 23], 2,
             [1024, 16, 24, 1024, 4, 5, 11, 17, 23, 2, 1]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for variant, embedding, blocks, captures, neck_blocks, expected in cases:
                config = {
                    "encoder": {"backbone": "dinov2_" + variant[:4] + "14",
                                "dim_out": embedding, "intermediate_layers": captures},
                    "neck": {"num_res_blocks": [0, neck_blocks, neck_blocks, neck_blocks, 0]},
                    "points_head": {"num_res_blocks": [0, 1, 1, 1, 0]},
                    "mask_head": {"num_res_blocks": [0, 1, 1, 1, 0]},
                }
                tensors = {"encoder.backbone.cls_token": torch.zeros(1, 1, embedding)}
                tensors.update({f"encoder.backbone.blocks.{i}.norm1.weight": torch.ones(1)
                                for i in range(blocks)})
                checkpoint = root / (variant + ".pt")
                torch.save({"model_config": config, "model": tensors}, checkpoint)
                output = root / (variant + ".safetensors")
                command = [sys.executable, str(EXPORTER), "--checkpoint", str(checkpoint),
                           "--variant", variant, "--output", str(output)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                with output.open("rb") as stream:
                    size = struct.unpack("<Q", stream.read(8))[0]
                    header = json.loads(stream.read(size))
                    receipt = header["moge2.config.encoder"]
                    stream.seek(8 + size + receipt["data_offsets"][0])
                    values = struct.unpack("<" + "f" * len(expected), stream.read(4 * len(expected)))
                self.assertEqual(list(values), expected)
                self.assertEqual(header["__metadata__"]["variant"], variant)
                # Selecting another architecture must never silently reinterpret weights.
                wrong = list(command)
                wrong[wrong.index("--variant") + 1] = "vitl-normal" if variant != "vitl-normal" else "vitb-normal"
                result = subprocess.run(wrong, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("does not match", result.stderr)


if __name__ == "__main__":
    unittest.main()
