# MoGe-2 native checkpoint variants

The converter accepts the official `vits-normal`, `vitb-normal` and
`vitl-normal` checkpoints. Small retains its original five-value configuration
receipt and derived bytes. Base and Large use the existing extended receipt:
encoder dimensions, decoder width, feature capture indices and residual counts.
The Vulkan and Metal executors already read these values from the artifact.

| Variant | Encoder width | Blocks | Feature captures | Decoder width | Neck residuals |
| --- | ---: | ---: | --- | ---: | ---: |
| Small | 384 | 12 | 5, 11 | 384 | 1 |
| Base | 768 | 12 | 5, 11 | 768 | 1 |
| Large | 1024 | 24 | 5, 11, 17, 23 | 1024 | 2 |

Convert each canonical checkpoint during installation with:

```text
python native/tools/export_model.py --checkpoint model.pt --variant vitb-normal --output moge2-vitb-normal.safetensors
python native/tools/export_model.py --checkpoint model.pt --variant vitl-normal --output moge2-vitl-normal.safetensors
```

Inference remains native; these commands use Python only for setup. Merely
replacing an existing variant's checkpoint or derived file is unsupported.

Run converter receipt/routing tests with:

```text
python native/tests/test_export_variants.py
```

Numerical validation uses the official model and a built Vulkan probe:

```text
python native/tools/validate_variant.py --checkpoint model.pt --derived moge2-vitb-normal.safetensors --probe native/out/build/Release/moge2_gpu_full_graph_probe.exe --image example_images/01_HouseIndoor.jpg --output native/out/parity-base
```

On Windows, `moge2_d3d12_full_graph` accepts `MOGE2_MODEL` pointing at any
converted variant. It queries the output plan, submits 25 GPU-resident frames,
checks their correlation and verifies zero tensor upload/download staging.
Set `MOGE2_TEST_TOKENS=1200` to also exercise the product's default token count.
Numerical comparisons and exact canonical hashes for Base/Large are recorded
in `vitb_normal_rx9070.json` and `vitl_normal_rx9070.json`. These checks were run
on Windows/RX 9070; the new variants have not been exercised on Metal or Android.
