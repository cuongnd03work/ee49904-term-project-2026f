# Frozen NHWC Monotonic Profiles

Place the frozen Apple M5 monotonic NHWC (`channels_last`) profile files here once measured:

- `mobilenet_v3_large.json`
- `resnet18.json`

Then run any evaluation or ablation on NHWC with `--layout nhwc`:

```bash
python run_reproduce.py --stage all --layout nhwc
```

To generate NHWC profiles locally on a machine with PyTorch installed:

```bash
python src/profiling/build_monotonic_profile.py --layout nhwc
```
