# Frozen NHWC Monotonic Profiles

Frozen Apple M5 monotonic NHWC (`channels_last`) profiles (measured `2026-12-08T19:21:45`, PyTorch 2.8.0, fp32, 4 threads):

- `mobilenet_v3_large.json` (`all_local 1x = 89.943 ms`, `25x = 2,248.6 ms`)
- `resnet18.json` (`all_local 1x = 5.291 ms`, `25x = 132.3 ms`)

Run official evaluation or ablations on NHWC:

```bash
python3 run_reproduce.py --stage all --layout nhwc --workers 8
```
