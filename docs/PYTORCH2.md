# Running on PyTorch 2 and recent GPUs

The original environment (PyTorch 1.11, CUDA 11.3) has no kernels for newer GPUs such as the H200. This combination works:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install "setuptools<70" wheel "numpy==1.23.5" "scipy<1.12" "opencv-python-headless<4.10" \
    matplotlib tqdm pymemcache tensorboard decord fvcore "yapf==0.32.0" addict pyyaml packaging pillow
MMCV_WITH_OPS=0 pip install --no-build-isolation --no-deps mmcv==1.7.2
```

SignReGraph does not use `mmcv.ops`, `mmdet` or `mmpose`, so the build without compiled ops is enough.

mmcv 1.7.2 reads a DDP attribute that PyTorch 2.1 removed. Patch it once:

```bash
F=$(python -c "import mmcv.parallel.distributed as d; print(d.__file__)")
sed -i "s/self\._use_replicated_tensor_module else/getattr(self, '_use_replicated_tensor_module', False) else/" "$F"
```

Top-1 accuracy of the released ASL Citizen checkpoints on the test split (32,941 clips):

| Stream | Original training log | PyTorch 2.1.2, H200 |
|---|---|---|
| Joint | 82.28 | 82.29 |
| Bone | 79.97 | 79.97 |
| Joint + bone | 84.05 (README) | 84.20 |
