# SAM Inference Optimization

A Python benchmark for speeding up **Segment Anything (SAM ViT-L)** without retraining it.

**[View the Python benchmark](benchmark.py)** · [Follow the step-by-step notebook](sam_optimization.ipynb)

Compare **FP32**, **encoder FP16**, and **FP16 + Triton** on the same image. The script reports FP32 module timings, median inference time, and mask overlap with the ground truth (IoU).

## Run the Python benchmark

Tested on Windows with Python 3.10 and an NVIDIA RTX 4090. In a fresh virtual environment, run these commands from the repository root:

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python benchmark.py
```

The first run downloads the official SAM weights (about 1.25 GB) and one COCO image to `.cache/`. To use an existing cache, set `SAM_ASSETS` to its folder.

This benchmark repeats **one image** to show how the methods work. Its timings are not the multi-image results from the presentation. The FP16 and Triton code is in [guided.py](guided.py).

## Learn step by step

Run `python -m jupyterlab sam_optimization.ipynb` to see the mask preview, find the bottleneck with CUDA events, and follow the same optimization steps.

References: [Segment Anything](https://github.com/facebookresearch/segment-anything) · [FlashAttention](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) · [PyTorch SAM optimization](https://pytorch.org/blog/accelerating-generative-ai/) · [COCO](https://cocodataset.org/#download)
