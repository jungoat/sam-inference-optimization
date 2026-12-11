# SAM Inference Optimization

A short Jupyter lab for speeding up **Segment Anything (SAM ViT-L)** without retraining it.

**[Open the notebook](sam_optimization.ipynb)**

1. Run the original FP32 model on a photo and a bounding box.
2. Use CUDA events to find the slow part.
3. Run the image encoder in FP16, then try tiled attention with Triton.
4. Compare median inference time and how closely the mask matches the ground truth (IoU).

## Run the lab

Tested on Windows with Python 3.10 and an NVIDIA RTX 4090. In a fresh virtual environment, run these commands from the repository root:

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m jupyterlab sam_optimization.ipynb
```

Run the cells in order. The first run downloads the official SAM weights (about 1.25 GB) and one COCO image to `.cache/`. To use an existing cache, set `SAM_ASSETS` to its folder. The mask preview is generated locally.

This lab repeats **one image** to show how the methods work. Its timings are not the multi-image results from the presentation. The FP16 and Triton code is in [guided.py](guided.py).

References: [Segment Anything](https://github.com/facebookresearch/segment-anything) · [FlashAttention](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) · [PyTorch SAM optimization](https://pytorch.org/blog/accelerating-generative-ai/) · [COCO](https://cocodataset.org/#download)
