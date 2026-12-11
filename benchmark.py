"""Compare FP32, encoder FP16, and FP16 + Triton on the notebook's COCO image.

Run: python benchmark.py
Use SAM_ASSETS to point to an existing model and image cache.
"""

import json
import os
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco_mask
from segment_anything import SamPredictor, sam_model_registry

ROOT = Path(__file__).resolve().parent
WARMUP = 3
RUNS = 7


def cached(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        urlretrieve(url, partial)
        partial.replace(path)
    return path


def build_fp32(checkpoint):
    model = sam_model_registry["vit_l"](checkpoint=checkpoint).eval().cuda()
    predictor = SamPredictor(model)

    @torch.inference_mode()
    def predict(jpeg, box):
        with Image.open(BytesIO(jpeg)) as image:
            rgb = np.array(image.convert("RGB"))
        predictor.set_image(rgb)
        masks, _, _ = predictor.predict(box=box, multimask_output=False)
        return masks[0]

    predict.predictor = predictor
    return predict


def profile_fp32(predict, jpeg, box):
    """Time the encoder and decoder on a warmed-up FP32 model."""
    model = predict.predictor.model
    modules = {"Image encoder": model.image_encoder, "Mask decoder": model.mask_decoder}
    events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for name in modules}
    with ExitStack() as hooks:
        for name, module in modules.items():
            begin, end = events[name]
            hooks.callback(module.register_forward_pre_hook(lambda m, args, e=begin: e.record()).remove)
            hooks.callback(module.register_forward_hook(lambda m, args, out, e=end: e.record()).remove)
        predict(jpeg, box)
        torch.cuda.synchronize()
    return {name: begin.elapsed_time(end) for name, (begin, end) in events.items()}


def measure(predict, jpeg, box, truth):
    for _ in range(WARMUP):
        predict(jpeg, box)  # Exclude warm-up and Triton's first compile.
    torch.cuda.synchronize()

    samples_ms = []
    for _ in range(RUNS):
        start = perf_counter()
        mask = predict(jpeg, box)  # Includes JPEG decoding and the CPU mask return.
        samples_ms.append((perf_counter() - start) * 1000)
    if mask.dtype != np.bool_ or mask.shape != truth.shape:
        raise ValueError("Expected a boolean mask at the input image size.")
    iou = np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth)
    return median(samples_ms), 100 * iou


def load_sample():
    sample = json.loads((ROOT / "sample.json").read_text(encoding="utf-8"))
    cache = Path(os.environ.get("SAM_ASSETS", ROOT / ".cache"))
    weights = cached(cache / "sam_vit_l_0b3195.pth",
                     "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth")
    jpeg = cached(cache / "jpeg" / f"{sample['id']:012d}.jpg", sample["image_url"]).read_bytes()
    box = np.array(sample["box"], dtype=np.float32)
    rle = coco_mask.frPyObjects(sample["segmentation"], sample["height"], sample["width"])
    truth = coco_mask.decode(coco_mask.merge(rle)).astype(bool)
    return str(weights), jpeg, box, truth


def measure_optimized(checkpoint, jpeg, box, truth):
    import guided

    results = {}
    for name, variant in (("Encoder FP16", "fp16"), ("FP16 + Triton", "all_fused")):
        predict = guided.build(checkpoint, variant)
        results[name] = measure(predict, jpeg, box, truth)
        del predict
    return results


def main():
    if not torch.cuda.is_available():
        raise SystemExit("An NVIDIA CUDA GPU and CUDA-enabled PyTorch are required. See README.md.")

    checkpoint, jpeg, box, truth = load_sample()

    print(f"{torch.cuda.get_device_name()} | 1 COCO image | {RUNS} timed runs per method")
    predict = build_fp32(checkpoint)
    predict(jpeg, box)
    print("FP32 module timings (CUDA events):")
    for name, ms in profile_fp32(predict, jpeg, box).items():
        print(f"  {name}: {ms:.2f} ms")

    results = {"FP32": measure(predict, jpeg, box, truth)}
    del predict
    results.update(measure_optimized(checkpoint, jpeg, box, truth))

    print(f"\n{'Method':<17} {'p50 (ms)':>10} {'Mask IoU':>10}")
    for name, (ms, iou) in results.items():
        print(f"{name:<17} {ms:>10.2f} {iou:>9.3f}%")
    print(f"\nFP16 + Triton is {results['FP32'][0] / results['FP16 + Triton'][0]:.2f}x as fast as FP32 on this image.")


if __name__ == "__main__":
    main()
