"""SAM ViT-L with FP16 encoder weights and optional tiled relative-position attention."""
import io
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry


@triton.jit
def _attention_kernel(
    QKV, REL, OUT, TOKENS: tl.constexpr, SIDE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, SCALE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """One program accumulates a query tile across all key tiles for one head."""
    tile, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qi = tile * BM + tl.arange(0, BM)
    di = tl.arange(0, DIM)
    rsize: tl.constexpr = 2 * SIDE - 1
    token_stride: tl.constexpr = 3 * HEADS * DIM
    qbase = QKV + (batch * TOKENS + qi)[:, None] * token_stride + head * DIM
    query = tl.load(qbase + di[None, :], qi[:, None] < TOKENS, other=0.0)
    relbase = REL + ((batch * TOKENS + qi) * HEADS + head) * (2 * rsize)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0.0, tl.float32)
    accumulator = tl.full((BM, DIM), 0.0, tl.float32)
    for tile_start in range(triton.cdiv(TOKENS, BN)):
        ki = tile_start * BN + tl.arange(0, BN)
        kbase = QKV + (batch * TOKENS + ki)[:, None] * token_stride + (HEADS + head) * DIM
        key = tl.load(kbase + di[None, :], ki[:, None] < TOKENS, other=0.0)
        value = tl.load(kbase + HEADS * DIM + di[None, :], ki[:, None] < TOKENS, other=0.0)
        logits = tl.dot(query, tl.trans(key)) * SCALE
        h_offset = (qi // SIDE)[:, None] - (ki // SIDE)[None, :] + SIDE - 1
        w_offset = (qi % SIDE)[:, None] - (ki % SIDE)[None, :] + SIDE - 1
        valid = (qi[:, None] < TOKENS) & (ki[None, :] < TOKENS)
        bh = tl.load(relbase[:, None] + h_offset, valid, other=0.0)
        bw = tl.load(relbase[:, None] + rsize + w_offset, valid, other=0.0)
        logits = tl.where(ki[None, :] < TOKENS, logits + bh + bw, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, axis=1))
        correction = tl.exp(maximum - next_max)
        probabilities = tl.exp(logits - next_max[:, None])
        accumulator = accumulator * correction[:, None] + tl.dot(probabilities.to(tl.float16), value)
        denominator = denominator * correction + tl.sum(probabilities, axis=1)
        maximum = next_max
    obase = OUT + ((batch * TOKENS + qi) * HEADS + head)[:, None] * DIM
    tl.store(obase + di[None, :], accumulator / denominator[:, None], qi[:, None] < TOKENS)


def _relative_attention(self, x):
    batch, height, width, channels = x.shape
    assert height == width and self.rel_pos_h.shape[0] == 2 * height - 1
    tokens, heads = height * width, self.num_heads
    dim = channels // heads
    qkv = self.qkv(x).view(batch, tokens, 3, heads, dim)
    # q @ learned offset vectors once; the kernel looks up each query/key offset.
    # Concatenating heads into the row dimension avoids a strided batched GEMM.
    queries = qkv[:, :, 0].reshape(batch * tokens * heads, dim)
    rel = F.linear(queries, self.relative_table)
    out = x.new_empty((batch, tokens, heads, dim))
    _attention_kernel[(triton.cdiv(tokens, 32), heads, batch)](
        qkv, rel, out, tokens, height, heads, dim, self.scale, 32, 64,
        num_warps=4, num_stages=2,
    )
    return self.proj(out.view(batch, height, width, channels))


VARIANTS = ("fp16", "global_fused", "all_fused")


@torch.inference_mode()
def build(checkpoint, variant="global_fused"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Choose one of {VARIANTS}.")
    model = sam_model_registry["vit_l"](checkpoint=checkpoint).eval().cuda()
    encoder = model.image_encoder.half()
    # Normalize/pad and decode in FP32, run encoder weights and activations in FP16.
    encoder.register_forward_pre_hook(lambda module, args: (args[0].half(),))
    encoder.register_forward_hook(lambda module, args, value: value.float())
    for block in encoder.blocks:
        if variant == "all_fused" or (variant == "global_fused" and not block.window_size):
            attention = block.attn
            attention.register_buffer(
                "relative_table", torch.cat((attention.rel_pos_h, attention.rel_pos_w)).contiguous(),
                persistent=False,
            )
            attention.forward = MethodType(_relative_attention, attention)
    predictor = SamPredictor(model)

    @torch.inference_mode()
    def predict(jpeg_bytes, box):
        with Image.open(io.BytesIO(jpeg_bytes)) as image:
            rgb = np.array(image.convert("RGB"))
        predictor.set_image(rgb)
        masks, _, _ = predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
        return masks[0]

    predict.predictor = predictor
    return predict
