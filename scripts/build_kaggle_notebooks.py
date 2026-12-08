"""Generate the eight balanced Kaggle 2x texture upscaling notebooks.

Purpose:
    Build self-contained Kaggle GPU T4 x2 notebooks (Part 1 through Part 8)
    for 2x upscaling of all 139,451 extracted Grand Theft Auto IV textures.
    Shards the workload deterministically across eight notebooks so every
    session's raw outputs and outputs.zip stay comfortably under Kaggle's
    20 GB /kaggle/working/ disk cap and finish well inside the 12-hour limit.

Inputs:
    Optional --out-dir directory (defaults to <repo>/notebooks).

Outputs:
    <out-dir>/gta4-upscale-01-shard1.ipynb ... gta4-upscale-08-shard8.ipynb

Run:
    python scripts/build_kaggle_notebooks.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NUM_SHARDS = 8

WORKER_SCRIPT = r'''"""Dual-GPU worker script for 2x GTA IV texture upscaling.

Processes chunks claimed dynamically from a shared work-stealing cursor across
two T4 GPUs using spandrel models (native FP16 for MoSR/ESRGAN/SPAN, FP32
contiguous NCHW for RealPLKSR UI), with full normal-map layout handling
(RGB tangent, DXT5_NM 0G0A, RG0+Alpha), confidence-masked alpha bleed, per-axis
seamless wrap/reflect padding, area-bucketed batching, and cosine-feathered
tiling.
"""

from __future__ import annotations

import os

import argparse
import collections
import csv
import faulthandler
import fcntl
import gc
import json
import math
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import spandrel
import torch
import torch.nn.functional as F
from PIL import Image

NORMAL_NAME_RE = re.compile(
    r"(?:_n|_normal|_nrm|_norm)(?:_\d+|_[a-z])?$",
    re.IGNORECASE,
)
UI_PATH_TOKENS = (
    "buttons_360",
    "dancing",
    "frontend",
    "nitrohud",
    "hud",
    "font",
    "radar",
    "menu",
)
STALL_DUMP_SECONDS = 1200
PREFETCH_CHUNKS = 3


def wlog(log_file: Path, message: str) -> None:
    """Write a timestamped line to worker stdout and worker log file."""
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(status_file: Path, payload: dict[str, Any]) -> None:
    """Atomically write worker JSON status for the notebook supervisor."""
    tmp = status_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(status_file)


def load_image_rgba(
    path: Path,
    pixel_format: str = "",
) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Load an image as uint8 RGB plus optional uint8 alpha and grayscale flag."""
    is_l8 = pixel_format.upper() == "L8"
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        with Image.open(path) as pil_img:
            arr = np.array(pil_img.convert("RGBA"))
            rgb = arr[:, :, :3]
            alpha = arr[:, :, 3]
            if int(alpha.min()) == 255:
                return rgb, None, is_l8
            return rgb, alpha, False

    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return rgb, None, True
    if img.shape[2] == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return rgb, None, is_l8
    if img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        alpha = rgba[:, :, 3]
        rgb = rgba[:, :, :3]
        if int(alpha.min()) == 255:
            return rgb, None, is_l8
        return rgb, alpha, False

    rgb = img[:, :, :3]
    return rgb, None, is_l8


def is_debug_checkerboard(rgb: np.ndarray, alpha: np.ndarray | None) -> bool:
    """Detect synthetic 32x32/64x64 green-magenta debug placeholder checkerboards."""
    if alpha is not None or min(rgb.shape[:2]) > 64:
        return False
    green = (rgb[:, :, 0] <= 2) & (rgb[:, :, 1] >= 253) & (rgb[:, :, 2] <= 2)
    magenta = (rgb[:, :, 0] >= 253) & (rgb[:, :, 1] <= 2) & (rgb[:, :, 2] >= 253)
    gray = (
        (np.abs(rgb[:, :, 0].astype(np.int16) - 128) <= 2)
        & (np.abs(rgb[:, :, 1].astype(np.int16) - 128) <= 2)
        & (np.abs(rgb[:, :, 2].astype(np.int16) - 128) <= 2)
    )
    return bool(green.any() and magenta.any() and np.all(green | magenta | gray))


def detect_normal_mode(
    texture_name: str,
    rgb: np.ndarray,
    alpha: np.ndarray | None,
) -> str:
    """Classify normal-map layout: rgb_tangent, dxt5_nm_0g0a, rg0_alpha, or none."""
    if not NORMAL_NAME_RE.search(texture_name):
        return "none"

    if alpha is not None:
        r_max = int(rgb[:, :, 0].max())
        b_max = int(rgb[:, :, 2].max())
        g_med = float(np.median(rgb[:, :, 1]))
        if r_max <= 12 and b_max <= 12 and 32.0 <= g_med <= 224.0:
            return "dxt5_nm_0g0a"

    r_i = rgb[:, :, 0].astype(np.int16)
    g_i = rgb[:, :, 1].astype(np.int16)
    b_i = rgb[:, :, 2].astype(np.int16)
    chroma_diff = float(np.abs(r_i - g_i).mean() + np.abs(g_i - b_i).mean())
    if chroma_diff <= 6.0:
        return "none"

    if alpha is not None:
        r_med = float(np.median(rgb[:, :, 0]))
        g_med = float(np.median(rgb[:, :, 1]))
        b_med = float(np.median(rgb[:, :, 2]))
        if b_med <= 32.0 and 48.0 <= r_med <= 208.0 and 48.0 <= g_med <= 208.0:
            return "rg0_alpha"

    b_med = float(np.median(rgb[:, :, 2]))
    r_mean = float(rgb[:, :, 0].mean())
    g_mean = float(rgb[:, :, 1].mean())
    b_mean = float(rgb[:, :, 2].mean())
    if b_med >= 145.0 and b_mean > (r_mean + 8.0) and b_mean > (g_mean + 8.0):
        vec = rgb.astype(np.float32) / 127.5 - 1.0
        lengths = np.sqrt(np.sum(vec * vec, axis=-1))
        med_len = float(np.median(lengths))
        if 0.65 <= med_len <= 1.35:
            return "rgb_tangent"
    return "none"


def is_ui_texture(container_vpath: str, fmt: str, normal_mode: str) -> bool:
    """Route only genuine uncompressed UI/HUD/frontend assets to ui_2x."""
    if normal_mode != "none" or fmt not in ("BGRA", "B8G8R8A8"):
        return False
    low = container_vpath.lower()
    return any(tok in low for tok in UI_PATH_TOKENS)


def bleed_rgb_into_transparent(
    rgb: np.ndarray,
    alpha: np.ndarray,
    passes: int = 6,
) -> np.ndarray:
    """Extrapolate high-alpha interior RGB into alpha == 0 pixels to prevent halos."""
    if int(alpha.min()) > 0:
        return rgb
    seed = alpha >= 64
    if not bool(seed.any()):
        seed = alpha > 0
    if not bool(seed.any()):
        return rgb
    mask = seed.astype(np.float32)
    work = rgb.astype(np.float32) * mask[:, :, None]
    for _ in range(passes):
        if float(mask.min()) > 0.0:
            break
        sum_rgb = cv2.blur(work, (3, 3), borderType=cv2.BORDER_REPLICATE)
        sum_w = cv2.blur(mask, (3, 3), borderType=cv2.BORDER_REPLICATE)
        fill = (mask == 0.0) & (sum_w > 1e-6)
        if not np.any(fill):
            break
        work[fill] = sum_rgb[fill] / sum_w[fill, None]
        mask[fill] = 1.0
    bled = np.clip(np.round(work), 0, 255).astype(np.uint8)
    return np.where(alpha[:, :, None] > 0, rgb, bled)


def detect_pad_axes(img: np.ndarray, pad: int = 16) -> tuple[int, int, str]:
    """Choose independent vertical and horizontal wrap vs reflect padding modes."""
    h, w = img.shape[:2]
    if min(h, w) <= pad:
        return cv2.BORDER_REPLICATE, cv2.BORDER_REPLICATE, "replicate"
    tb_diff = float(np.abs(img[0].astype(np.int16) - img[-1].astype(np.int16)).mean())
    lr_diff = float(
        np.abs(img[:, 0].astype(np.int16) - img[:, -1].astype(np.int16)).mean()
    )
    tb_wrap = tb_diff < 12.0
    lr_wrap = lr_diff < 12.0
    v_mode = cv2.BORDER_WRAP if tb_wrap else cv2.BORDER_REFLECT_101
    h_mode = cv2.BORDER_WRAP if lr_wrap else cv2.BORDER_REFLECT_101
    if tb_wrap and lr_wrap:
        label = "wrap"
    elif tb_wrap:
        label = "wrap_v"
    elif lr_wrap:
        label = "wrap_h"
    else:
        label = "reflect"
    return v_mode, h_mode, label


def apply_pad_axes(
    img: np.ndarray,
    pad: int,
    v_mode: int,
    h_mode: int,
) -> np.ndarray:
    """Pad top/bottom with v_mode and left/right with h_mode."""
    if v_mode == h_mode:
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, v_mode)
    vp = cv2.copyMakeBorder(img, pad, pad, 0, 0, v_mode)
    return cv2.copyMakeBorder(vp, 0, 0, pad, pad, h_mode)


def make_feather_mask(
    tile_h: int,
    tile_w: int,
    overlap: int,
    device: torch.device,
    feather_y: bool = True,
    feather_x: bool = True,
) -> torch.Tensor:
    """Create a smooth raised-cosine 2D blending window for overlap tiling."""
    wy = torch.ones(tile_h, dtype=torch.float32, device=device)
    wx = torch.ones(tile_w, dtype=torch.float32, device=device)
    if overlap > 0:
        t = torch.linspace(0.0, math.pi, overlap, dtype=torch.float32, device=device)
        ramp = torch.clamp(0.5 - 0.5 * torch.cos(t), min=1e-3)
        if feather_y and tile_h > 2 * overlap:
            wy[:overlap] = ramp
            wy[-overlap:] = torch.flip(ramp, dims=[0])
        if feather_x and tile_w > 2 * overlap:
            wx[:overlap] = ramp
            wx[-overlap:] = torch.flip(ramp, dims=[0])
    return (wy[:, None] * wx[None, :])[None, None, :, :]


def model_exec_spec(
    model_desc: spandrel.ImageModelDescriptor,
) -> tuple[torch.dtype, torch.memory_format]:
    """Return the target tensor dtype and memory format for a loaded model."""
    p = next(model_desc.model.parameters())
    dtype = p.dtype
    mem_fmt = (
        torch.channels_last
        if dtype == torch.float16
        else torch.contiguous_format
    )
    return dtype, mem_fmt


def run_tiled(
    model_desc: spandrel.ImageModelDescriptor,
    tensor_bchw: torch.Tensor,
    tile_size: int,
    overlap: int,
    tile_batch: int = 4,
) -> torch.Tensor:
    """Run batched cosine-feathered overlapping tile inference on (1, 3, H, W)."""
    _, c, h, w = tensor_bchw.shape
    scale = model_desc.scale
    device = tensor_bchw.device
    dtype, mem_fmt = model_exec_spec(model_desc)
    out_acc = torch.zeros(
        (1, c, h * scale, w * scale),
        dtype=torch.float32,
        device=device,
    )
    weight_acc = torch.zeros(
        (1, 1, h * scale, w * scale),
        dtype=torch.float32,
        device=device,
    )

    step = max(32, tile_size - overlap)
    ys = list(range(0, max(1, h - tile_size + 1), step))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), step))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    feather_y = len(ys) > 1
    feather_x = len(xs) > 1
    coords = []
    for y0 in ys:
        y1 = min(h, y0 + tile_size)
        for x0 in xs:
            x1 = min(w, x0 + tile_size)
            coords.append((y0, y1, x0, x1))

    mask_cache: dict[tuple[int, int], torch.Tensor] = {}

    def get_mask(mh: int, mw: int) -> torch.Tensor:
        key = (mh, mw)
        cached = mask_cache.get(key)
        if cached is None:
            cached = make_feather_mask(
                mh,
                mw,
                overlap * scale,
                device,
                feather_y=feather_y,
                feather_x=feather_x,
            )
            mask_cache[key] = cached
        return cached

    grouped: dict[tuple[int, int], list[tuple[int, int, int, int]]] = (
        collections.defaultdict(list)
    )
    for box in coords:
        y0, y1, x0, x1 = box
        grouped[(y1 - y0, x1 - x0)].append(box)

    for (ph, pw), boxes in grouped.items():
        idx = 0
        cur_bs = max(1, tile_batch)
        while idx < len(boxes):
            sub_boxes = boxes[idx : idx + cur_bs]
            batch_in = torch.cat(
                [tensor_bchw[:, :, y0:y1, x0:x1] for y0, y1, x0, x1 in sub_boxes],
                dim=0,
            ).to(dtype=dtype, memory_format=mem_fmt)
            oom = False
            try:
                with torch.inference_mode():
                    preds = model_desc(batch_in).float()
                mask = get_mask(ph * scale, pw * scale)
                for b_i, (y0, y1, x0, x1) in enumerate(sub_boxes):
                    oy0, oy1 = y0 * scale, y1 * scale
                    ox0, ox1 = x0 * scale, x1 * scale
                    out_acc[:, :, oy0:oy1, ox0:ox1] += preds[b_i : b_i + 1] * mask
                    weight_acc[:, :, oy0:oy1, ox0:ox1] += mask
                idx += len(sub_boxes)
            except torch.cuda.OutOfMemoryError:
                if cur_bs == 1:
                    raise
                oom = True
            if oom:
                del batch_in
                gc.collect()
                torch.cuda.empty_cache()
                cur_bs = max(1, cur_bs // 2)

    return torch.clamp(out_acc / torch.clamp(weight_acc, min=1e-6), 0.0, 1.0)


def run_tiled_safe(
    model_desc: spandrel.ImageModelDescriptor,
    tensor_bchw: torch.Tensor,
    tile_size: int,
    overlap: int,
    tile_batch: int = 4,
) -> torch.Tensor:
    """Run tiled inference with stepped tile-size reduction on CUDA OOM."""
    candidates = []
    for sz in (tile_size, max(128, tile_size // 2), 128, 96):
        if sz not in candidates:
            candidates.append(sz)
    last_exc: Exception | None = None
    for sz in candidates:
        tb = tile_batch if sz == tile_size else max(1, tile_batch // 2)
        try:
            return run_tiled(
                model_desc,
                tensor_bchw,
                tile_size=sz,
                overlap=overlap,
                tile_batch=tb,
            )
        except torch.cuda.OutOfMemoryError as exc:
            last_exc = exc
            gc.collect()
            torch.cuda.empty_cache()
    assert last_exc is not None
    raise last_exc


def run_model_batch(
    model_desc: spandrel.ImageModelDescriptor,
    tensors: torch.Tensor,
    tile_threshold: int,
    tile_size: int,
    overlap: int,
    tile_batch: int = 4,
) -> torch.Tensor:
    """Run a same-shape BCHW batch on GPU, returning a single BCHW tensor."""
    bs, _, h, w = tensors.shape
    dtype, mem_fmt = model_exec_spec(model_desc)
    if max(h, w) > tile_threshold:
        outs = [
            run_tiled_safe(
                model_desc,
                tensors[i : i + 1],
                tile_size=tile_size,
                overlap=overlap,
                tile_batch=tile_batch,
            )
            for i in range(bs)
        ]
        return torch.cat(outs, dim=0)

    batch = tensors.to(dtype=dtype, memory_format=mem_fmt)
    try:
        with torch.inference_mode():
            return model_desc(batch)
    except torch.cuda.OutOfMemoryError:
        del batch
        gc.collect()
        torch.cuda.empty_cache()
        outputs = []
        for i in range(bs):
            single = tensors[i : i + 1]
            try:
                with torch.inference_mode():
                    outputs.append(
                        model_desc(single.to(dtype=dtype, memory_format=mem_fmt))
                    )
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                outputs.append(
                    run_tiled_safe(
                        model_desc,
                        single,
                        tile_size=tile_size,
                        overlap=overlap,
                        tile_batch=tile_batch,
                    )
                )
        return torch.cat([o.float() for o in outputs], dim=0)


def batch_to_uint8_crop(
    sr2x_bchw: torch.Tensor,
    target_h: int,
    target_w: int,
    pad: int,
) -> np.ndarray:
    """Crop padded border on GPU and copy the whole batch to CPU uint8 BHWC once."""
    p2 = pad * 2
    cropped = sr2x_bchw[:, :, p2 : p2 + target_h, p2 : p2 + target_w].clamp(0.0, 1.0)
    bhwc = cropped.permute(0, 2, 3, 1)
    u8 = torch.clamp(torch.round(bhwc * 255.0), 0.0, 255.0).to(torch.uint8)
    return u8.contiguous().cpu().numpy()


def reconstruct_normal_batch_2x(
    sr4x_bchw: torch.Tensor,
    target_h: int,
    target_w: int,
    pad: int,
) -> np.ndarray:
    """Downscale batched 4x RG0 normals to 2x, crop, and unit-renormalize on GPU."""
    sr2x = F.interpolate(
        sr4x_bchw.float(),
        scale_factor=0.5,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    p2 = pad * 2
    cropped = sr2x[:, :, p2 : p2 + target_h, p2 : p2 + target_w].clamp(0.0, 1.0)
    nx = (cropped[:, 0] * 2.0 - 1.0).clamp(-1.0, 1.0)
    ny = (cropped[:, 1] * 2.0 - 1.0).clamp(-1.0, 1.0)
    nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=0.0))
    norm = torch.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx = nx / norm
    ny = ny / norm
    nz = nz / norm
    rgb = torch.stack([(nx + 1.0) * 0.5, (ny + 1.0) * 0.5, (nz + 1.0) * 0.5], dim=-1)
    u8 = torch.clamp(torch.round(rgb * 255.0), 0.0, 255.0).to(torch.uint8)
    return u8.contiguous().cpu().numpy()


def encode_and_save_png(
    args: tuple[Path, np.ndarray, np.ndarray | None, bool, int],
) -> tuple[str, int]:
    """Save RGB/RGBA/Gray PNG cleanly with cv2 and return (relpath, file_size)."""
    out_path, rgb, alpha, is_gray, compression = args
    if not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    if alpha is not None:
        h, w = rgb.shape[:2]
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb[:, :, 2]
        bgra[:, :, 1] = rgb[:, :, 1]
        bgra[:, :, 2] = rgb[:, :, 0]
        bgra[:, :, 3] = alpha
        ok, buf = cv2.imencode(
            ".png",
            bgra,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
    elif is_gray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ok, buf = cv2.imencode(
            ".png",
            gray,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
    else:
        bgr = rgb[:, :, ::-1]
        ok, buf = cv2.imencode(
            ".png",
            bgr,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
    if not ok:
        raise RuntimeError(f"cv2.imencode failed for {out_path}")
    raw = buf.tobytes()
    out_path.write_bytes(raw)
    return str(out_path), len(raw)


def load_models(
    weights_dir: Path,
    device: torch.device,
) -> dict[str, spandrel.ImageModelDescriptor]:
    """Load upscaling models onto GPU (native FP16 except FP32 contiguous ui_2x)."""
    loader = spandrel.ModelLoader(device=device)
    specs = {
        "game_2x": (weights_dir / "2xAoMR_mosr.pth", True),
        "ui_2x": (
            weights_dir / "2xPublic_realplksr_dysample_layernorm_real.safetensors",
            False,
        ),
        "normal_4x": (weights_dir / "4x-Normal-RG0-BC1.pth", True),
        "alpha_2x": (weights_dir / "2xNomosUni_span_multijpg.safetensors", True),
    }
    models: dict[str, spandrel.ImageModelDescriptor] = {}
    for key, (path, use_half) in specs.items():
        desc = loader.load_from_file(path)
        assert isinstance(desc, spandrel.ImageModelDescriptor), f"Bad model: {path}"
        desc.train(False)
        if use_half and desc.supports_half:
            desc.model.half().to(memory_format=torch.channels_last)
        else:
            desc.model.float().to(memory_format=torch.contiguous_format)
        models[key] = desc
    return models


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-file", type=Path, required=True)
    parser.add_argument("--cursor-file", type=Path, required=True)
    parser.add_argument("--total-shard-textures", type=int, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--results-csv", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--batch-map", type=str, required=True)
    parser.add_argument("--tile-size", type=int, default=544)
    parser.add_argument("--normal-tile-size", type=int, default=544)
    parser.add_argument("--overlap", type=int, default=24)
    parser.add_argument("--pad", type=int, default=16)
    parser.add_argument("--png-compression", type=int, default=4)
    parser.add_argument("--io-threads", type=int, default=3)
    parser.add_argument("--gpu-label", type=str, default="gpu0")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    faulthandler_handle = args.log_file.open("a", encoding="utf-8")
    faulthandler.enable(file=faulthandler_handle, all_threads=True)
    if (
        "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        and os.environ.get("GTA4_ALLOC_PROBED") != "1"
    ):
        ver_parts = torch.__version__.split("+", 1)[0].split(".")
        try:
            if (int(ver_parts[0]), int(ver_parts[1])) >= (2, 2):
                os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        except (IndexError, ValueError):
            pass
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    batch_map: dict[str, int] = json.loads(args.batch_map)
    chunks: list[list[dict[str, str]]] = json.loads(
        args.chunks_file.read_text(encoding="utf-8")
    )
    num_chunks = len(chunks)

    wlog(
        args.log_file,
        f"{args.gpu_label} starting on {torch.cuda.get_device_name(0)}, "
        f"chunks={num_chunks}, shard_total={args.total_shard_textures}, "
        f"io_threads={args.io_threads}",
    )
    models = load_models(args.weights_dir, device)
    wlog(args.log_file, f"{args.gpu_label} loaded 4 models into VRAM")

    def claim_next_chunk() -> list[dict[str, str]] | None:
        with args.cursor_file.open("r+", encoding="utf-8") as cf:
            fcntl.flock(cf.fileno(), fcntl.LOCK_EX)
            try:
                raw = cf.read().strip()
                idx = int(raw) if raw else 0
                if idx >= num_chunks:
                    return None
                cf.seek(0)
                cf.write(f"{idx + 1}\n")
                cf.truncate()
                cf.flush()
                return chunks[idx]
            finally:
                fcntl.flock(cf.fileno(), fcntl.LOCK_UN)

    def decode_row(row: dict[str, str]) -> dict[str, Any]:
        in_path = args.input_root / row["output_relpath"]
        try:
            fmt = row["pixel_format"].upper()
            rgb, alpha, is_gray = load_image_rgba(in_path, pixel_format=fmt)
            h, w = rgb.shape[:2]

            if is_debug_checkerboard(rgb, alpha):
                return {
                    "ok": True,
                    "row": row,
                    "h": h,
                    "w": w,
                    "is_gray": False,
                    "normal_mode": "none",
                    "model_key": "debug_nearest",
                    "pad_mode": "none",
                    "rgb_raw": rgb,
                    "padded_rgb": None,
                    "padded_alpha": None,
                }

            normal_mode = detect_normal_mode(row["texture_name"], rgb, alpha)
            if normal_mode == "dxt5_nm_0g0a":
                assert alpha is not None
                model_key = "normal_4x"
                rgb_in = np.zeros_like(rgb)
                rgb_in[:, :, 0] = alpha
                rgb_in[:, :, 1] = rgb[:, :, 1]
                alpha_for_2x = None
            elif normal_mode == "rg0_alpha":
                model_key = "normal_4x"
                rgb_in = rgb.copy()
                rgb_in[:, :, 2] = 0
                if alpha is not None:
                    rgb_in = bleed_rgb_into_transparent(rgb_in, alpha)
                alpha_for_2x = alpha
            elif normal_mode == "rgb_tangent":
                model_key = "normal_4x"
                rgb_in = rgb.copy()
                rgb_in[:, :, 2] = 0
                if alpha is not None:
                    rgb_in = bleed_rgb_into_transparent(rgb_in, alpha)
                alpha_for_2x = alpha
            elif is_ui_texture(row["container_vpath"], fmt, normal_mode):
                model_key = "ui_2x"
                rgb_in = (
                    bleed_rgb_into_transparent(rgb, alpha)
                    if alpha is not None
                    else rgb
                )
                alpha_for_2x = alpha
            else:
                model_key = "game_2x"
                rgb_in = (
                    bleed_rgb_into_transparent(rgb, alpha)
                    if alpha is not None
                    else rgb
                )
                alpha_for_2x = alpha

            v_mode, h_mode, pad_mode = detect_pad_axes(rgb_in, pad=args.pad)
            padded_rgb = apply_pad_axes(rgb_in, args.pad, v_mode, h_mode)
            padded_alpha = None
            if alpha_for_2x is not None:
                a3 = np.repeat(alpha_for_2x[:, :, None], 3, axis=2)
                padded_alpha = apply_pad_axes(a3, args.pad, v_mode, h_mode)

            return {
                "ok": True,
                "row": row,
                "h": h,
                "w": w,
                "is_gray": is_gray,
                "normal_mode": normal_mode,
                "model_key": model_key,
                "pad_mode": pad_mode,
                "padded_rgb": padded_rgb,
                "padded_alpha": padded_alpha,
            }
        except Exception as exc:
            return {
                "ok": False,
                "row": row,
                "h": int(row.get("height", 0) or 0),
                "w": int(row.get("width", 0) or 0),
                "error": str(exc),
            }

    start_time = time.time()
    last_log = start_time
    done = 0
    done_mpix = 0.0
    total_out_bytes = 0
    errors = 0
    results: list[dict[str, Any]] = []

    faulthandler.dump_traceback_later(
        STALL_DUMP_SECONDS,
        repeat=True,
        file=faulthandler_handle,
    )
    write_status(
        args.status_file,
        {
            "gpu": args.gpu_label,
            "done": 0,
            "mpix": 0.0,
            "rate_mpix_s": 0.0,
            "out_gb": 0.0,
            "vram_gb": 0.0,
            "errors": 0,
            "ts": time.time(),
        },
    )

    def stack_bchw(
        arrays: list[np.ndarray],
        dtype: torch.dtype,
        mem_fmt: torch.memory_format,
    ) -> torch.Tensor:
        batch_u8 = np.stack(arrays, axis=0)
        t = torch.from_numpy(batch_u8)
        if device.type == "cuda":
            t = t.pin_memory().to(device=device, non_blocking=True)
        t = t.permute(0, 3, 1, 2).to(dtype=dtype, memory_format=mem_fmt)
        return t * (1.0 / 255.0)

    def record_error(
        row: dict[str, str],
        w: int,
        h: int,
        model_key: str,
        normal_mode: str,
        has_alpha: bool,
        pad_mode: str,
        err_msg: str,
    ) -> None:
        nonlocal done, done_mpix, errors
        errors += 1
        rel = row["output_relpath"]
        wlog(args.log_file, f"{args.gpu_label} ERROR {rel}: {err_msg}")
        results.append(
            {
                "output_relpath": rel,
                "in_width": w,
                "in_height": h,
                "out_width": 0,
                "out_height": 0,
                "pixel_format": row["pixel_format"],
                "model_used": model_key,
                "is_normal": int(normal_mode != "none"),
                "normal_mode": normal_mode,
                "has_alpha": int(has_alpha),
                "pad_mode": pad_mode,
                "out_bytes": 0,
                "status": f"error: {err_msg}",
            }
        )
        done += 1
        done_mpix += (w * h) / 1e6

    def collect_one_save(fut: Any, it: dict[str, Any]) -> None:
        nonlocal done, done_mpix, total_out_bytes
        rel = it["row"]["output_relpath"]
        try:
            _, sz = fut.result(timeout=180)
            total_out_bytes += sz
            has_out_alpha = (
                it["padded_alpha"] is not None
                or it["normal_mode"] == "dxt5_nm_0g0a"
            )
            results.append(
                {
                    "output_relpath": rel,
                    "in_width": it["w"],
                    "in_height": it["h"],
                    "out_width": it["w"] * 2,
                    "out_height": it["h"] * 2,
                    "pixel_format": it["row"]["pixel_format"],
                    "model_used": it["model_key"],
                    "is_normal": int(it["normal_mode"] != "none"),
                    "normal_mode": it["normal_mode"],
                    "has_alpha": int(has_out_alpha),
                    "pad_mode": it["pad_mode"],
                    "out_bytes": sz,
                    "status": "ok",
                }
            )
            done += 1
            done_mpix += (it["w"] * it["h"]) / 1e6
        except Exception as exc:
            record_error(
                it["row"],
                it["w"],
                it["h"],
                it["model_key"],
                it["normal_mode"],
                it["padded_alpha"] is not None,
                it["pad_mode"],
                str(exc),
            )

    def maybe_log_progress(force: bool = False) -> None:
        nonlocal last_log
        now = time.time()
        if not force and now - last_log < 60:
            return
        elapsed = max(1e-3, now - start_time)
        rate_mpix = done_mpix / elapsed
        vram_gb = torch.cuda.max_memory_allocated(0) / 1e9
        wlog(
            args.log_file,
            f"{args.gpu_label} progress: {done} textures, "
            f"{done_mpix:.1f} in_mpix ({rate_mpix:.2f} MPix/s), "
            f"out={total_out_bytes / 1e9:.2f} GB, "
            f"peak_vram={vram_gb:.2f} GB, errors={errors}",
        )
        write_status(
            args.status_file,
            {
                "gpu": args.gpu_label,
                "done": done,
                "mpix": round(done_mpix, 2),
                "rate_mpix_s": round(rate_mpix, 3),
                "out_gb": round(total_out_bytes / 1e9, 3),
                "vram_gb": round(vram_gb, 2),
                "errors": errors,
                "ts": now,
            },
        )
        last_log = now

    try:
        with (
            ThreadPoolExecutor(max_workers=args.io_threads) as decode_pool,
            ThreadPoolExecutor(max_workers=args.io_threads) as save_pool,
        ):

            def decode_chunk(chunk_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
                return list(decode_pool.map(decode_row, chunk_rows))

            pending_saves: deque[tuple[Any, dict[str, Any]]] = deque()
            decode_queue: deque[Any] = deque()
            for _ in range(PREFETCH_CHUNKS):
                ch = claim_next_chunk()
                if ch is None:
                    break
                decode_queue.append(decode_pool.submit(decode_chunk, ch))

            while decode_queue:
                decoded_items = decode_queue.popleft().result(timeout=300)
                next_ch = claim_next_chunk()
                if next_ch is not None:
                    decode_queue.append(decode_pool.submit(decode_chunk, next_ch))

                by_model: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
                for item in decoded_items:
                    if not item["ok"]:
                        record_error(
                            item["row"],
                            item["w"],
                            item["h"],
                            "decode_error",
                            "none",
                            False,
                            "none",
                            item["error"],
                        )
                        continue
                    by_model[item["model_key"]].append(item)

                save_jobs = []
                for mkey, mitems in by_model.items():
                    if mkey == "debug_nearest":
                        for it in mitems:
                            th, tw = it["h"] * 2, it["w"] * 2
                            rgb_out = cv2.resize(
                                it["rgb_raw"],
                                (tw, th),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            out_path = args.output_root / it["row"]["output_relpath"]
                            save_jobs.append((it, out_path, rgb_out, None))
                        continue

                    model_desc = models[mkey]
                    is_norm_model = mkey == "normal_4x"
                    tsize = args.normal_tile_size if is_norm_model else args.tile_size
                    tile_b = max(
                        1,
                        batch_map.get(
                            f"n{tsize}" if is_norm_model else str(tsize), 4
                        ),
                    )
                    dtype, mem_fmt = model_exec_spec(model_desc)
                    try:
                        tensors = stack_bchw(
                            [it["padded_rgb"] for it in mitems],
                            dtype=dtype,
                            mem_fmt=mem_fmt,
                        )
                        preds = run_model_batch(
                            model_desc,
                            tensors,
                            tile_threshold=tsize,
                            tile_size=tsize,
                            overlap=args.overlap,
                            tile_batch=tile_b,
                        )
                        th0, tw0 = mitems[0]["h"] * 2, mitems[0]["w"] * 2
                        if is_norm_model:
                            rgb_batch = reconstruct_normal_batch_2x(
                                preds, th0, tw0, args.pad
                            )
                        else:
                            rgb_batch = batch_to_uint8_crop(
                                preds, th0, tw0, args.pad
                            )

                        alpha_items = [
                            it for it in mitems if it["padded_alpha"] is not None
                        ]
                        alpha_outs: dict[int, np.ndarray] = {}
                        if alpha_items:
                            a_desc = models["alpha_2x"]
                            a_dtype, a_fmt = model_exec_spec(a_desc)
                            a_tensors = stack_bchw(
                                [it["padded_alpha"] for it in alpha_items],
                                dtype=a_dtype,
                                mem_fmt=a_fmt,
                            )
                            a_tile_b = max(1, batch_map.get(str(args.tile_size), 4))
                            a_preds = run_model_batch(
                                a_desc,
                                a_tensors,
                                tile_threshold=args.tile_size,
                                tile_size=args.tile_size,
                                overlap=args.overlap,
                                tile_batch=a_tile_b,
                            )
                            a_batch = batch_to_uint8_crop(
                                a_preds, th0, tw0, args.pad
                            )
                            for idx_a, it in enumerate(alpha_items):
                                alpha_outs[id(it)] = a_batch[idx_a, :, :, 0]

                        for idx_m, it in enumerate(mitems):
                            arr = rgb_batch[idx_m]
                            nmode = it["normal_mode"]
                            a_out = alpha_outs.get(id(it))
                            if nmode == "dxt5_nm_0g0a":
                                rgb_out = np.zeros_like(arr)
                                rgb_out[:, :, 1] = arr[:, :, 1]
                                a_out = arr[:, :, 0]
                            elif nmode == "rg0_alpha":
                                rgb_out = arr.copy()
                                rgb_out[:, :, 2] = 0
                            else:
                                rgb_out = arr
                            out_path = args.output_root / it["row"]["output_relpath"]
                            save_jobs.append((it, out_path, rgb_out, a_out))
                    except Exception as exc:
                        for it in mitems:
                            record_error(
                                it["row"],
                                it["w"],
                                it["h"],
                                it["model_key"],
                                it["normal_mode"],
                                it["padded_alpha"] is not None,
                                it["pad_mode"],
                                f"inference: {exc}",
                            )

                for it, out_path, rgb_out, a_out in save_jobs:
                    gray_flag = it["is_gray"] and a_out is None
                    fut = save_pool.submit(
                        encode_and_save_png,
                        (out_path, rgb_out, a_out, gray_flag, args.png_compression),
                    )
                    pending_saves.append((fut, it))

                while pending_saves and (
                    len(pending_saves) >= 128 or pending_saves[0][0].done()
                ):
                    fut, it = pending_saves.popleft()
                    collect_one_save(fut, it)

                faulthandler.dump_traceback_later(
                    STALL_DUMP_SECONDS,
                    repeat=True,
                    file=faulthandler_handle,
                )
                maybe_log_progress()

            while pending_saves:
                fut, it = pending_saves.popleft()
                collect_one_save(fut, it)

            maybe_log_progress(force=True)
    finally:
        faulthandler.cancel_dump_traceback_later()
        faulthandler_handle.close()

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "output_relpath",
        "in_width",
        "in_height",
        "out_width",
        "out_height",
        "pixel_format",
        "model_used",
        "is_normal",
        "normal_mode",
        "has_alpha",
        "pad_mode",
        "out_bytes",
        "status",
    ]
    with args.results_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    elapsed = max(1e-3, time.time() - start_time)
    vram_gb = torch.cuda.max_memory_allocated(0) / 1e9
    write_status(
        args.status_file,
        {
            "gpu": args.gpu_label,
            "done": done,
            "mpix": round(done_mpix, 2),
            "rate_mpix_s": round(done_mpix / elapsed, 3),
            "out_gb": round(total_out_bytes / 1e9, 3),
            "vram_gb": round(vram_gb, 2),
            "errors": errors,
            "finished": True,
            "ts": time.time(),
        },
    )
    wlog(
        args.log_file,
        f"{args.gpu_label} finished {done} textures ({done_mpix:.1f} MPix) in "
        f"{elapsed / 60:.1f} min ({done_mpix / elapsed:.2f} MPix/s), "
        f"out={total_out_bytes / 1e9:.2f} GB, peak_vram={vram_gb:.2f} GB, "
        f"errors={errors}",
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_overview_markdown(shard_index: int, num_shards: int) -> str:
    """Create Cell 0 overview markdown for shard_index (0-based)."""
    part = shard_index + 1
    return f"""# GTA IV 2x Texture Upscaling (Part {part} of {num_shards})

## Goal

Upscale **Part {part} of {num_shards}** of the 139,451 extracted Grand Theft Auto IV
textures (`14,602.7` input megapixels, `17.74 GB` PNGs) by **2x** to maximize visual
quality using domain-matched super-resolution models.

## Why 8 Balanced Shards

- Kaggle limits `/kaggle/working/` persistent storage to roughly `19.5 to 20.9 GB`
  (`20 GB` nominal ceiling), and empirical Shard 1 and 2 runs showed that 2x PNG
  output per 1/8th shard is `~10.6 to 11.2 GB` (`~85 to 90 GB` across all 8 shards,
  roughly `4.8x` the `2.21 GB` input PNG size).
- Keeping `17,431` loose PNG files alongside `outputs.zip` exceeds both the `20 GB`
  working-disk cap (`~21.3 GB`) and Kaggle's `~500`-file Output tab limit.
- Splitting deterministically by cumulative input pixel area (LPT bin-packing on
  `manifest.csv`) gives **8 independent shards** of roughly `17,431` textures (`1,825.3`
  input megapixels, `7,301.4` output megapixels, `2.21 GB` input PNGs) each.
- Every shard is completely self-contained, verifies all outputs on disk, and in the
  final step cleans temporary weights/scripts and **moves** `upscaled-textures/assets/`
  into `/kaggle/working/outputs.zip` (unlinking each raw PNG after archiving and
  flushing). Peak `/kaggle/working/` usage stays around `~11 GB` (`~10 GB` headroom),
  and fewer than `30` files remain in the Output tab.

## Material-Aware Model Pipeline

1. **BC1/BC2/BC3/L8 Diffuse, Specular, and Mask Textures**: `2xAoMR_mosr` (`MoSR`,
   native 2x, `CC-BY-4.0`, native `.half()` `channels_last`), trained specifically on
   game textures degraded with BC1/DXT1 compression, dithering quantization, Gaussian
   blur, and multi-scale downsampling.
2. **Uncompressed UI / HUD / Frontend Textures**:
   `2xPublic_realplksr_dysample_layernorm_real` (`RealPLKSR + DySample + LayerNorm`,
   native 2x, `Apache-2.0`), restricted to UI/HUD/frontend containers and executed in
   **FP32 contiguous `NCHW`** to prevent FP16 overflow and `DySample` stride artifacts
   on extreme-contrast UI graphics. Synthetic 32x32/64x64 green-magenta placeholder
   checkerboards are upscaled with exact 2x nearest-neighbor preservation.
3. **Tangent-Space Normal Maps (`*_n`, `*_normal`, `*_nrm`, `*_norm`, layout-verified)**:
   Handles all three GTA IV encodings: standard RGB tangent (`B_med >= 145`), swizzled
   `BC3` `DXT5_NM` (`R=0, B=0, G=ny, A=nx`, re-swizzled on save), and `BC3`
   `RG0+Alpha` decal normals. Runs RG0 at 4x in native `.half()` with
   `4x-Normal-RG0-BC1` (`ESRGAN`, `CC0-1.0`), anti-aliased `0.5x` bicubic downscaling
   to 2x, and FP32 `Z = sqrt(max(0, 1 - nx^2 - ny^2))` unit-vector renormalization.
4. **Alpha Channels (`alpha < 255`)**: Confidence-masked neighbor RGB bleed dilation
   seeded from `alpha >= 64` into `alpha == 0` pixels before RGB upscaling (eliminating
   semi-transparent fringe halos), plus `2xNomosUni_span_multijpg` (`SPAN`, native 2x,
   `CC-BY-4.0`, native `.half()` `channels_last`) on `[A, A, A]`.
5. **Hardware Utilization, Dynamic Load Balancing, and Seams**: Per-axis seamless
   `wrap`/`reflect_101` padding synchronized across RGB and Alpha, area-bucketed
   batching up to `85%` T4 VRAM (`~13.3 GB`, including untiled `544x544` normals when
   VRAM permits), pinned async H2D + batched GPU-to-CPU transfers, dynamic `flock`
   work-stealing across both T4 GPUs, and raised-cosine overlap tiling.

## Hardware and Estimated Runtime

- **Target Hardware**: Kaggle **GPU T4 x2** (`2 x 16 GB VRAM`, native FP16 Tensor
  Cores for `MoSR`/`ESRGAN`/`SPAN`, FP32 contiguous for `RealPLKSR` UI), `4` CPU cores,
  `~31 GB` RAM.
- **Estimated Runtime (Part {part} of {num_shards})**: **25 to 45 minutes** per shard
  (including `1.3x` margin), well inside the 12-hour session limit (`BUDGET = 10.8 h`).
  Estimated total across all 8 shards: **3.5 to 6.0 GPU hours** against Kaggle's
  `~30 h/week` GPU quota.

## Output Layout (`/kaggle/working/`)

- `outputs.zip` (final archive containing `upscaled-textures/assets/...`, shard
  manifest, metrics, plots, and worker logs, available in the Output tab)
- `upscaled-textures/manifest_shard_{part:02d}.csv` (per-texture metadata and status)
- `plots/shard_{part:02d}_eda.png`, `_benchmark.png`, `_telemetry.png`, `_showcase.png`
- `metrics/shard_{part:02d}_benchmark.json`, `_summary.json`, `_verification.json`,
  and `_failures.json`
- `logs/notebook.log`, `logs/shard_{part:02d}_worker_gpu0.log`, `_worker_gpu1.log`
"""


def build_cells(shard_index: int, num_shards: int) -> list[Any]:
    """Construct the ordered list of markdown and code cells for one shard notebook."""
    part = shard_index + 1
    shard_tag = f"shard_{part:02d}"
    cells: list[Any] = []

    def add_pair(md: str, code: str) -> None:
        cells.append(new_markdown_cell(md.strip()))
        cells.append(new_code_cell(code.strip()))

    cells.append(
        new_markdown_cell(build_overview_markdown(shard_index, num_shards).strip())
    )

    # Section 1: Setup, Logging Helpers, and Hardware Check
    add_pair(
        """## 1. Setup, Logging Helpers, and Hardware Check

Probes whether the Kaggle PyTorch/CUDA runtime supports
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before initializing CUDA,
initializes `RUN_START` and `/kaggle/working/` output folders, defines `log`,
`heartbeat`, `progress`, and `guard` helpers so the saved Kaggle log never goes
silent, installs `spandrel==0.4.2` if missing, and asserts `GPU T4 x2`.""",
        r'''import os

import collections
import csv
import faulthandler
import gc
import json
import math
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

RUN_START = time.time()
WORK = Path("/kaggle/working")
LOGS = WORK / "logs"
PLOTS = WORK / "plots"
METRICS = WORK / "metrics"
WEIGHTS = WORK / "weights"
SRC_DIR = WORK / "src"
OUT_ROOT = WORK / "upscaled-textures"
for d in (LOGS, PLOTS, METRICS, WEIGHTS, SRC_DIR, OUT_ROOT):
    d.mkdir(parents=True, exist_ok=True)

_last_log = [RUN_START]
FAILURES = []


def log(message: str) -> None:
    """Write a timestamped line to stdout and /kaggle/working/logs/notebook.log."""
    _last_log[0] = time.time()
    mins = (_last_log[0] - RUN_START) / 60
    line = f"[{time.strftime('%H:%M:%S')} +{mins:.1f}m] {message}"
    print(line, flush=True)
    with (LOGS / "notebook.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


@contextmanager
def heartbeat(
    desc: str,
    status=None,
    quiet_seconds: int = 120,
    stall_seconds: int = 1200,
):
    """Log proof-of-life during long calls and dump stacks if progress stalls."""
    stop = threading.Event()
    start = time.time()

    def beat() -> None:
        last = status() if status else None
        changed = time.time()
        while not stop.wait(15):
            now = time.time()
            current = status() if status else None
            if current != last:
                last = current
                changed = now
            if now - _last_log[0] >= quiet_seconds:
                mins = (now - start) / 60
                tail = current or ""
                log(f"{desc}: still running after {mins:.1f} min {tail}".rstrip())
            if status and now - changed >= stall_seconds:
                with (LOGS / "stacks.log").open("a", encoding="utf-8") as handle:
                    ts = time.strftime("%H:%M:%S")
                    handle.write(f"\n=== {ts} {desc}: no progress ===\n")
                    handle.flush()
                    faulthandler.dump_traceback(file=handle, all_threads=True)
                mins = (now - changed) / 60
                log(f"WARNING {desc}: no progress for {mins:.0f} min, stacks saved")
                changed = now

    thread = threading.Thread(target=beat, daemon=True)
    log(f"{desc}: started")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        log(f"{desc}: finished in {(time.time() - start) / 60:.1f} min")


def progress(iterable, desc: str, total=None, log_fraction: float = 0.1):
    """Wrap tqdm with periodic stdout log lines and a stall-detecting heartbeat."""
    from tqdm.auto import tqdm

    if total is None and hasattr(iterable, "__len__"):
        total = len(iterable)
    step = max(1, math.ceil(total * log_fraction)) if total else None
    done = [0]
    start = time.time()
    with heartbeat(desc, status=lambda: f"({done[0]}/{total or '?'} done)"):
        for item in tqdm(iterable, total=total, desc=desc):
            yield item
            done[0] += 1
            if step and done[0] % step == 0:
                elapsed = time.time() - start
                eta = (total - done[0]) * elapsed / done[0]
                log(
                    f"{desc}: {done[0]}/{total} in {elapsed / 60:.1f} min, "
                    f"ETA {eta / 60:.1f} min"
                )


@contextmanager
def guard(name: str):
    """Log exceptions in post-GPU analysis stages so outputs.zip always runs."""
    try:
        yield
    except Exception as exc:
        tb = traceback.format_exc()
        FAILURES.append({"stage": name, "error": str(exc), "traceback": tb})
        log(f"ERROR in guarded stage '{name}': {exc}\n{tb}")


log("Installing spandrel==0.4.2 if needed")
try:
    import spandrel  # noqa: F401

    log(f"spandrel already installed: {spandrel.__version__}")
except ImportError:
    with heartbeat("Installing spandrel==0.4.2"):
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "spandrel==0.4.2"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pip install spandrel failed: {proc.stderr[-1500:]}")
    import spandrel

    log(f"Installed spandrel {spandrel.__version__}")

def configure_cuda_alloc() -> str | None:
    """Enable expandable_segments only when the installed PyTorch/CUDA supports it."""
    probe = "\n".join(
        [
            "import os, torch",
            "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'",
            "if torch.cuda.is_available():",
            "    torch.cuda.get_device_properties(0)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode == 0:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        return "expandable_segments:True"
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    return None


with heartbeat("Probing CUDA allocator"):
    CUDA_ALLOC_CONF = configure_cuda_alloc()

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

gpu_count = torch.cuda.device_count()
cpu_count = os.cpu_count() or 2
disk_free_gb = shutil.disk_usage(WORK).free / 1e9
mem_total_gb = 0.0
mem_avail_gb = 0.0
if Path("/proc/meminfo").exists():
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    for line in meminfo.splitlines():
        if line.startswith("MemTotal:"):
            mem_total_gb = int(line.split()[1]) / 1e6
        elif line.startswith("MemAvailable:"):
            mem_avail_gb = int(line.split()[1]) / 1e6

log(
    f"Runtime: Python {sys.version.split()[0]}, PyTorch {torch.__version__}, "
    f"CUDA {torch.version.cuda}, alloc_conf={CUDA_ALLOC_CONF or 'default'}"
)
log(
    f"Hardware: {gpu_count} GPU(s), {cpu_count} CPU(s), "
    f"RAM={mem_avail_gb:.1f}/{mem_total_gb:.1f} GB free, "
    f"/kaggle/working free={disk_free_gb:.2f} GB"
)
for idx in range(gpu_count):
    props = torch.cuda.get_device_properties(idx)
    vram = props.total_memory / 1e9
    log(
        f"  GPU {idx}: {props.name}, VRAM={vram:.2f} GB, "
        f"CC={props.major}.{props.minor}"
    )

assert gpu_count == 2, (
    f"Expected 2 GPUs (Kaggle GPU T4 x2), found {gpu_count}. "
    "Select 'GPU T4 x2' under Notebook Settings -> Accelerator and rerun."
)
assert disk_free_gb >= 12.0, f"Low free space in /kaggle/working: {disk_free_gb:.2f} GB"
''',
    )

    # Section 2: Configuration and Runtime Budget
    add_pair(
        f"""## 2. Configuration and Runtime Budget

Defines the deterministic shard parameters (`SHARD_INDEX = {shard_index}`,
`NUM_SHARDS = {num_shards}`, `SHARD_TAG = "{shard_tag}"`), verified model download
URLs and byte sizes, tiling and padding hyperparameters (`TILE_SIZE = 544`,
`NORMAL_TILE_SIZE = 544`, `PNG_COMPRESSION = 4`), and the 12-hour Kaggle session
budget (`MARGIN = max(45 min, 10% of limit)` giving `BUDGET = 10.8 h`).""",
        f"""SEED = 42
SHARD_INDEX = {shard_index}
NUM_SHARDS = {num_shards}
SHARD_TAG = "{shard_tag}"

SESSION_LIMIT_SEC = 12 * 3600
MARGIN_SEC = max(45 * 60, int(0.10 * SESSION_LIMIT_SEC))
BUDGET_SEC = SESSION_LIMIT_SEC - MARGIN_SEC
RESERVE_POST_SEC = 15 * 60

TILE_SIZE = 544
NORMAL_TILE_SIZE = 544
TILE_OVERLAP = 24
SEAM_PAD = 16
PNG_COMPRESSION = 4

MODEL_REGISTRY = {{
    "game_2x": {{
        "filename": "2xAoMR_mosr.pth",
        "url": (
            "https://github.com/Phhofm/models/releases/download/"
            "2xAoMR_mosr/2xAoMR_mosr.pth"
        ),
        "expected_bytes": 17121346,
        "license": "CC-BY-4.0",
        "role": "BC1/BC2/BC3/L8 game textures (native 2x MoSR)",
    }},
    "ui_2x": {{
        "filename": "2xPublic_realplksr_dysample_layernorm_real.safetensors",
        "url": (
            "https://github.com/Phhofm/models/releases/download/"
            "2xPublic_realplksr_dysample_layernorm_real/"
            "2xPublic_realplksr_dysample_layernorm_real.safetensors"
        ),
        "expected_bytes": 29510000,
        "min_bytes": 28000000,
        "license": "Apache-2.0",
        "role": "Uncompressed BGRA/B8G8R8A8 UI textures (RealPLKSR-DySample-LN)",
    }},
    "normal_4x": {{
        "filename": "4x-Normal-RG0-BC1.pth",
        "url": (
            "https://raw.githubusercontent.com/RunDevelopment/rundev-models/"
            "main/normals/4x-Normal-RG0-BC1.pth"
        ),
        "expected_bytes": 66960000,
        "min_bytes": 65000000,
        "license": "CC0-1.0",
        "role": "BC1 normal maps (RG0 4x ESRGAN -> 0.5x -> tangent renormalization)",
    }},
    "alpha_2x": {{
        "filename": "2xNomosUni_span_multijpg.safetensors",
        "url": (
            "https://github.com/Phhofm/models/releases/download/"
            "2xNomosUni_span_multijpg/2xNomosUni_span_multijpg.safetensors"
        ),
        "expected_bytes": 4460000,
        "min_bytes": 4000000,
        "license": "CC-BY-4.0",
        "role": "Alpha mask upscaling after RGB bleed dilation (native 2x SPAN)",
    }},
}}

# Optional explicit override if multiple datasets are attached
INPUT_DATASET_OVERRIDE = None

log(
    f"Config ready: {{SHARD_TAG}} ({{SHARD_INDEX + 1}}/{{NUM_SHARDS}}), "
    f"BUDGET={{BUDGET_SEC / 3600:.2f}} h, TILE_SIZE={{TILE_SIZE}}, "
    f"SEAM_PAD={{SEAM_PAD}}"
)
""",
    )

    # Section 3: Data Discovery and Balanced Sharding
    add_pair(
        """## 3. Data Discovery and Balanced LPT Sharding

Locates the attached GTA IV extracted-textures dataset under `/kaggle/input/`, loads
`manifest.csv` (or falls back to scanning PNG dimensions if omitted), assigns every
texture deterministically to one of the 8 shards using LPT bin-packing by input pixel
count so every shard has identical pixel load, and verifies input PNGs on disk.""",
        r'''import re


def find_input_root(override=None) -> tuple[Path, Path | None]:
    """Discover the attached extracted-textures root with a shallow BFS (no assets walk)."""
    if override is not None:
        root = Path(override)
        manifest = root / "manifest.csv"
        return root, manifest if manifest.exists() else None

    kaggle_input = Path("/kaggle/input")
    assert kaggle_input.exists(), (
        "/kaggle/input does not exist. Attach the extracted-textures dataset."
    )

    skip_dirs = {"assets", "logs", "plots", "metrics", "__pycache__"}
    queue = collections.deque([(kaggle_input, 0)])
    fallback_assets = []
    while queue:
        cur, depth = queue.popleft()
        mpath = cur / "manifest.csv"
        if mpath.is_file() and (cur / "assets").is_dir():
            return cur, mpath
        if (cur / "assets").is_dir():
            fallback_assets.append(cur)
        if depth >= 5:
            continue
        try:
            children = sorted(p for p in cur.iterdir() if p.is_dir())
        except OSError:
            continue
        for child in children:
            if child.name not in skip_dirs and not child.name.startswith("."):
                queue.append((child, depth + 1))

    if fallback_assets:
        return fallback_assets[0], None

    raise FileNotFoundError(
        "Could not locate extracted-textures/assets under /kaggle/input/. "
        "Attach the dataset containing assets/ and manifest.csv."
    )


def scan_png_manifest(input_root: Path) -> list[dict[str, str]]:
    """Fallback scanner when manifest.csv is absent from the Kaggle dataset."""
    rows = []
    pngs = sorted((input_root / "assets").rglob("*.png"))
    for p in progress(pngs, "Scanning PNG headers"):
        with Image.open(p) as im:
            w, h = im.size
        rel = p.relative_to(input_root).as_posix()
        vpath = p.parent.relative_to(input_root / "assets").as_posix()
        rows.append(
            {
                "source_kind": "scanned",
                "container_vpath": str(vpath),
                "texture_name": p.stem,
                "width": str(w),
                "height": str(h),
                "pixel_format": "BGRA" if p.suffix.lower() == ".png" else "BC1",
                "mip_levels": "1",
                "output_relpath": rel,
            }
        )
    return rows


with heartbeat("Discovering input dataset and assigning shard"):
    INPUT_ROOT, MANIFEST_PATH = find_input_root(INPUT_DATASET_OVERRIDE)
    if MANIFEST_PATH is not None:
        with MANIFEST_PATH.open(encoding="utf-8", newline="") as handle:
            ALL_ROWS = list(csv.DictReader(handle))
        log(f"Loaded {len(ALL_ROWS)} manifest rows from {MANIFEST_PATH}")
    else:
        ALL_ROWS = scan_png_manifest(INPUT_ROOT)
        log(f"Scanned {len(ALL_ROWS)} PNGs directly from {INPUT_ROOT}")

# Deterministic LPT bin-packing by input pixels, tie-broken by output_relpath
indexed_items = sorted(
    ALL_ROWS,
    key=lambda r: (-(int(r["width"]) * int(r["height"])), r["output_relpath"]),
)
shard_loads = [0] * NUM_SHARDS
shard_buckets = [[] for _ in range(NUM_SHARDS)]
for row in indexed_items:
    px = int(row["width"]) * int(row["height"])
    target = min(range(NUM_SHARDS), key=lambda k: shard_loads[k])
    shard_loads[target] += px
    shard_buckets[target].append(row)

SHARD_ROWS = sorted(shard_buckets[SHARD_INDEX], key=lambda r: r["output_relpath"])
shard_in_mpix = sum(int(r["width"]) * int(r["height"]) for r in SHARD_ROWS) / 1e6
shard_out_mpix = shard_in_mpix * 4.0

def check_input_file(relpath: str) -> int:
    p = INPUT_ROOT / relpath
    return p.stat().st_size if p.is_file() else -1


missing = 0
shard_in_bytes = 0
relpaths = [row["output_relpath"] for row in SHARD_ROWS]
with ThreadPoolExecutor(max_workers=8) as verify_pool:
    for sz in progress(
        verify_pool.map(check_input_file, relpaths, chunksize=128),
        "Verifying shard input files",
        total=len(relpaths),
    ):
        if sz < 0:
            missing += 1
        else:
            shard_in_bytes += sz

assert missing == 0, f"{missing} input PNGs missing under {INPUT_ROOT}"

SHARD_MANIFEST_PATH = METRICS / f"{SHARD_TAG}_input_manifest.csv"
with SHARD_MANIFEST_PATH.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(SHARD_ROWS[0].keys()))
    writer.writeheader()
    writer.writerows(SHARD_ROWS)

log(
    f"Shard {SHARD_INDEX + 1}/{NUM_SHARDS} verified: {len(SHARD_ROWS)} textures, "
    f"{shard_in_mpix:.1f} in_mpix -> {shard_out_mpix:.1f} out_mpix (2x), "
    f"input_size={shard_in_bytes / 1e9:.2f} GB"
)
''',
    )

    # Section 4: Exploratory Data Analysis and Plots
    add_pair(
        """## 4. Exploratory Data Analysis and Plots

Analyzes the resolution distribution, pixel format breakdown, inferred texture roles
(normal candidates, specular candidates, alpha-bearing, uncompressed UI), and global
8-shard load balance, then saves `plots/{shard_tag}_eda.png` and displays it inline.""",
        r"""NORMAL_CAND_RE = re.compile(
    r"(?:_n|_normal|_nrm|_norm)(?:_\d+|_[a-z])?$",
    re.IGNORECASE,
)
SPEC_CAND_RE = re.compile(
    r"(?:_s|_spec|_specular)(?:_\d+|_[a-z])?$",
    re.IGNORECASE,
)

with guard("eda_plots"):
    df_all = pd.DataFrame(ALL_ROWS)
    df_all["width"] = df_all["width"].astype(int)
    df_all["height"] = df_all["height"].astype(int)
    df_all["mpix"] = (df_all["width"] * df_all["height"]) / 1e6

    df_shard = pd.DataFrame(SHARD_ROWS)
    df_shard["width"] = df_shard["width"].astype(int)
    df_shard["height"] = df_shard["height"].astype(int)
    df_shard["mpix"] = (df_shard["width"] * df_shard["height"]) / 1e6
    df_shard["max_dim"] = df_shard[["width", "height"]].max(axis=1)

    def infer_role(row) -> str:
        name = str(row["texture_name"])
        fmt = str(row["pixel_format"]).upper()
        if NORMAL_CAND_RE.search(name):
            return "Normal candidate"
        if SPEC_CAND_RE.search(name):
            return "Specular candidate"
        if fmt in ("BGRA", "B8G8R8A8"):
            return "Uncompressed UI/BGRA"
        if fmt in ("BC2", "BC3"):
            return "Alpha BC2/BC3"
        return "Diffuse/Other BC1"

    df_shard["role"] = df_shard.apply(infer_role, axis=1)
    role_counts = df_shard["role"].value_counts()
    fmt_counts = df_shard["pixel_format"].value_counts()
    dims = df_shard["width"].astype(str) + "x" + df_shard["height"].astype(str)
    dim_counts = dims.value_counts().head(10)

    log(f"Shard role breakdown: {role_counts.to_dict()}")
    log(f"Shard pixel formats: {fmt_counts.to_dict()}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    title = (
        f"GTA IV Texture Shard {SHARD_INDEX + 1}/{NUM_SHARDS} EDA "
        f"({len(df_shard):,} textures)"
    )
    fig.suptitle(title, fontsize=14)

    dim_counts.sort_values().plot(kind="barh", ax=axes[0, 0], color="#2b6cb0")
    axes[0, 0].set_title("Top 10 Input Resolutions in Shard")
    axes[0, 0].set_xlabel("Texture count")

    role_counts.sort_values().plot(kind="barh", ax=axes[0, 1], color="#2f855a")
    axes[0, 1].set_title("Texture Material Categories")
    axes[0, 1].set_xlabel("Texture count")

    fmt_counts.plot(kind="bar", ax=axes[1, 0], color="#805ad5")
    axes[1, 0].set_title("Source Pixel Formats")
    axes[1, 0].set_ylabel("Texture count")
    axes[1, 0].tick_params(axis="x", rotation=30)

    shard_mpix_vals = [v / 1e6 for v in shard_loads]
    colors = ["#dd6b20" if i == SHARD_INDEX else "#718096" for i in range(NUM_SHARDS)]
    axes[1, 1].bar(
        [f"S{i + 1}" for i in range(NUM_SHARDS)],
        shard_mpix_vals,
        color=colors,
    )
    axes[1, 1].set_title("Balanced Input MPix Across All 8 Shards")
    axes[1, 1].set_ylabel("Input Megapixels")

    plt.tight_layout()
    eda_plot = PLOTS / f"{SHARD_TAG}_eda.png"
    fig.savefig(eda_plot, dpi=150)
    plt.show()
    plt.close(fig)
    log(f"Saved EDA plot to {eda_plot}")
""",
    )

    # Section 5: Model Download and Verification
    add_pair(
        """## 5. Model Download and Verification

Downloads the four pretrained `spandrel`-compatible models (`2xAoMR_mosr`,
`2xPublic_realplksr_dysample_layernorm_real`, `4x-Normal-RG0-BC1`, and
`2xNomosUni_span_multijpg`) into `/kaggle/working/weights/` with byte-size checks,
then inspects each model's architecture, scale factor, and FP16 support.""",
        r'''import urllib.request


def download_file(
    url: str,
    dst: Path,
    min_bytes: int,
    exact_bytes: int | None = None,
) -> None:
    """Download a model checkpoint with streaming progress and byte-size checks."""
    if dst.exists():
        sz = dst.stat().st_size
        exact_ok = exact_bytes is not None and sz == exact_bytes
        min_ok = exact_bytes is None and sz >= min_bytes
        if exact_ok or min_ok:
            log(f"Using cached model {dst.name} ({sz / 1e6:.2f} MB)")
            return
        dst.unlink()

    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "gta4-texture-pipeline"})
    with heartbeat(f"Downloading {dst.name}"):
        for attempt in range(1, 4):
            try:
                if tmp.exists():
                    tmp.unlink()
                with (
                    urllib.request.urlopen(req, timeout=180) as resp,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                break
            except Exception as exc:
                if tmp.exists():
                    tmp.unlink()
                if attempt == 3:
                    raise
                wait_s = 2 * attempt
                log(f"Download retry {attempt}/3 for {dst.name} after error: {exc}")
                time.sleep(wait_s)
    tmp.replace(dst)
    sz = dst.stat().st_size
    assert sz >= min_bytes, f"Downloaded {dst.name} too small: {sz} bytes"
    if exact_bytes is not None:
        assert sz == exact_bytes, f"Unexpected size for {dst.name}: {sz}"
    log(f"Downloaded {dst.name} ({sz / 1e6:.2f} MB)")


MODEL_PATHS = {}
for key, meta in MODEL_REGISTRY.items():
    dst = WEIGHTS / meta["filename"]
    min_b = meta.get("min_bytes", meta["expected_bytes"])
    exact_b = meta["expected_bytes"] if "min_bytes" not in meta else None
    download_file(meta["url"], dst, min_bytes=min_b, exact_bytes=exact_b)
    MODEL_PATHS[key] = dst

loader_check = spandrel.ModelLoader(device="cpu")
for key, path in MODEL_PATHS.items():
    desc = loader_check.load_from_file(path)
    assert isinstance(desc, spandrel.ImageModelDescriptor)
    log(
        f"Verified {key} ({path.name}): arch={desc.architecture.id}, "
        f"scale={desc.scale}x, supports_half={desc.supports_half}, tags={desc.tags}"
    )
del loader_check
gc.collect()
''',
    )

    # Section 6: Quality Benchmark and Ablation Probe
    add_pair(
        """## 6. Quality Benchmark and Ablation Probe

Evaluates `Bicubic`, `2xNomosUni_span_multijpg`,
`2xPublic_realplksr_dysample_layernorm_real` (FP32 contiguous), and `2xAoMR_mosr`
(native FP16) on 8 representative textures from this shard, benchmarks BC3 alpha-mask
upscaling, and evaluates `4x-Normal-RG0-BC1` on 4 verified tangent-space normal maps
with warmup before timing. Saves `metrics/{shard_tag}_benchmark.json` and
`plots/{shard_tag}_benchmark.png`.""",
        r'''with guard("quality_benchmark"):
    bench_device = torch.device("cuda:0")
    bench_loader = None
    bench_models = {}
    try:
        bench_loader = spandrel.ModelLoader(device=bench_device)
        bench_models = {
            k: bench_loader.load_from_file(p).train(False)
            for k, p in MODEL_PATHS.items()
            if k in ("alpha_2x", "ui_2x", "game_2x", "normal_4x")
        }
        for k, m in bench_models.items():
            if k == "ui_2x":
                m.model.float().to(memory_format=torch.contiguous_format)
            else:
                m.model.half().to(memory_format=torch.channels_last)

        candidates = [
            r
            for r in SHARD_ROWS
            if 128 <= int(r["width"]) <= 512
            and 128 <= int(r["height"]) <= 512
            and not NORMAL_CAND_RE.search(r["texture_name"])
        ]
        if len(candidates) < 2:
            candidates = [
                r for r in SHARD_ROWS if not NORMAL_CAND_RE.search(r["texture_name"])
            ]
        step = max(1, len(candidates) // 8)
        probe_rows = candidates[::step][:8]

        def calc_psnr(a: np.ndarray, b: np.ndarray) -> float:
            mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
            return 99.0 if mse < 1e-8 else 20.0 * math.log10(255.0 / math.sqrt(mse))

        def laplacian_energy(img: np.ndarray) -> float:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            return float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))

        def block_artifact_score(img: np.ndarray) -> float:
            """Ratio of 8px-spaced (2x-scaled 4px BC1) block-edge gradients to interior."""
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            dx = np.abs(np.diff(gray, axis=1))
            boundary = dx[:, 7::8].mean() if dx.shape[1] >= 8 else dx.mean()
            interior = dx[:, 1::2].mean() + 1e-6
            return float(boundary / interior)

        def run_bench_single(mdl, method_key: str, rgb_in: np.ndarray) -> np.ndarray:
            h_i, w_i = rgb_in.shape[:2]
            padded = cv2.copyMakeBorder(
                rgb_in, 16, 16, 16, 16, cv2.BORDER_REFLECT_101
            )
            dtype = torch.float32 if method_key == "ui_2x" else torch.float16
            mem_fmt = (
                torch.contiguous_format
                if method_key == "ui_2x"
                else torch.channels_last
            )
            t_in = (
                torch.from_numpy(padded)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(bench_device, dtype=dtype)
                / 255.0
            ).to(memory_format=mem_fmt)
            with torch.inference_mode():
                pred = mdl(t_in)
            cropped = pred[:, :, 32 : 32 + h_i * 2, 32 : 32 + w_i * 2].clamp(
                0.0, 1.0
            )[0]
            hwc = cropped.permute(1, 2, 0).float() * 255.0
            return (
                torch.clamp(torch.round(hwc), 0, 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )

        # Warmup each GPU model before timing
        warm_rgb = np.full((128, 128, 3), 128, dtype=np.uint8)
        for mk in ("alpha_2x", "ui_2x", "game_2x"):
            _ = run_bench_single(bench_models[mk], mk, warm_rgb)
        torch.cuda.synchronize(bench_device)

        bench_summary = {}
        label_map = {
            "bicubic": "Bicubic 2x",
            "alpha_2x": "2xNomosUni SPAN",
            "ui_2x": "2xPublic RealPLKSR-LN (FP32)",
            "game_2x": "2xAoMR MoSR",
        }

        sample_vis = []
        for method in ["bicubic", "alpha_2x", "ui_2x", "game_2x"]:
            psnrs, sharp_ratios, block_scores = [], [], []
            t0 = time.time()
            total_mpix_bench = 0.0
            for idx, row in enumerate(probe_rows):
                img_path = INPUT_ROOT / row["output_relpath"]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Failed to read benchmark image {img_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                total_mpix_bench += (h * w) / 1e6
                if method == "bicubic":
                    sr = cv2.resize(rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
                else:
                    sr = run_bench_single(bench_models[method], method, rgb)
                    torch.cuda.synchronize(bench_device)

                down = cv2.resize(sr, (w, h), interpolation=cv2.INTER_AREA)
                psnrs.append(calc_psnr(rgb, down))
                sharp_ratios.append(
                    laplacian_energy(sr) / max(1.0, laplacian_energy(rgb))
                )
                block_scores.append(block_artifact_score(sr))
                if idx < 2:
                    sample_vis.append((idx, label_map[method], rgb, sr))

            dt = max(1e-4, time.time() - t0)
            bench_summary[label_map[method]] = {
                "roundtrip_psnr_db": round(float(np.mean(psnrs)), 3),
                "laplacian_sharp_ratio": round(float(np.mean(sharp_ratios)), 3),
                "block_ratio": round(float(np.mean(block_scores)), 3),
                "single_t4_mpix_s": round(total_mpix_bench / dt, 3),
            }
            log(f"Benchmark {label_map[method]}: {bench_summary[label_map[method]]}")

        # Alpha mask ablation on up to 4 BC3 alpha textures
        alpha_cands = [
            r
            for r in SHARD_ROWS
            if r["pixel_format"].upper() in ("BC2", "BC3")
            and 128 <= int(r["width"]) <= 512
            and 128 <= int(r["height"]) <= 512
            and not NORMAL_CAND_RE.search(r["texture_name"])
        ]
        if alpha_cands:
            a_probe = alpha_cands[:: max(1, len(alpha_cands) // 4)][:4]
            a_span_psnrs, a_mosr_psnrs = [], []
            for row in a_probe:
                bgra = cv2.imread(
                    str(INPUT_ROOT / row["output_relpath"]),
                    cv2.IMREAD_UNCHANGED,
                )
                if bgra is None or bgra.ndim != 3 or bgra.shape[2] != 4:
                    continue
                a_ch = bgra[:, :, 3]
                if int(a_ch.min()) == 255:
                    continue
                a3 = np.repeat(a_ch[:, :, None], 3, axis=2)
                h_a, w_a = a3.shape[:2]
                sr_s = run_bench_single(bench_models["alpha_2x"], "alpha_2x", a3)
                sr_m = run_bench_single(bench_models["game_2x"], "game_2x", a3)
                d_s = cv2.resize(sr_s, (w_a, h_a), interpolation=cv2.INTER_AREA)
                d_m = cv2.resize(sr_m, (w_a, h_a), interpolation=cv2.INTER_AREA)
                a_span_psnrs.append(calc_psnr(a3, d_s))
                a_mosr_psnrs.append(calc_psnr(a3, d_m))
            if a_span_psnrs:
                bench_summary["Alpha Mask Ablation"] = {
                    "span_psnr_db": round(float(np.mean(a_span_psnrs)), 3),
                    "mosr_psnr_db": round(float(np.mean(a_mosr_psnrs)), 3),
                    "samples": len(a_span_psnrs),
                }
                log(
                    f"Alpha mask ablation: {bench_summary['Alpha Mask Ablation']}"
                )

        norm_cands = [
            r
            for r in SHARD_ROWS
            if 128 <= int(r["width"]) <= 256
            and 128 <= int(r["height"]) <= 256
            and NORMAL_CAND_RE.search(r["texture_name"])
        ]
        if norm_cands:
            norm_probe = norm_cands[:: max(1, len(norm_cands) // 4)][:4]
            warm_n = torch.full(
                (1, 3, 128, 128), 0.5, dtype=torch.float16, device=bench_device
            ).to(memory_format=torch.channels_last)
            with torch.inference_mode():
                _ = bench_models["normal_4x"](warm_n)
            torch.cuda.synchronize(bench_device)
            del warm_n

            norm_psnrs, norm_lens = [], []
            t_norm = time.time()
            norm_mpix = 0.0
            for row in norm_probe:
                bgr = cv2.imread(str(INPUT_ROOT / row["output_relpath"]), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if float(np.median(rgb[:, :, 2])) < 145.0:
                    continue
                h, w = rgb.shape[:2]
                norm_mpix += (h * w) / 1e6
                rg0 = rgb.copy()
                rg0[:, :, 2] = 0
                padded = cv2.copyMakeBorder(
                    rg0, 16, 16, 16, 16, cv2.BORDER_REFLECT_101
                )
                t_in = (
                    torch.from_numpy(padded)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(bench_device, dtype=torch.float16)
                    / 255.0
                ).to(memory_format=torch.channels_last)
                with torch.inference_mode():
                    sr4x = bench_models["normal_4x"](t_in).float()
                torch.cuda.synchronize(bench_device)
                sr2x = torch.nn.functional.interpolate(
                    sr4x,
                    scale_factor=0.5,
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                crop = sr2x[:, :, 32 : 32 + h * 2, 32 : 32 + w * 2].clamp(0.0, 1.0)[0]
                nx = (crop[0] * 2.0 - 1.0).clamp(-1.0, 1.0)
                ny = (crop[1] * 2.0 - 1.0).clamp(-1.0, 1.0)
                nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=0.0))
                nlen = torch.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
                norm_lens.append(float(torch.median(nlen).cpu()))
                nrgb = torch.stack(
                    [
                        (nx / nlen + 1.0) * 0.5,
                        (ny / nlen + 1.0) * 0.5,
                        (nz / nlen + 1.0) * 0.5,
                    ],
                    dim=-1,
                )
                sr_u8 = (
                    torch.clamp(torch.round(nrgb * 255.0), 0, 255)
                    .to(torch.uint8)
                    .cpu()
                    .numpy()
                )
                down = cv2.resize(sr_u8, (w, h), interpolation=cv2.INTER_AREA)
                norm_psnrs.append(calc_psnr(rgb, down))
            if norm_psnrs:
                dt_n = max(1e-4, time.time() - t_norm)
                bench_summary["4x-Normal-RG0-BC1"] = {
                    "roundtrip_psnr_db": round(float(np.mean(norm_psnrs)), 3),
                    "median_unit_length": round(float(np.median(norm_lens)), 4),
                    "single_t4_mpix_s": round(norm_mpix / dt_n, 3),
                }
                log(
                    f"Benchmark 4x-Normal-RG0-BC1: {bench_summary['4x-Normal-RG0-BC1']}"
                )

        bench_json = METRICS / f"{SHARD_TAG}_benchmark.json"
        bench_json.write_text(json.dumps(bench_summary, indent=2), encoding="utf-8")

        vis_rows = min(2, len(probe_rows))
        if vis_rows > 0:
            fig, axes = plt.subplots(vis_rows, 4, figsize=(16, 4 * vis_rows))
            if vis_rows == 1:
                axes = np.array([axes])
            fig.suptitle(f"2x Model Quality Benchmark on {SHARD_TAG} Samples", fontsize=14)
            col_names = [
                "Bicubic 2x",
                "2xNomosUni SPAN",
                "2xPublic RealPLKSR-LN (FP32)",
                "2xAoMR MoSR",
            ]
            vis_lookup = {(idx, name): sr for idx, name, _, sr in sample_vis}
            for r_idx in range(vis_rows):
                for c_idx, cname in enumerate(col_names):
                    img_sr = vis_lookup[(r_idx, cname)]
                    ch, cw = img_sr.shape[:2]
                    cy, cx = ch // 2, cw // 2
                    crop = img_sr[
                        max(0, cy - 64) : cy + 64, max(0, cx - 64) : cx + 64
                    ]
                    axes[r_idx, c_idx].imshow(crop)
                    axes[r_idx, c_idx].set_title(f"Sample {r_idx + 1}: {cname}")
                    axes[r_idx, c_idx].axis("off")
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            bench_plot = PLOTS / f"{SHARD_TAG}_benchmark.png"
            fig.savefig(bench_plot, dpi=150)
            plt.show()
            plt.close(fig)
    finally:
        bench_models.clear()
        del bench_models, bench_loader
        gc.collect()
        torch.cuda.empty_cache()
        log("Cleared benchmark models from GPU 0 VRAM")
''',
    )

    # Section 7: VRAM Batch-Size Probe and Timing Budget Plan
    add_pair(
        """## 7. VRAM Batch-Size Probe and Timing Budget Plan

Probes the maximum safe batch size per pixel-area bucket on a single T4 GPU with
all four models loaded in production precision (`<= 85%` of 15.64 GB VRAM, including
`544x544` untiled `512x512` textures and untiled `n544` normals if supported), then
runs a stratified 64-texture batched timing pilot to project full `T4 x2` shard
duration against `BUDGET_SEC` (`10.8 h`).""",
        r'''def probe_max_batch(
    model_desc,
    h: int,
    w: int,
    candidates: list[int],
    device: torch.device,
    use_half: bool = True,
    fallback: int = 1,
) -> int:
    """Find largest safe batch size leaving ~15% VRAM headroom."""
    best = fallback
    total_vram = torch.cuda.get_device_properties(device).total_memory
    dtype = torch.float16 if use_half else torch.float32
    mem_fmt = torch.channels_last if use_half else torch.contiguous_format
    for bs in candidates:
        oom = False
        try:
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                x = torch.rand((bs, 3, h, w), dtype=dtype, device=device).to(
                    memory_format=mem_fmt
                )
                out = model_desc(x)
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            del x, out
            torch.cuda.empty_cache()
            if peak <= total_vram * 0.85:
                best = bs
            else:
                break
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            gc.collect()
            torch.cuda.empty_cache()
            break
    return best


def area_batch_size(
    h: int,
    w: int,
    is_norm: bool,
    batch_map: dict[str, int],
    pad: int,
) -> int:
    """Select batch size by padded pixel area so rectangular textures batch tightly."""
    area = (h + 2 * pad) * (w + 2 * pad)
    if is_norm:
        if area <= 96 * 96:
            return batch_map.get("n96", 8)
        if area <= 160 * 160:
            return batch_map.get("n160", 4)
        if area <= 288 * 288:
            return batch_map.get("n288", 2)
        if area <= 544 * 544 and NORMAL_TILE_SIZE >= 544:
            return batch_map.get("n544", 1)
        return 1
    if area <= 96 * 96:
        return batch_map.get("96", 32)
    if area <= 160 * 160:
        return batch_map.get("160", 24)
    if area <= 288 * 288:
        return batch_map.get("288", 12)
    if area <= 352 * 352:
        return batch_map.get("352", 6)
    if area <= 400 * 400:
        return batch_map.get("400", 4)
    if area <= 544 * 544:
        return batch_map.get("544", 2)
    return 1


with heartbeat("Probing safe batch sizes and timing pilot"):
    probe_dev = torch.device("cuda:0")
    probe_loader = spandrel.ModelLoader(device=probe_dev)
    probe_game = probe_loader.load_from_file(MODEL_PATHS["game_2x"]).train(False)
    probe_game.model.half().to(memory_format=torch.channels_last)
    probe_alpha = probe_loader.load_from_file(MODEL_PATHS["alpha_2x"]).train(False)
    probe_alpha.model.half().to(memory_format=torch.channels_last)
    probe_ui = probe_loader.load_from_file(MODEL_PATHS["ui_2x"]).train(False)
    probe_ui.model.float().to(memory_format=torch.contiguous_format)
    probe_norm = probe_loader.load_from_file(MODEL_PATHS["normal_4x"]).train(False)
    probe_norm.model.half().to(memory_format=torch.channels_last)

    BATCH_MAP = {
        "96": probe_max_batch(
            probe_game, 96, 96, [8, 16, 32, 48, 64, 96, 128, 192, 256], probe_dev
        ),
        "160": probe_max_batch(
            probe_game, 160, 160, [4, 8, 16, 24, 32, 48, 64, 96, 128], probe_dev
        ),
        "288": probe_max_batch(
            probe_game, 288, 288, [2, 4, 8, 12, 16, 24, 32, 48, 64], probe_dev
        ),
        "352": probe_max_batch(
            probe_game, 352, 352, [2, 4, 8, 12, 16, 24, 32], probe_dev
        ),
        "400": probe_max_batch(
            probe_game, 400, 400, [1, 2, 4, 8, 12, 16, 20], probe_dev
        ),
        "544": probe_max_batch(
            probe_game, 544, 544, [1, 2, 4, 6, 8, 10, 12], probe_dev, fallback=0
        ),
    }

    ui_544_ok = (
        probe_max_batch(
            probe_ui, 544, 544, [1], probe_dev, use_half=False, fallback=0
        )
        >= 1
    )
    if BATCH_MAP["544"] == 0 or not ui_544_ok:
        TILE_SIZE = 384
        BATCH_MAP["384"] = probe_max_batch(
            probe_game, 384, 384, [1, 2, 4, 6, 8], probe_dev
        )
        BATCH_MAP["544"] = 1
        log("544x544 untiled exceeded VRAM headroom, falling back to TILE_SIZE=384")
    else:
        TILE_SIZE = 544

    BATCH_MAP["n96"] = probe_max_batch(
        probe_norm, 96, 96, [4, 8, 12, 16, 24, 32, 48, 64], probe_dev
    )
    BATCH_MAP["n160"] = probe_max_batch(
        probe_norm, 160, 160, [2, 4, 6, 8, 12, 16, 24], probe_dev
    )
    BATCH_MAP["n288"] = probe_max_batch(
        probe_norm, 288, 288, [1, 2, 4, 6, 8, 12], probe_dev, fallback=0
    )
    BATCH_MAP["n544"] = probe_max_batch(
        probe_norm, 544, 544, [1, 2, 4], probe_dev, fallback=0
    )
    if BATCH_MAP["n544"] >= 1:
        NORMAL_TILE_SIZE = 544
    elif BATCH_MAP["n288"] >= 1:
        NORMAL_TILE_SIZE = 288
    else:
        NORMAL_TILE_SIZE = 256
        BATCH_MAP["n256"] = 1
        BATCH_MAP["n288"] = 1
        log("288x288 normal_4x exceeded VRAM headroom, using NORMAL_TILE_SIZE=256")

    log(
        f"Probed safe batch sizes on T4: {BATCH_MAP}, "
        f"TILE_SIZE={TILE_SIZE}, NORMAL_TILE_SIZE={NORMAL_TILE_SIZE}"
    )

    # Stratified 64-texture batched pilot matching shard normal/resolution mix
    norm_pool = [
        r
        for r in SHARD_ROWS
        if NORMAL_CAND_RE.search(r["texture_name"])
        and int(r["width"]) <= 512
        and int(r["height"]) <= 512
    ]
    color_pool = [
        r
        for r in SHARD_ROWS
        if not NORMAL_CAND_RE.search(r["texture_name"])
        and int(r["width"]) <= 512
        and int(r["height"]) <= 512
    ]
    n_target = min(
        len(norm_pool), max(1, round(64 * len(norm_pool) / max(1, len(SHARD_ROWS))))
    )
    c_target = min(len(color_pool), 64 - n_target)
    pilot_rows = (
        norm_pool[:: max(1, len(norm_pool) // max(1, n_target))][:n_target]
        + color_pool[:: max(1, len(color_pool) // max(1, c_target))][:c_target]
    )

    pilot_buckets = collections.defaultdict(list)
    for r in pilot_rows:
        is_n = NORMAL_CAND_RE.search(r["texture_name"]) is not None
        pilot_buckets[(is_n, int(r["height"]), int(r["width"]))].append(r)

    pilot_mpix = 0.0
    t_pilot = time.time()
    for (is_n, h, w), grp in pilot_buckets.items():
        bs = max(1, min(128, area_batch_size(h, w, is_n, BATCH_MAP, SEAM_PAD)))
        mdl = probe_norm if is_n else probe_game
        tsize = NORMAL_TILE_SIZE if is_n else TILE_SIZE
        for i in range(0, len(grp), bs):
            sub = grp[i : i + bs]
            padded_list = []
            for row in sub:
                bgr = cv2.imread(
                    str(INPUT_ROOT / row["output_relpath"]),
                    cv2.IMREAD_UNCHANGED,
                )
                if bgr is None:
                    continue
                rgb = (
                    cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2RGB)
                    if bgr.ndim == 3
                    else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
                )
                pilot_mpix += (rgb.shape[0] * rgb.shape[1]) / 1e6
                padded_list.append(
                    cv2.copyMakeBorder(
                        rgb,
                        SEAM_PAD,
                        SEAM_PAD,
                        SEAM_PAD,
                        SEAM_PAD,
                        cv2.BORDER_REFLECT_101,
                    )
                )
            if not padded_list:
                continue
            if max(h, w) + 2 * SEAM_PAD <= tsize:
                batch_t = (
                    torch.from_numpy(np.stack(padded_list, axis=0))
                    .pin_memory()
                    .to(probe_dev, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .to(dtype=torch.float16, memory_format=torch.channels_last)
                    * (1.0 / 255.0)
                )
                with torch.inference_mode():
                    preds = mdl(batch_t)
                out_u8 = (
                    torch.clamp(
                        torch.round(preds.permute(0, 2, 3, 1) * 255.0), 0, 255
                    )
                    .to(torch.uint8)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                for arr in out_u8:
                    cv2.imencode(
                        ".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]
                    )
            else:
                step_p = max(32, tsize - TILE_OVERLAP)
                for p_arr in padded_list:
                    ph, pw = p_arr.shape[:2]
                    t_one = (
                        torch.from_numpy(p_arr)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(probe_dev, dtype=torch.float16)
                        * (1.0 / 255.0)
                    )
                    ys_p = list(range(0, max(1, ph - tsize + 1), step_p))
                    if ys_p[-1] + tsize < ph:
                        ys_p.append(max(0, ph - tsize))
                    xs_p = list(range(0, max(1, pw - tsize + 1), step_p))
                    if xs_p[-1] + tsize < pw:
                        xs_p.append(max(0, pw - tsize))
                    for y0 in ys_p:
                        y1 = min(ph, y0 + tsize)
                        for x0 in xs_p:
                            x1 = min(pw, x0 + tsize)
                            patch = t_one[:, :, y0:y1, x0:x1].to(
                                memory_format=torch.channels_last
                            )
                            with torch.inference_mode():
                                pred = mdl(patch)
                            sr = (
                                torch.clamp(
                                    torch.round(pred[0].permute(1, 2, 0) * 255.0),
                                    0,
                                    255,
                                )
                                .to(torch.uint8)
                                .cpu()
                                .numpy()
                            )
                            cv2.imencode(
                                ".png",
                                sr,
                                [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION],
                            )

    torch.cuda.synchronize(probe_dev)
    pilot_sec = max(1e-3, time.time() - t_pilot)
    single_gpu_rate = pilot_mpix / pilot_sec
    dual_gpu_est_rate = single_gpu_rate * 1.85
    est_shard_sec = (shard_in_mpix / max(0.05, dual_gpu_est_rate)) * 1.3
    elapsed_now = time.time() - RUN_START
    rem_min = (BUDGET_SEC - elapsed_now - RESERVE_POST_SEC) / 60
    log(
        f"Stratified batched pilot ({len(pilot_rows)} textures): {pilot_mpix:.2f} MPix "
        f"in {pilot_sec:.2f} s ({single_gpu_rate:.2f} MPix/s on 1 GPU). "
        f"Conservative T4 x2 projection (1.3x margin): {est_shard_sec / 60:.1f} min "
        f"vs {rem_min:.1f} min remaining budget."
    )
    assert est_shard_sec < (
        BUDGET_SEC - elapsed_now - RESERVE_POST_SEC
    ), f"Projected duration {est_shard_sec / 60:.1f} min exceeds session budget."

    del probe_game, probe_norm, probe_alpha, probe_ui, probe_loader
    gc.collect()
    torch.cuda.empty_cache()
''',
    )

    # Section 8: Dual-GPU Worker Module (%%writefile)
    add_pair(
        """## 8. Dual-GPU Worker Module

Writes `/kaggle/working/src/upscale_worker.py` via `%%writefile` so each T4 GPU runs
in an isolated fresh subprocess (preventing CUDA-after-fork deadlocks), claims
chunks dynamically via `fcntl.flock`, enables `faulthandler` stall tracebacks, runs
native FP16 inference (`game_2x`, `normal_4x`, `alpha_2x`) plus FP32 contiguous
`ui_2x`, and writes plain timestamped log lines plus atomic JSON status files.""",
        f"%%writefile /kaggle/working/src/upscale_worker.py\n{WORKER_SCRIPT.strip()}",
    )

    # Section 9: Parallel T4 x2 Execution and Watchdog Relay
    add_pair(
        f"""## 9. Parallel T4 x2 Upscaling Execution and Watchdog Relay

Builds area-bucketed work chunks across `{shard_tag}` (merging `BC1`/`BC2`/`BC3`/`L8`
of matching dimensions, largest-cost chunks first), pre-creates output folders,
launches one isolated worker process per T4 (`CUDA_VISIBLE_DEVICES=0` and `1`) sharing
a dynamic `flock` work-stealing cursor, relays logs with global MPix ETA, checks
`process.poll()` for fail-fast termination, and merges both worker CSVs.""",
        r"""UI_PATH_TOKENS = (
    "buttons_360",
    "dancing",
    "frontend",
    "nitrohud",
    "hud",
    "font",
    "radar",
    "menu",
)


def estimate_gpu_cost(row: dict[str, str]) -> float:
    px = float(int(row["width"]) * int(row["height"]))
    if NORMAL_CAND_RE.search(row["texture_name"]):
        return px * (2.5 if NORMAL_TILE_SIZE >= 544 else 4.5)
    if row["pixel_format"].upper() in ("BC2", "BC3"):
        return px * 1.35
    return px


def routing_bucket_tag(row: dict[str, str]) -> str:
    if NORMAL_CAND_RE.search(row["texture_name"]):
        return "norm"
    fmt = row["pixel_format"].upper()
    if fmt in ("BGRA", "B8G8R8A8"):
        low = row["container_vpath"].lower()
        if any(tok in low for tok in UI_PATH_TOKENS):
            return "ui"
    return "game"


buckets = collections.defaultdict(list)
for row in SHARD_ROWS:
    rtag = routing_bucket_tag(row)
    buckets[(rtag, int(row["height"]), int(row["width"]))].append(row)

work_chunks = []
for (rtag, h, w), grp in buckets.items():
    grp_sorted = sorted(grp, key=lambda r: r["output_relpath"])
    bs = max(
        1,
        min(128, area_batch_size(h, w, rtag == "norm", BATCH_MAP, SEAM_PAD)),
    )
    for idx in range(0, len(grp_sorted), bs):
        chunk = grp_sorted[idx : idx + bs]
        chunk_cost = sum(estimate_gpu_cost(r) for r in chunk)
        work_chunks.append((chunk_cost, h * w, chunk[0]["output_relpath"], chunk))

# Largest-cost chunks first so tail work-stealing finishes within ~1 second
work_chunks.sort(key=lambda item: (-item[0], -item[1], item[2]))
ordered_chunks = [item[3] for item in work_chunks]

CHUNKS_PATH = METRICS / f"{SHARD_TAG}_chunks.json"
CHUNKS_PATH.write_text(json.dumps(ordered_chunks), encoding="utf-8")
CURSOR_PATH = LOGS / f"{SHARD_TAG}_cursor.txt"
CURSOR_PATH.write_text("0\n", encoding="utf-8")

# Pre-create unique output parent directories once before launching workers
unique_parents = {
    OUT_ROOT / Path(r["output_relpath"]).parent for r in SHARD_ROWS
}
for pdir in unique_parents:
    pdir.mkdir(parents=True, exist_ok=True)
log(
    f"Prepared {len(ordered_chunks)} dynamic chunks across {len(unique_parents)} "
    f"output directories for {len(SHARD_ROWS)} textures"
)

worker_specs = []
io_per_worker = max(2, min(4, (os.cpu_count() or 4) - 1))
for g_idx in range(2):
    worker_specs.append(
        {
            "idx": g_idx,
            "label": f"gpu{g_idx}",
            "results": METRICS / f"{SHARD_TAG}_gpu{g_idx}_results.csv",
            "log": LOGS / f"{SHARD_TAG}_worker_gpu{g_idx}.log",
            "proc_log_path": LOGS / f"{SHARD_TAG}_worker_gpu{g_idx}_stdio.log",
            "status": LOGS / f"{SHARD_TAG}_status_gpu{g_idx}.json",
            "offset": 0,
            "partial": b"",
            "last_activity": time.time(),
        }
    )

procs = []
for spec in worker_specs:
    if spec["log"].exists():
        spec["log"].unlink()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(spec["idx"])
    env["GTA4_ALLOC_PROBED"] = "1"
    if CUDA_ALLOC_CONF:
        env["PYTORCH_CUDA_ALLOC_CONF"] = CUDA_ALLOC_CONF
    else:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    cmd = [
        sys.executable,
        str(SRC_DIR / "upscale_worker.py"),
        "--chunks-file",
        str(CHUNKS_PATH),
        "--cursor-file",
        str(CURSOR_PATH),
        "--total-shard-textures",
        str(len(SHARD_ROWS)),
        "--input-root",
        str(INPUT_ROOT),
        "--output-root",
        str(OUT_ROOT),
        "--weights-dir",
        str(WEIGHTS),
        "--results-csv",
        str(spec["results"]),
        "--log-file",
        str(spec["log"]),
        "--status-file",
        str(spec["status"]),
        "--batch-map",
        json.dumps(BATCH_MAP),
        "--tile-size",
        str(TILE_SIZE),
        "--normal-tile-size",
        str(NORMAL_TILE_SIZE),
        "--overlap",
        str(TILE_OVERLAP),
        "--pad",
        str(SEAM_PAD),
        "--png-compression",
        str(PNG_COMPRESSION),
        "--io-threads",
        str(io_per_worker),
        "--gpu-label",
        spec["label"],
    ]
    proc_log = spec["proc_log_path"].open("wb")
    spec["proc_log"] = proc_log
    proc = subprocess.Popen(cmd, env=env, stdout=proc_log, stderr=subprocess.STDOUT)
    spec["proc"] = proc
    procs.append(proc)

log("Launched both T4 worker processes. Entering log-relay and watchdog loop")
t_upscale_start = time.time()
last_summary_log = t_upscale_start
STALL_WINDOW_SEC = 1800
STATUS_INTERVAL_SEC = 110


def tail_lines(path: Path, n: int = 40) -> str:
    if not path.exists():
        return "<no log>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def terminate_all() -> None:
    for spec in worker_specs:
        p = spec["proc"]
        if p.poll() is None:
            p.terminate()
    for spec in worker_specs:
        p = spec["proc"]
        if p.poll() is None:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()


try:
    while True:
        now = time.time()
        all_done = True
        for spec in worker_specs:
            if spec["log"].exists():
                with spec["log"].open("rb") as handle:
                    handle.seek(spec["offset"])
                    chunk = handle.read()
                    spec["offset"] += len(chunk)
                if chunk:
                    spec["last_activity"] = now
                    buf = spec["partial"] + chunk
                    lines = buf.split(b"\n")
                    spec["partial"] = lines[-1]
                    for raw_line in lines[:-1]:
                        text = raw_line.decode("utf-8", errors="replace").rstrip()
                        if text:
                            log(f"[{spec['label']}] {text}")

            rc = spec["proc"].poll()
            if rc is None:
                all_done = False
                idle_min = (now - spec["last_activity"]) / 60
                if now - spec["last_activity"] >= STALL_WINDOW_SEC:
                    log(
                        f"WARNING {spec['label']} log unchanged for {idle_min:.1f} min."
                        f" Worker tail:\n{tail_lines(spec['log'])}\n"
                        f"Stdio tail:\n{tail_lines(spec['proc_log_path'])}"
                    )
                    spec["last_activity"] = now
            elif rc != 0:
                terminate_all()
                raise RuntimeError(
                    f"Worker {spec['label']} exited with code {rc}. "
                    f"Worker log tail:\n{tail_lines(spec['log'])}\n"
                    f"Stdio tail:\n{tail_lines(spec['proc_log_path'])}"
                )

        if all_done:
            for spec in worker_specs:
                if spec["partial"]:
                    text = spec["partial"].decode("utf-8", errors="replace").rstrip()
                    if text:
                        log(f"[{spec['label']}] {text}")
                    spec["partial"] = b""
            break

        if now - last_summary_log >= STATUS_INTERVAL_SEC:
            parts = []
            done_sum = 0
            mpix_sum = 0.0
            for spec in worker_specs:
                st = {}
                if spec["status"].exists():
                    try:
                        st = json.loads(spec["status"].read_text(encoding="utf-8"))
                    except Exception:
                        st = {}
                done_sum += int(st.get("done", 0))
                mpix_sum += float(st.get("mpix", 0.0))
                parts.append(
                    f"{spec['label']}: {st.get('done', 0)} "
                    f"({st.get('rate_mpix_s', 0)} MPix/s, "
                    f"vram={st.get('vram_gb', 0)} GB, err={st.get('errors', 0)})"
                )
            elapsed_s = max(1e-3, now - t_upscale_start)
            comb_rate = mpix_sum / elapsed_s
            rem_mpix = max(0.0, shard_in_mpix - mpix_sum)
            eta_min = (rem_mpix / max(0.05, comb_rate)) / 60.0
            pct_m = 100.0 * mpix_sum / max(1e-3, shard_in_mpix)
            log(
                f"Status | {done_sum}/{len(SHARD_ROWS)} ({pct_m:.1f}% MPix, "
                f"ETA {eta_min:.1f} min) | " + " | ".join(parts)
            )
            last_summary_log = now

        if (now - RUN_START) > (BUDGET_SEC - RESERVE_POST_SEC):
            terminate_all()
            raise TimeoutError(
                "Approaching Kaggle session budget, terminated workers cleanly."
            )

        time.sleep(2.0)
finally:
    for spec in worker_specs:
        if spec["proc"].poll() is None:
            terminate_all()
            break
    for spec in worker_specs:
        spec["proc_log"].close()

upscale_elapsed = time.time() - t_upscale_start
log(f"Both T4 workers completed in {upscale_elapsed / 60:.1f} min")

RESULT_FIELDS = [
    "output_relpath",
    "in_width",
    "in_height",
    "out_width",
    "out_height",
    "pixel_format",
    "model_used",
    "is_normal",
    "normal_mode",
    "has_alpha",
    "pad_mode",
    "out_bytes",
    "status",
]
merged_rows = []
gpu_stats = {}
for spec in worker_specs:
    with spec["results"].open(encoding="utf-8", newline="") as handle:
        wrows = list(csv.DictReader(handle))
    gpu_stats[spec["label"]] = {
        "textures": len(wrows),
        "mpix": round(
            sum(int(r["in_width"]) * int(r["in_height"]) for r in wrows) / 1e6, 2
        ),
    }
    merged_rows.extend(wrows)
merged_rows.sort(key=lambda r: r["output_relpath"])

assert len(merged_rows) == len(SHARD_ROWS), (
    f"Row count mismatch: expected {len(SHARD_ROWS)}, got {len(merged_rows)}"
)
assert len({r["output_relpath"] for r in merged_rows}) == len(SHARD_ROWS), (
    "Duplicate output_relpath found across worker results"
)

SHARD_OUT_MANIFEST = OUT_ROOT / f"manifest_{SHARD_TAG}.csv"
with SHARD_OUT_MANIFEST.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
    writer.writeheader()
    writer.writerows(merged_rows)

ok_rows = [r for r in merged_rows if r["status"] == "ok"]
err_rows = [r for r in merged_rows if r["status"] != "ok"]
total_out_gb = sum(int(r["out_bytes"]) for r in ok_rows) / 1e9
upscale_summary = {
    "shard_index": SHARD_INDEX,
    "num_shards": NUM_SHARDS,
    "shard_tag": SHARD_TAG,
    "total_textures": len(merged_rows),
    "ok_textures": len(ok_rows),
    "error_textures": len(err_rows),
    "input_mpix": round(shard_in_mpix, 2),
    "output_mpix": round(shard_out_mpix, 2),
    "input_gb": round(shard_in_bytes / 1e9, 3),
    "output_gb": round(total_out_gb, 3),
    "elapsed_minutes": round(upscale_elapsed / 60.0, 2),
    "combined_throughput_mpix_s": round(
        shard_in_mpix / max(1e-3, upscale_elapsed),
        3,
    ),
    "gpu0_textures": gpu_stats["gpu0"]["textures"],
    "gpu1_textures": gpu_stats["gpu1"]["textures"],
    "gpu0_mpix": gpu_stats["gpu0"]["mpix"],
    "gpu1_mpix": gpu_stats["gpu1"]["mpix"],
}
(METRICS / f"{SHARD_TAG}_summary.json").write_text(
    json.dumps(upscale_summary, indent=2),
    encoding="utf-8",
)
log(f"Shard summary: {upscale_summary}")
""",
    )

    # Section 10: Output Verification, Metrics, and Visualisation
    add_pair(
        """## 10. Output Verification, Metrics, and Visualisation

Audits every upscaled PNG header across the shard (`2 * width` x `2 * height`
dimensions, non-zero size), verifies all three normal-map encodings (`rgb_tangent`,
`dxt5_nm_0g0a`, `rg0_alpha`), checks every `ui_2x` and `debug_nearest` output for
alpha-masked PSNR fidelity, checks alpha 4-channel preservation, plots telemetry
(including dual-GPU work balance) and properly scaled before-vs-after 2x showcases,
and prints the summary table.""",
        r'''import struct
from concurrent.futures import ThreadPoolExecutor


def read_png_dims(path: Path) -> tuple[int, int]:
    """Read PNG width and height directly from the 24-byte header."""
    with path.open("rb") as handle:
        head = handle.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return (0, 0)
    w, h = struct.unpack(">II", head[16:24])
    return (w, h)


with guard("verification_and_plots"):

    def audit_one(row):
        p = OUT_ROOT / row["output_relpath"]
        if not p.is_file() or p.stat().st_size == 0:
            return ("missing", row["output_relpath"])
        w, h = read_png_dims(p)
        if w != int(row["in_width"]) * 2 or h != int(row["in_height"]) * 2:
            return ("dim_mismatch", f"{row['output_relpath']}: got {w}x{h}")
        return ("ok", None)

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        audit_results = list(
            progress(
                pool.map(audit_one, merged_rows, chunksize=64),
                "Auditing output PNG headers",
                total=len(merged_rows),
            )
        )

    bad_audit = [r for r in audit_results if r[0] != "ok"]
    passed_cnt = len(audit_results) - len(bad_audit)
    log(
        f"Header audit: {passed_cnt}/{len(audit_results)} passed, "
        f"{len(bad_audit)} failed"
    )
    if bad_audit:
        FAILURES.append(
            {
                "stage": "header_audit",
                "error": f"{len(bad_audit)} output PNGs failed header audit",
                "samples": bad_audit[:20],
            }
        )

    rgb_norm_sample = [
        r for r in ok_rows if r.get("normal_mode") == "rgb_tangent"
    ][:50]
    norm_lens = []
    for r in rgb_norm_sample:
        bgr = cv2.imread(str(OUT_ROOT / r["output_relpath"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        lengths = np.sqrt(np.sum(rgb * rgb, axis=-1))
        norm_lens.append(float(np.median(lengths)))

    dxt5_norm_rows = [
        r for r in ok_rows if r.get("normal_mode") == "dxt5_nm_0g0a"
    ]
    dxt5_ok = 0
    for r in dxt5_norm_rows[:50]:
        bgra = cv2.imread(str(OUT_ROOT / r["output_relpath"]), cv2.IMREAD_UNCHANGED)
        if bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4:
            if int(bgra[:, :, 0].max()) == 0 and int(bgra[:, :, 2].max()) == 0:
                dxt5_ok += 1

    rg0_norm_rows = [
        r for r in ok_rows if r.get("normal_mode") == "rg0_alpha"
    ]
    rg0_ok = 0
    for r in rg0_norm_rows[:50]:
        bgra = cv2.imread(str(OUT_ROOT / r["output_relpath"]), cv2.IMREAD_UNCHANGED)
        if bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4:
            if int(bgra[:, :, 0].max()) == 0:
                rg0_ok += 1

    ui_check_rows = [
        r for r in ok_rows if r["model_used"] in ("ui_2x", "debug_nearest")
    ]
    ui_min_psnr = None
    ui_bad = []
    for r in ui_check_rows:
        im1 = cv2.imread(str(INPUT_ROOT / r["output_relpath"]), cv2.IMREAD_UNCHANGED)
        im2 = cv2.imread(str(OUT_ROOT / r["output_relpath"]), cv2.IMREAD_UNCHANGED)
        if im1 is None or im2 is None:
            continue
        if im1.ndim == 2:
            im1 = cv2.cvtColor(im1, cv2.COLOR_GRAY2BGR)
        if im2.ndim == 2:
            im2 = cv2.cvtColor(im2, cv2.COLOR_GRAY2BGR)
        down = cv2.resize(
            im2[:, :, :3], (im1.shape[1], im1.shape[0]), interpolation=cv2.INTER_AREA
        )
        if im1.shape[2] == 4:
            mask = im1[:, :, 3] > 0
            if bool(mask.any()):
                diff = im1[:, :, :3][mask].astype(np.float32) - down[mask].astype(
                    np.float32
                )
            else:
                diff = im1[:, :, :3].astype(np.float32) - down.astype(np.float32)
        else:
            diff = im1[:, :, :3].astype(np.float32) - down.astype(np.float32)
        mse = float(np.mean(diff * diff))
        psnr = 99.0 if mse < 1e-8 else 20.0 * math.log10(255.0 / math.sqrt(mse))
        if ui_min_psnr is None or psnr < ui_min_psnr:
            ui_min_psnr = round(psnr, 2)
        if psnr < 12.0:
            ui_bad.append((r["output_relpath"], round(psnr, 2)))
    if ui_bad:
        FAILURES.append(
            {
                "stage": "ui_psnr_audit",
                "error": f"{len(ui_bad)} ui/debug outputs fell below 12 dB",
                "samples": ui_bad[:10],
            }
        )

    alpha_sample = [r for r in ok_rows if r["has_alpha"] == "1"][:50]
    alpha_ok = 0
    for r in alpha_sample:
        bgra = cv2.imread(str(OUT_ROOT / r["output_relpath"]), cv2.IMREAD_UNCHANGED)
        if bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4:
            alpha_ok += 1

    norm_med = round(float(np.median(norm_lens)), 4) if norm_lens else None
    verif_metrics = {
        "headers_checked": len(audit_results),
        "headers_passed": passed_cnt,
        "headers_failed": len(bad_audit),
        "normal_rgb_checked": len(norm_lens),
        "normal_median_unit_length": norm_med,
        "normal_dxt5_nm_checked": min(50, len(dxt5_norm_rows)),
        "normal_dxt5_nm_ok": dxt5_ok,
        "normal_rg0_alpha_checked": min(50, len(rg0_norm_rows)),
        "normal_rg0_alpha_ok": rg0_ok,
        "ui_debug_checked": len(ui_check_rows),
        "ui_debug_min_psnr_db": ui_min_psnr,
        "alpha_sample_checked": len(alpha_sample),
        "alpha_4channel_preserved": alpha_ok,
    }
    (METRICS / f"{SHARD_TAG}_verification.json").write_text(
        json.dumps(verif_metrics, indent=2),
        encoding="utf-8",
    )
    log(f"Verification metrics: {verif_metrics}")

    df_res = pd.DataFrame(merged_rows)
    df_res["out_mb"] = df_res["out_bytes"].astype(int) / 1e6
    model_counts = df_res["model_used"].value_counts()
    pad_counts = df_res["pad_mode"].value_counts()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Shard {SHARD_INDEX + 1}/{NUM_SHARDS} Execution Telemetry",
        fontsize=13,
    )
    model_counts.plot(kind="bar", ax=axes[0, 0], color="#3182ce")
    axes[0, 0].set_title("Textures Processed by Model")
    axes[0, 0].tick_params(axis="x", rotation=15)

    pad_counts.plot(kind="bar", ax=axes[0, 1], color="#38a169")
    axes[0, 1].set_title("Per-Axis Seamless Wrap vs Reflect Padding")
    axes[0, 1].tick_params(axis="x", rotation=0)

    df_res["out_mb"].clip(upper=2.0).hist(bins=40, ax=axes[1, 0], color="#805ad5")
    axes[1, 0].set_title("2x Output PNG Size Distribution (MB)")
    axes[1, 0].set_xlabel("File size (MB, clipped at 2 MB)")

    axes[1, 1].bar(
        ["gpu0", "gpu1"],
        [gpu_stats["gpu0"]["mpix"], gpu_stats["gpu1"]["mpix"]],
        color=["#dd6b20", "#2b6cb0"],
    )
    axes[1, 1].set_title("Dynamic Dual-GPU Load Balance (Input MPix)")
    axes[1, 1].set_ylabel("Input Megapixels")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    tel_plot = PLOTS / f"{SHARD_TAG}_telemetry.png"
    fig.savefig(tel_plot, dpi=150)
    plt.show()
    plt.close(fig)

    showcase_picks = []
    showcase_specs = [
        (
            "Diffuse",
            lambda r: (
                r["model_used"] == "game_2x"
                and r["has_alpha"] == "0"
                and int(r["in_width"]) >= 256
            ),
        ),
        (
            "Normal Map",
            lambda r: (
                r.get("normal_mode") == "rgb_tangent"
                and int(r["in_width"]) >= 256
            ),
        ),
        (
            "Alpha Cutout",
            lambda r: r["has_alpha"] == "1" and int(r["in_width"]) >= 128,
        ),
        (
            "Small/Detail",
            lambda r: r["model_used"] == "game_2x" and int(r["in_width"]) == 128,
        ),
    ]
    for label, cond in showcase_specs:
        matches = [r for r in ok_rows if cond(r)]
        if matches:
            showcase_picks.append((label, matches[len(matches) // 2]))

    if showcase_picks:
        fig, axes = plt.subplots(
            len(showcase_picks),
            2,
            figsize=(10, 4 * len(showcase_picks)),
        )
        if len(showcase_picks) == 1:
            axes = np.array([axes])
        fig.suptitle(
            f"Before (1x Bicubic) vs After (2x AI) Showcase ({SHARD_TAG})",
            fontsize=14,
        )

        def to_rgb_preview(path: Path, target_size=None) -> np.ndarray:
            arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if arr is None:
                return np.zeros((64, 64, 3), dtype=np.uint8)
            if arr.ndim == 2:
                rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                if target_size is not None:
                    return cv2.resize(rgb, target_size, interpolation=cv2.INTER_CUBIC)
                return rgb
            if arr.shape[2] == 3:
                rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                if target_size is not None:
                    return cv2.resize(rgb, target_size, interpolation=cv2.INTER_CUBIC)
                return rgb
            rgba = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
            if target_size is not None:
                rgba = cv2.resize(rgba, target_size, interpolation=cv2.INTER_CUBIC)
            rgba_f = rgba.astype(np.float32)
            a = rgba_f[:, :, 3:4] / 255.0
            yy, xx = np.indices((rgba_f.shape[0], rgba_f.shape[1]))
            checker = np.where(((yy // 16 + xx // 16) % 2) == 0, 200.0, 145.0)
            bg = np.repeat(checker[:, :, None], 3, axis=2)
            comp = rgba_f[:, :, :3] * a + bg * (1.0 - a)
            return np.clip(np.round(comp), 0, 255).astype(np.uint8)

        for r_i, (label, row) in enumerate(showcase_picks):
            out_img = to_rgb_preview(OUT_ROOT / row["output_relpath"])
            oh, ow = out_img.shape[:2]
            in_up = to_rgb_preview(
                INPUT_ROOT / row["output_relpath"], target_size=(ow, oh)
            )
            cy, cx = oh // 2, ow // 2
            hs = min(96, oh // 2, ow // 2)
            fname = Path(row["output_relpath"]).name
            axes[r_i, 0].imshow(in_up[cy - hs : cy + hs, cx - hs : cx + hs])
            axes[r_i, 0].set_title(f"{label} ({fname}) - 1x Bicubic")
            axes[r_i, 0].axis("off")
            axes[r_i, 1].imshow(out_img[cy - hs : cy + hs, cx - hs : cx + hs])
            axes[r_i, 1].set_title(f"{label} ({row['model_used']}) - 2x AI ({ow}x{oh})")
            axes[r_i, 1].axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        show_plot = PLOTS / f"{SHARD_TAG}_showcase.png"
        fig.savefig(show_plot, dpi=150)
        plt.show()
        plt.close(fig)

    summary_df = pd.DataFrame([upscale_summary])
    print(summary_df.to_string(index=False), flush=True)
''',
    )

    # Section 11: Final Zip and Download Cell
    add_pair(
        """## 11. Final Output Archive and Download

Deletes temporary weights, chunk cursors, and worker scripts (`weights/`, `src/`),
writes any guarded stage errors, and packages all shard outputs into
`/kaggle/working/outputs.zip` using `ZIP_STORED` for PNGs. Each raw file under
`upscaled-textures/assets/` is unlinked immediately after being flushed to the zip so
`/kaggle/working/` never doubles disk usage past Kaggle's `~20.9 GB` limit and keeps
fewer than 30 files in the Output tab. Logs are written to the zip last so the
archived `logs/notebook.log` includes the final archive summary.""",
        r"""import zipfile
from IPython.display import FileLink, display

(METRICS / f"{SHARD_TAG}_failures.json").write_text(
    json.dumps(FAILURES, indent=2),
    encoding="utf-8",
)

for cleanup_dir in (WEIGHTS, SRC_DIR):
    if cleanup_dir.exists():
        shutil.rmtree(cleanup_dir, ignore_errors=True)
for temp_file in (
    METRICS / f"{SHARD_TAG}_chunks.json",
    LOGS / f"{SHARD_TAG}_cursor.txt",
):
    if temp_file.exists():
        temp_file.unlink()

ZIP_PATH = WORK / "outputs.zip"
ASSETS_DIR = OUT_ROOT / "assets"
EXCLUDE_PARTS = {
    "__pycache__",
    ".cache",
    ".ipynb_checkpoints",
    "cache",
    "tmp",
    "wandb",
    "weights",
    "src",
}
STORED_SUFFIXES = {
    ".zip",
    ".png",
    ".jpg",
    ".jpeg",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".gz",
    ".npz",
}

all_files = [
    path
    for path in WORK.rglob("*")
    if path.is_file()
    and path != ZIP_PATH
    and not path.name.endswith(".zip.tmp")
    and not any(part.startswith(".") for part in path.relative_to(WORK).parts)
    and not EXCLUDE_PARTS.intersection(path.relative_to(WORK).parts)
]
existing_assets = [p for p in all_files if ASSETS_DIR in p.parents]
if ZIP_PATH.exists() and not existing_assets:
    zip_gb = ZIP_PATH.stat().st_size / 1e9
    log(
        f"Existing {ZIP_PATH.name} ({zip_gb:.2f} GB) already finalized and "
        "upscaled-textures/assets/ cleaned, skipping re-archive."
    )
    display(FileLink(os.path.relpath(ZIP_PATH)))
else:
    asset_set = set(existing_assets)
    log_files = [p for p in all_files if LOGS in p.parents]
    log_set = set(log_files)
    meta_files = [p for p in all_files if p not in asset_set and p not in log_set]

    total_bytes = sum(path.stat().st_size for path in all_files)
    meta_bytes = sum(path.stat().st_size for path in meta_files) + sum(
        path.stat().st_size for path in log_files
    )
    max_asset_bytes = max(
        (path.stat().st_size for path in existing_assets), default=0
    )
    free_bytes = shutil.disk_usage(WORK).free
    min_needed_bytes = meta_bytes + max_asset_bytes * 32 + 512 * 1024 * 1024
    log(
        f"Preparing {ZIP_PATH.name}: {len(all_files)} files "
        f"({total_bytes / 1e9:.2f} GB), free={free_bytes / 1e9:.2f} GB "
        f"(streaming move mode for {len(existing_assets)} asset PNGs)"
    )

    assert free_bytes > min_needed_bytes, (
        f"Insufficient disk headroom in /kaggle/working: free={free_bytes / 1e9:.2f} GB, "
        f"need>{min_needed_bytes / 1e9:.2f} GB."
    )

    zip_tmp = ZIP_PATH.with_suffix(".zip.tmp")
    if zip_tmp.exists():
        zip_tmp.unlink()

    pending_unlink: list[Path] = []
    with zipfile.ZipFile(zip_tmp, "w", allowZip64=True) as archive:
        for path in progress(existing_assets, "Archiving and cleaning upscaled PNGs"):
            method = (
                zipfile.ZIP_STORED
                if path.suffix.lower() in STORED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            archive.write(path, path.relative_to(WORK), compress_type=method)
            pending_unlink.append(path)
            if len(pending_unlink) >= 32:
                if archive.fp is not None:
                    archive.fp.flush()
                for rm_path in pending_unlink:
                    rm_path.unlink()
                pending_unlink.clear()

        if pending_unlink:
            if archive.fp is not None:
                archive.fp.flush()
            for rm_path in pending_unlink:
                rm_path.unlink()
            pending_unlink.clear()

        for path in meta_files:
            method = (
                zipfile.ZIP_STORED
                if path.suffix.lower() in STORED_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            archive.write(path, path.relative_to(WORK), compress_type=method)

        log("Finalizing logs inside outputs.zip")
        for path in log_files:
            archive.write(
                path,
                path.relative_to(WORK),
                compress_type=zipfile.ZIP_DEFLATED,
            )

    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR, ignore_errors=True)

    with zipfile.ZipFile(zip_tmp, "r") as check_zf:
        entry_count = len(check_zf.infolist())
    assert entry_count == len(all_files), (
        f"Zip entry count mismatch: expected {len(all_files)}, got {entry_count}"
    )

    zip_tmp.replace(ZIP_PATH)
    zip_gb = ZIP_PATH.stat().st_size / 1e9
    free_after_gb = shutil.disk_usage(WORK).free / 1e9
    remaining_files = sum(1 for p in WORK.rglob("*") if p.is_file())
    log(
        f"Archived {entry_count} files ({total_bytes / 1e9:.2f} GB) into "
        f"{ZIP_PATH} ({zip_gb:.2f} GB), free={free_after_gb:.2f} GB, "
        f"Output files={remaining_files}"
    )
    if FAILURES:
        log(
            f"WARNING: {len(FAILURES)} guarded stage failure(s) recorded in "
            f"metrics/{SHARD_TAG}_failures.json"
        )
    display(FileLink(os.path.relpath(ZIP_PATH)))
""",
    )

    return cells


def load_existing_cell_ids(path: Path) -> list[str]:
    """Preserve existing cell IDs by position when regenerating an existing notebook."""
    if not path.exists():
        return []
    nb = nbformat.read(path, as_version=4)
    return [str(cell.get("id")) for cell in nb.cells if cell.get("id")]


def write_shard_notebook(out_path: Path, shard_index: int, num_shards: int) -> None:
    """Create and validate one nbformat v4.5 notebook with LF line endings."""
    existing_ids = load_existing_cell_ids(out_path)
    cells = build_cells(shard_index, num_shards)
    for idx, cell in enumerate(cells):
        if idx < len(existing_ids):
            cell["id"] = existing_ids[idx]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
    )
    nb.nbformat = 4
    nb.nbformat_minor = 5
    nbformat.validate(nb)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".ipynb.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(nbformat.writes(nb) + "\n")
    tmp.replace(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "notebooks",
        help="Directory where the shard notebooks are written.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for shard_index in range(NUM_SHARDS):
        part = shard_index + 1
        nb_path = args.out_dir / f"gta4-upscale-{part:02d}-shard{part}.ipynb"
        write_shard_notebook(nb_path, shard_index, NUM_SHARDS)
        print(f"Wrote {nb_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
