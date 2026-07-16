#!/usr/bin/env python3
"""Structured image processor for the local watermark-removal web app.

This script intentionally runs with the Python environment owned by the
``remove-ai-watermarks`` CLI.  The HTTP server itself stays dependency-light,
while this process can use OpenCV, Pillow, ONNX and (when installed) diffusion.
Every command writes one JSON object to stdout so the web layer never has to
guess whether a human-readable CLI message means success.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

logging.disable(logging.CRITICAL)


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, default=str))


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def report_for(path: Path) -> dict[str, Any]:
    from remove_ai_watermarks.identify import identify

    return asdict(identify(path, check_visible=True, check_invisible=True))


def dimensions(path: Path) -> tuple[int, int]:
    from remove_ai_watermarks.image_io import imread

    image = imread(path)
    if image is None:
        return 0, 0
    return int(image.shape[1]), int(image.shape[0])


def pixel_delta(before_path: Path, after_path: Path) -> dict[str, Any]:
    import cv2
    import numpy as np

    from remove_ai_watermarks.image_io import imread

    before = imread(before_path, cv2.IMREAD_UNCHANGED)
    after = imread(after_path, cv2.IMREAD_UNCHANGED)
    if before is None or after is None:
        return {"comparable": False, "changed": None, "changed_pixels": None, "ratio": None}
    if before.shape != after.shape:
        return {
            "comparable": False,
            "changed": True,
            "changed_pixels": None,
            "ratio": None,
            "reason": "shape_changed",
        }
    if before.ndim == 3:
        changed = np.any(before != after, axis=2)
    else:
        changed = before != after
    count = int(np.count_nonzero(changed))
    total = int(changed.size)
    bbox = None
    if count:
        ys, xs = np.where(changed)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return {
        "comparable": True,
        "changed": bool(count),
        "changed_pixels": count,
        "ratio": round(count / total, 8) if total else 0,
        "bbox": bbox,
    }


def capabilities() -> dict[str, Any]:
    import remove_ai_watermarks

    from remove_ai_watermarks.region_eraser import lama_available, migan_available

    torch_ready = module_available("torch")
    diffusion_runtime_ready = torch_ready and module_available("diffusers") and module_available("transformers")
    # Dependency imports alone do not make the multi-GB diffusion pipeline ready.
    # Hugging Face may leave a tiny revision plus large *.incomplete blobs after a
    # network interruption; presenting that state as "ready" caused users to wait
    # until the HTTP timeout.  Require usable cached snapshots for both SDXL and the
    # default canny ControlNet before enabling the button.
    model_cached = False
    if diffusion_runtime_ready and module_available("huggingface_hub"):
        with contextlib.suppress(Exception):
            from huggingface_hub import scan_cache_dir

            cached_sizes = {repo.repo_id: int(repo.size_on_disk) for repo in scan_cache_dir().repos}
            model_cached = (
                cached_sizes.get("stabilityai/stable-diffusion-xl-base-1.0", 0) > 500_000_000
                and cached_sizes.get("xinsir/controlnet-canny-sdxl-1.0", 0) > 500_000_000
            )
    diffusion_ready = diffusion_runtime_ready and model_cached
    device = "cpu"
    if torch_ready:
        import torch

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
    try:
        version = importlib.metadata.version("remove-ai-watermarks")
    except Exception:
        version = getattr(remove_ai_watermarks, "__version__", "unknown")
    return {
        "success": True,
        "engine": {"name": "remove-ai-watermarks", "version": version},
        "runtime": {"python": platform.python_version(), "machine": platform.machine(), "device": device},
        "features": {
            "visible": {"ready": True, "detail": "已知平台标识自动定位 + 局部修复"},
            "manual": {"ready": True, "detail": "画笔遮罩 / 矩形框选，适合任意位置水印"},
            "metadata": {"ready": True, "detail": "C2PA、EXIF、XMP、IPTC、TC260 AIGC"},
            "migan": {"ready": bool(migan_available()), "detail": "轻量 ONNX 内容修复"},
            "lama": {"ready": bool(lama_available()), "detail": "高质量 LaMa 内容修复"},
            "invisible": {
                "ready": bool(diffusion_ready),
                "runtime_ready": bool(diffusion_runtime_ready),
                "model_cached": bool(model_cached),
                "detail": (
                    "SynthID / StableSignature / TreeRing 像素再生成"
                    if diffusion_ready
                    else "扩散运行环境已安装，但 SDXL / ControlNet 模型尚未完整缓存"
                ),
                "device": device,
                "requires_model_download": bool(diffusion_runtime_ready and not model_cached),
            },
        },
        "limits": [
            "SynthID 像素水印没有公开的本地通用解码器；检测主要依赖来源元数据代理。",
            "隐藏水印清理通过扩散再生成改变像素，可能轻微改变文字、脸部或细节。",
            "任意可见水印若与主体文字重叠，建议使用精细画笔遮罩而不是整块框选。",
        ],
    }


def copy_to(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def apply_visible(source: Path, output: Path, sensitivity: str, backend: str) -> list[str]:
    from remove_ai_watermarks import api

    _result, removed = api.remove_visible(
        source,
        output,
        sensitivity=sensitivity,
        backend=backend,
        strip_metadata=False,
        write_noop=False,
    )
    return removed


def apply_manual(
    source: Path,
    output: Path,
    backend: str,
    regions: list[list[int]],
    mask_path: Path | None,
    dilate: int,
) -> None:
    import cv2

    from remove_ai_watermarks import image_io
    from remove_ai_watermarks.region_eraser import erase, migan_available

    image, alpha = image_io.read_bgr_and_alpha(source)
    if image is None:
        raise ValueError("无法读取图片像素")
    mask = None
    if mask_path and mask_path.exists():
        mask = image_io.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError("无法读取手动画笔遮罩")
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    boxes = [tuple(int(v) for v in box) for box in regions if len(box) == 4]
    # The upstream ``auto`` preference chooses big-LaMa whenever ONNX is present,
    # which can peak near 4.7 GB.  For an interactive local web app, MI-GAN is the
    # safer automatic default; users can still select LaMa explicitly.
    effective_backend = "migan" if backend == "auto" and migan_available() else ("cv2" if backend == "auto" else backend)
    result = erase(image, boxes=boxes or None, mask=mask, backend=effective_backend, dilate=dilate)
    output.parent.mkdir(parents=True, exist_ok=True)
    image_io.write_bgr_with_alpha(output, result, alpha)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("处理结果写入失败")


def apply_invisible(source: Path, output: Path, args: argparse.Namespace, signal_source: Path | None = None) -> None:
    from remove_ai_watermarks.identify import has_invisible_target
    from remove_ai_watermarks.invisible_engine import InvisibleEngine, is_available

    if not is_available():
        raise RuntimeError("隐藏水印引擎未安装：需要 torch、diffusers、transformers")
    # A visible-removal pass re-encodes the intermediate image and may discard the
    # metadata proxy used to gate SynthID.  Always evaluate the original upload's
    # provenance, while regenerating the latest pixel result.
    if not args.force and not has_invisible_target(signal_source or source):
        raise LookupError("未检测到可验证的隐藏水印信号；若确认来自 AI 平台，请勾选强制像素再生成")

    messages: list[str] = []
    engine = InvisibleEngine(
        device=None if args.device == "auto" else args.device,
        pipeline=args.pipeline,
        progress_callback=messages.append,
    )
    engine.remove_watermark(
        image_path=source,
        output_path=output,
        strength=args.strength,
        num_inference_steps=args.steps,
        seed=args.seed,
        max_resolution=args.max_resolution,
        min_resolution=args.min_resolution,
        adaptive_polish=True,
        tile=args.tile,
        tile_size=1024,
        tile_overlap=128,
    )


def process(args: argparse.Namespace) -> dict[str, Any]:
    from remove_ai_watermarks.metadata import remove_ai_metadata

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    before = report_for(source)
    width, height = dimensions(source)
    actions: list[dict[str, Any]] = []
    warnings: list[str] = []
    removed_marks: list[str] = []
    hidden_attempted = False
    hidden_done = False
    hidden_reason: str | None = None
    started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="raiw_steps_") as tmp:
        tmp_path = Path(tmp)
        current = source
        mode = args.mode

        visible_evidence = any(
            str(signal.get("name", "")).startswith("visible_") for signal in before.get("signals", [])
        )
        # Dense posters and infographics contain many logo-like corner shapes.  A
        # second unrestricted detector pass can turn those into false positive
        # Jimeng/Gemini removals even though the identify report found no visible
        # mark.  Smart mode therefore edits pixels only when its preceding report
        # supplied explicit visible-mark evidence.  The explicit `visible`/`full`
        # modes remain available when the user intentionally wants a forced scan.
        should_clean_visible = mode in {"visible", "full"} or (mode == "smart" and visible_evidence)
        if should_clean_visible:
            visible_out = tmp_path / f"visible{source.suffix.lower()}"
            removed_marks = apply_visible(current, visible_out, args.sensitivity, args.backend)
            if removed_marks and visible_out.exists():
                current = visible_out
                actions.append({"type": "visible", "ok": True, "marks": removed_marks, "backend": args.backend})
            else:
                actions.append({"type": "visible", "ok": False, "marks": [], "reason": "not_detected"})
        elif mode == "smart":
            actions.append({"type": "visible", "ok": False, "marks": [], "reason": "no_visible_signal"})

        if mode == "manual":
            regions = json.loads(args.regions or "[]")
            mask_path = Path(args.mask).resolve() if args.mask else None
            if not regions and not mask_path:
                raise ValueError("请先用画笔涂抹或框选需要移除的区域")
            manual_out = tmp_path / f"manual{source.suffix.lower()}"
            apply_manual(current, manual_out, args.backend, regions, mask_path, args.dilate)
            current = manual_out
            actions.append(
                {
                    "type": "manual",
                    "ok": True,
                    "backend": args.backend,
                    "regions": len(regions),
                    "mask": bool(mask_path),
                }
            )

        # Keep the default/smart path interactive.  AI provenance metadata (for
        # example Doubao's TC260 label) proves the source, but it does NOT prove a
        # removable SynthID/StableSignature/TreeRing payload is present.  Treating
        # metadata alone as permission to launch diffusion regeneration made an
        # otherwise 2-4 second visible cleanup spend minutes downloading/loading a
        # model.  Pixel regeneration is now explicit via the invisible/full modes.
        wants_hidden = mode in {"invisible", "full"}
        if wants_hidden:
            hidden_attempted = True
            hidden_out = tmp_path / f"hidden{source.suffix.lower()}"
            try:
                apply_invisible(current, hidden_out, args, signal_source=source)
                if hidden_out.exists():
                    current = hidden_out
                    hidden_done = True
                    actions.append({"type": "invisible", "ok": True, "pipeline": args.pipeline})
            except LookupError as exc:
                hidden_reason = "no_verifiable_signal"
                warnings.append(str(exc))
                actions.append({"type": "invisible", "ok": False, "reason": "no_verifiable_signal"})
            except RuntimeError as exc:
                hidden_reason = "engine_unavailable"
                warnings.append(str(exc))
                actions.append({"type": "invisible", "ok": False, "reason": "engine_unavailable"})

        # Metadata stripping is always the last step for every cleanup mode.
        metadata_out = output
        if current == source:
            copy_to(source, metadata_out)
        else:
            copy_to(current, metadata_out)
        remove_ai_metadata(metadata_out, metadata_out)
        actions.append({"type": "metadata", "ok": True})

    after = report_for(output)
    delta = pixel_delta(source, output)
    platform_hint = (before.get("platform") or "").lower()
    known_visible_platform = any(k in platform_hint for k in ("doubao", "jimeng", "gemini", "samsung", "豆包", "即梦"))
    needs_manual = bool(known_visible_platform and not removed_marks and mode in {"smart", "visible", "full"})

    if needs_manual:
        warnings.append("识别到平台来源，但自动定位没有达到安全阈值；请用精细画笔只覆盖水印字形。")
    if hidden_attempted and not hidden_done:
        if hidden_reason == "no_verifiable_signal" and not before.get("ai_from_metadata"):
            status = "needs_confirmation"
        else:
            status = "partial" if delta.get("changed") or before.get("ai_from_metadata") else "unavailable"
    elif mode == "manual" and delta.get("changed"):
        status = "removed"
    elif removed_marks:
        status = "removed"
    elif before.get("ai_from_metadata"):
        status = "metadata_only"
    elif delta.get("changed"):
        status = "changed"
    else:
        status = "no_change"

    return {
        "success": status in {"removed", "metadata_only", "changed"} and not needs_manual,
        "status": status,
        "needs_manual": needs_manual,
        "output_exists": output.exists(),
        "dimensions": {"width": width, "height": height},
        "actions": actions,
        "warnings": warnings,
        "before": before,
        "after": after,
        "pixel_delta": delta,
        "elapsed": round(time.monotonic() - started, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities")
    identify_parser = sub.add_parser("identify")
    identify_parser.add_argument("source")

    p = sub.add_parser("process")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["smart", "visible", "manual", "metadata", "invisible", "full"], default="smart")
    p.add_argument("--backend", choices=["auto", "cv2", "migan", "lama"], default="auto")
    p.add_argument("--sensitivity", choices=["auto", "strict", "assume_ai"], default="auto")
    p.add_argument("--regions", default="[]")
    p.add_argument("--mask")
    p.add_argument("--dilate", type=int, default=2)
    p.add_argument("--pipeline", choices=["controlnet", "sdxl"], default="controlnet")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--strength", type=float)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int)
    p.add_argument("--max-resolution", type=int, default=0)
    p.add_argument("--min-resolution", type=int, default=1024)
    p.add_argument("--tile", action="store_true")
    p.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.command == "capabilities":
            emit(capabilities())
        elif args.command == "identify":
            path = Path(args.source).resolve()
            width, height = dimensions(path)
            emit({"success": True, "dimensions": {"width": width, "height": height}, "report": report_for(path)})
        else:
            emit(process(args))
    except Exception as exc:
        emit({"success": False, "status": "failed", "error": str(exc), "error_type": type(exc).__name__})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
