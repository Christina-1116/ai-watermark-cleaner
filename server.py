#!/usr/bin/env python3
"""Local HTTP service for the watermark-removal workbench."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"
PROCESSOR = ROOT / "processor.py"
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
TOOL_PYTHON = Path(os.environ.get("WATERMARK_PYTHON", str(VENV_PYTHON)))
LOCAL_SOURCE = ROOT / "remove-ai-watermarks/src"
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".heic", ".heif"}
MAX_BODY = 120 * 1024 * 1024


def parse_multipart(body: bytes, content_type: str) -> dict[str, list[dict[str, object]]]:
    if "multipart/form-data" not in (content_type or ""):
        raise ValueError("请求必须使用 multipart/form-data")
    match = re.search(r"boundary=(?:\"([^\"]+)\"|([^;\s]+))", content_type)
    if not match:
        raise ValueError("上传请求缺少 boundary")
    boundary = (match.group(1) or match.group(2)).encode()
    parts: dict[str, list[dict[str, object]]] = {}
    for segment in body.split(b"--" + boundary):
        segment = segment.strip(b"\r\n")
        if not segment or segment == b"--" or b"\r\n\r\n" not in segment:
            continue
        raw_headers, payload = segment.split(b"\r\n\r\n", 1)
        headers = raw_headers.decode("utf-8", errors="replace")
        disposition = re.search(
            r'Content-Disposition:\s*form-data;\s*name="([^"]+)"(?:;\s*filename="([^"]*)")?',
            headers,
            re.I,
        )
        if not disposition:
            continue
        payload = payload[:-2] if payload.endswith(b"\r\n") else payload
        name, filename = disposition.group(1), disposition.group(2)
        parts.setdefault(name, []).append({"filename": filename, "data": payload})
    return parts


def field(parts: dict[str, list[dict[str, object]]], name: str, default: str = "") -> str:
    values = parts.get(name)
    if not values:
        return default
    raw = values[0].get("data", b"")
    return bytes(raw).decode("utf-8", errors="replace")


def clean_filename(name: str) -> str:
    name = Path(name or "image.png").name
    return re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", name)[:160] or "image.png"


def extension_for(name: str) -> str:
    ext = Path(name).suffix.lower()
    return ext if ext in ALLOWED_EXT else ".png"


def mime_for(ext: str) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".heic": "image/heic",
        ".heif": "image/heif",
    }.get(ext, "application/octet-stream")


def processor_command(*args: str, timeout: int = 3600) -> dict:
    if not TOOL_PYTHON.exists():
        raise RuntimeError("运行环境尚未安装，请先运行安装脚本（macOS：双击 安装.command）")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(LOCAL_SOURCE) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [str(TOOL_PYTHON), str(PROCESSOR), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        detail = completed.stderr.strip()[-1200:] or "处理器没有返回结果"
        raise RuntimeError(detail)
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"处理器返回格式错误：{lines[-1][:300]}") from exc
    if completed.returncode and not payload.get("error"):
        payload["error"] = completed.stderr.strip()[-1200:] or "处理失败"
    return payload


def save_mask(parts: dict, temp: Path) -> Path | None:
    data_url = field(parts, "mask")
    if not data_url:
        return None
    match = re.match(r"data:image/[^;]+;base64,(.+)", data_url, re.S)
    if not match:
        raise ValueError("画笔遮罩格式无效")
    mask = temp / "mask.png"
    mask.write_bytes(base64.b64decode(match.group(1), validate=True))
    return mask


def process_uploaded(file_info: dict, parts: dict, temp: Path, index: int = 0) -> tuple[dict, Path, str]:
    original_name = clean_filename(str(file_info.get("filename") or f"image_{index}.png"))
    ext = extension_for(original_name)
    token = uuid.uuid4().hex[:10]
    source = temp / f"source_{token}{ext}"
    output = temp / f"output_{token}{ext}"
    source.write_bytes(bytes(file_info.get("data") or b""))
    if not source.stat().st_size:
        raise ValueError("上传文件为空")

    mode = field(parts, "mode", "smart")
    backend = field(parts, "backend", "auto")
    sensitivity = field(parts, "sensitivity", "auto")
    regions = field(parts, "regions", "[]")
    pipeline = field(parts, "pipeline", "controlnet")
    mask = save_mask(parts, temp) if mode == "manual" else None

    command = [
        "process", "--source", str(source), "--output", str(output),
        "--mode", mode, "--backend", backend, "--sensitivity", sensitivity,
        "--regions", regions, "--pipeline", pipeline,
        "--steps", field(parts, "steps", "50"),
        "--dilate", field(parts, "dilate", "2"),
        "--max-resolution", field(parts, "max_resolution", "0"),
        "--min-resolution", field(parts, "min_resolution", "1024"),
    ]
    if mask:
        command += ["--mask", str(mask)]
    if field(parts, "strength"):
        command += ["--strength", field(parts, "strength")]
    if field(parts, "seed"):
        command += ["--seed", field(parts, "seed")]
    if field(parts, "force") == "true":
        command.append("--force")
    if field(parts, "tile") == "true":
        command.append("--tile")

    # Normal cleanup is expected to finish in seconds.  Bound it so a broken
    # backend cannot leave the browser spinning for an hour; only explicitly
    # selected diffusion regeneration receives the longer budget.
    timeout = 900 if mode in {"invisible", "full"} else 120
    report = processor_command(*command, timeout=timeout)
    report["original_filename"] = original_name
    report["filename"] = f"{Path(original_name).stem}_clean{ext}"
    return report, output, ext


class Handler(BaseHTTPRequestHandler):
    server_version = "WatermarkWorkbench/2.0"

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[server] {self.client_address[0]} - {fmt % args}")

    def do_OPTIONS(self) -> None:
        self._send(204, b"")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if path == "/api/capabilities":
            try:
                self._json(200, processor_command("capabilities", timeout=30))
            except Exception as exc:
                self._json(503, {"success": False, "error": str(exc)})
            return
        asset = (ROOT / path.lstrip("/")).resolve()
        try:
            asset.relative_to(ROOT)
        except ValueError:
            self._json(403, {"error": "forbidden"})
            return
        if asset.is_file():
            self._send(200, asset.read_bytes(), mimetypes.guess_type(asset.name)[0] or "application/octet-stream")
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in {"/api/identify", "/api/process", "/api/remove", "/api/batch"}:
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                raise ValueError("请求内容为空")
            if length > MAX_BODY:
                self._json(413, {"error": "单次上传不能超过 120 MB"})
                return
            parts = parse_multipart(self.rfile.read(length), self.headers.get("Content-Type", ""))
            files = [item for item in parts.get("file", []) if item.get("data")]
            if not files:
                raise ValueError("请选择图片")
            with tempfile.TemporaryDirectory(prefix="raiw_web_") as tmp_name:
                temp = Path(tmp_name)
                if path == "/api/identify":
                    name = clean_filename(str(files[0].get("filename") or "image.png"))
                    source = temp / f"source{extension_for(name)}"
                    source.write_bytes(bytes(files[0]["data"]))
                    self._json(200, processor_command("identify", str(source), timeout=120))
                elif path == "/api/batch":
                    self._handle_batch(files, parts, temp)
                else:
                    if path == "/api/remove" and not parts.get("mode"):
                        parts["mode"] = [{"filename": None, "data": b"smart"}]
                    self._handle_single(files[0], parts, temp)
        except subprocess.TimeoutExpired:
            self._json(504, {"success": False, "status": "failed", "error": "处理超时，请降低图片尺寸或隐藏水印步数"})
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"success": False, "status": "failed", "error": str(exc)})
        except Exception as exc:
            self._json(500, {"success": False, "status": "failed", "error": str(exc)})

    def _handle_single(self, file_info: dict, parts: dict, temp: Path) -> None:
        report, output, ext = process_uploaded(file_info, parts, temp)
        if output.exists():
            report["data"] = f"data:{mime_for(ext)};base64," + base64.b64encode(output.read_bytes()).decode("ascii")
        status = 200 if report.get("status") != "failed" else 422
        self._json(status, report)

    def _handle_batch(self, files: list[dict], parts: dict, temp: Path) -> None:
        archive = io.BytesIO()
        reports: list[dict] = []
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for index, file_info in enumerate(files[:30]):
                try:
                    report, output, _ext = process_uploaded(file_info, parts, temp, index)
                    reports.append({k: v for k, v in report.items() if k != "data"})
                    if output.exists():
                        bundle.writestr(report["filename"], output.read_bytes())
                except Exception as exc:
                    reports.append({"success": False, "status": "failed", "filename": file_info.get("filename"), "error": str(exc)})
            bundle.writestr("处理报告.json", json.dumps(reports, ensure_ascii=False, indent=2))
        self._json(
            200,
            {
                "success": any(item.get("success") for item in reports),
                "count": len(reports),
                "reports": reports,
                "filename": f"去水印处理结果_{len(reports)}张.zip",
                "data": "data:application/zip;base64," + base64.b64encode(archive.getvalue()).decode("ascii"),
            },
        )


def run(host: str = "127.0.0.1", port: int = 8080) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"水印清理工作台已启动：http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run()
