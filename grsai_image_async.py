# -*- coding: utf-8 -*-

import base64
import io
import json
import os
import threading
import time
from datetime import datetime

import numpy as np
import requests
import torch
from PIL import Image

import folder_paths


DEFAULT_API_BASE = "https://grsaiapi.com"
CHINA_API_BASE = "https://grsai.dakka.com.cn"
API_BASES = [CHINA_API_BASE, DEFAULT_API_BASE]
NODE_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_FILE = os.path.join(NODE_DIR, "grsai_image_tasks.json")
TASK_LOCK = threading.Lock()

REQUEST_TIMEOUT_SECONDS = 180
DOWNLOAD_TIMEOUT_SECONDS = 300

GPT_MODELS = [
    "gpt-image-2",
    "gpt-image-2-vip",
]

NANO_MODELS = [
    "nano-banana-fast",
    "nano-banana",
    "nano-banana-2",
    "nano-banana-2-cl",
    "nano-banana-2-2k-cl",
    "nano-banana-2-4k-cl",
    "nano-banana-pro",
    "nano-banana-pro-vt",
    "nano-banana-pro-cl",
    "nano-banana-pro-vip",
    "nano-banana-pro-4k-vip",
]

MODEL_OPTIONS = GPT_MODELS + NANO_MODELS
ASPECT_RATIO_OPTIONS = [
    "auto",
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "5:4",
    "4:5",
    "21:9",
    "1:4",
    "4:1",
    "1:8",
    "8:1",
]
IMAGE_SIZE_OPTIONS = ["1K", "2K", "4K"]
QUALITY_OPTIONS = ["自动", "低", "中", "高"]
QUALITY_MAP = {
    "自动": "auto",
    "低": "low",
    "中": "medium",
    "高": "high",
}

ACTIVE_STATUSES = {"pending", "queued", "running", "processing", "in_progress", "created", "submitted"}
SUCCESS_STATUSES = {"succeeded", "success", "completed", "finished"}
FAILED_STATUSES = {"failed", "error", "cancelled", "failure"}
TERMINAL_STATUSES = SUCCESS_STATUSES | FAILED_STATUSES | {"downloaded"}


def get_api_key(input_key):
    return input_key.strip() if input_key and input_key.strip() else ""


def _headers(api_key):
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0",
        "Connection": "close",
    }


def _safe_json(response):
    try:
        return response.json()
    except Exception:
        return {"raw_text": response.text}


def _format_error(payload):
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("code") or error)
        for key in ("msg", "message", "error", "raw_text"):
            value = payload.get(key)
            if value:
                return str(value)
        return json.dumps(payload, ensure_ascii=False)
    return str(payload)


def _read_tasks():
    if not os.path.exists(TASK_FILE):
        return {}
    try:
        with open(TASK_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _write_tasks(tasks):
    with open(TASK_FILE, "w", encoding="utf-8") as handle:
        json.dump(tasks, handle, ensure_ascii=False, indent=2)


def _next_submit_order(tasks):
    orders = [task.get("submit_order", 0) for task in tasks.values() if isinstance(task, dict)]
    return (max(orders) if orders else 0) + 1


def _save_task(task_id, **fields):
    with TASK_LOCK:
        tasks = _read_tasks()
        task = tasks.get(task_id, {})
        if not task:
            task["submit_order"] = _next_submit_order(tasks)
        task.update(fields)
        tasks[task_id] = task
        _write_tasks(tasks)


def _tensor_to_png_bytes(image_tensor):
    if getattr(image_tensor, "ndim", 0) == 4:
        image_tensor = image_tensor[0]
    if hasattr(image_tensor, "detach"):
        array = image_tensor.detach().cpu().numpy()
    else:
        array = image_tensor.cpu().numpy()
    image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _tensor_to_data_url(image_tensor):
    encoded = base64.b64encode(_tensor_to_png_bytes(image_tensor)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _collect_image_urls(*image_inputs):
    urls = []
    for image in image_inputs:
        if image is not None:
            urls.append(_tensor_to_data_url(image))
    return urls


def _pil_to_tensor(image):
    image = image.convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _blank_image():
    return _pil_to_tensor(Image.new("RGB", (64, 64), (0, 0, 0)))


def _images_to_tensor(images):
    if not images:
        return _blank_image()
    width, height = images[0].size
    tensors = []
    for image in images:
        if image.size != (width, height):
            image = image.resize((width, height), Image.LANCZOS)
        tensors.append(_pil_to_tensor(image))
    return torch.cat(tensors, dim=0)


def _safe_filename(value):
    invalid = '<>:"/\\|?*'
    for char in invalid:
        value = value.replace(char, "_")
    return value[:180]


def _download_image(url):
    response = requests.get(url, timeout=DOWNLOAD_TIMEOUT_SECONDS, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert("RGB"), response.content


def _extract_task_id(payload):
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if isinstance(data, dict):
        task_id = data.get("id") or data.get("task_id")
        if task_id:
            return str(task_id)
    return payload.get("id") or payload.get("task_id")


def _extract_result_payload(payload):
    if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
        return payload["data"]
    return payload if isinstance(payload, dict) else {}


def _extract_image_urls(result):
    urls = []
    for item in result.get("results") or []:
        if isinstance(item, str) and item.startswith("http"):
            urls.append(item)
        elif isinstance(item, dict):
            url = item.get("url") or item.get("image_url")
            if isinstance(url, str) and url.startswith("http"):
                urls.append(url)
    url = result.get("url")
    if isinstance(url, str) and url.startswith("http") and url not in urls:
        urls.append(url)
    return urls


def _result_text(result):
    parts = []
    for item in result.get("results") or []:
        if isinstance(item, dict) and item.get("content"):
            parts.append(str(item["content"]))
    return "\n\n".join(parts)


def _is_success(result):
    status = str(result.get("status") or "").lower()
    progress = result.get("progress")
    return status in SUCCESS_STATUSES or progress == 100 or str(progress) == "100"


def _is_failed(result):
    status = str(result.get("status") or "").lower()
    return status in FAILED_STATUSES


def _endpoint_for_model(api_base, model):
    path = "/v1/draw/completions" if model in GPT_MODELS else "/v1/draw/nano-banana"
    return api_base.rstrip("/") + path


def _map_gpt_size(aspect_ratio, image_size):
    mapping = {
        ("auto", "1K"): "1024x1024",
        ("auto", "2K"): "2048x2048",
        ("auto", "4K"): "2048x2048",
        ("1:1", "1K"): "1024x1024",
        ("1:1", "2K"): "2048x2048",
        ("1:1", "4K"): "2048x2048",
        ("16:9", "1K"): "1536x1024",
        ("16:9", "2K"): "2048x1152",
        ("16:9", "4K"): "3840x2160",
        ("9:16", "1K"): "1024x1536",
        ("9:16", "2K"): "1152x2048",
        ("9:16", "4K"): "2160x3840",
        ("4:3", "1K"): "1024x768",
        ("4:3", "2K"): "2048x1536",
        ("3:4", "1K"): "768x1024",
        ("3:4", "2K"): "1536x2048",
        ("3:2", "1K"): "1536x1024",
        ("3:2", "2K"): "2048x1365",
        ("2:3", "1K"): "1024x1536",
        ("2:3", "2K"): "1365x2048",
        ("21:9", "1K"): "1792x768",
        ("21:9", "2K"): "2560x1080",
    }
    return mapping.get((aspect_ratio, image_size), mapping.get((aspect_ratio, "1K"), "1024x1024"))


def _normalize_quality(quality):
    return QUALITY_MAP.get(quality, quality)


def _build_payload(model, prompt, aspect_ratio, image_size, quality, image_urls):
    quality_value = _normalize_quality(quality)
    payload = {
        "model": model,
        "prompt": prompt,
        "urls": image_urls,
        "webHook": "-1",
        "shutProgress": False,
    }
    if model in GPT_MODELS:
        payload["aspectRatio"] = _map_gpt_size(aspect_ratio, image_size)
        if quality_value != "auto":
            payload["quality"] = quality_value
    else:
        payload["aspectRatio"] = aspect_ratio
        payload["imageSize"] = image_size
    if not image_urls:
        payload.pop("urls")
    return payload


def _submit_image_task(api_key, api_base, payload):
    response = requests.post(
        _endpoint_for_model(api_base, payload["model"]),
        headers=_headers(api_key),
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    data = _safe_json(response)
    if response.status_code >= 400:
        raise ValueError(f"HTTP {response.status_code}: {_format_error(data)}")
    task_id = _extract_task_id(data)
    if not task_id:
        result = _extract_result_payload(data)
        if _is_success(result) and _extract_image_urls(result):
            task_id = result.get("id") or f"inline_{int(time.time())}"
        else:
            raise ValueError(f"submit response missing task id: {_format_error(data)}")
    return task_id, data


def _submit_image_task_auto(api_key, payload):
    errors = []
    for api_base in API_BASES:
        try:
            task_id, data = _submit_image_task(api_key, api_base, payload)
            return task_id, data, api_base
        except Exception as exc:
            errors.append(f"{api_base}: {exc}")
    raise ValueError(" | ".join(errors))


def _query_result(api_key, api_base, task_id):
    response = requests.post(
        api_base.rstrip("/") + "/v1/draw/result",
        headers=_headers(api_key),
        json={"id": task_id},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    data = _safe_json(response)
    if response.status_code >= 400:
        raise ValueError(f"HTTP {response.status_code}: {_format_error(data)}")
    if isinstance(data, dict) and data.get("code") not in (None, 0):
        raise ValueError(_format_error(data))
    return _extract_result_payload(data), data


def _query_result_auto(api_key, task_id, preferred_api_base=""):
    api_bases = []
    if preferred_api_base:
        api_bases.append(preferred_api_base)
    for api_base in API_BASES:
        if api_base not in api_bases:
            api_bases.append(api_base)

    errors = []
    for api_base in api_bases:
        try:
            result, raw = _query_result(api_key, api_base, task_id)
            return result, raw, api_base
        except Exception as exc:
            errors.append(f"{api_base}: {exc}")
    raise ValueError(" | ".join(errors))


def _download_result_images(task_id, model, urls):
    images = []
    paths = []
    output_dir = folder_paths.get_output_directory()
    for index, url in enumerate(urls, start=1):
        image, content = _download_image(url)
        ext = ".png"
        filename = _safe_filename(f"grsai_{model}_{task_id}_{index}{ext}")
        output_path = os.path.join(output_dir, filename)
        with open(output_path, "wb") as handle:
            handle.write(content)
        images.append(image)
        paths.append(output_path)
    return images, paths


def _task_sort_key(item):
    task_id, task = item
    return (task.get("submit_order", 0), task.get("submitted_at", ""), task_id)


def _select_task(explicit_task_id=""):
    tasks = _read_tasks()
    if explicit_task_id and explicit_task_id.strip():
        task_id = explicit_task_id.strip()
        return task_id, tasks.get(task_id, {})
    for task_id, task in sorted(tasks.items(), key=_task_sort_key):
        if task.get("status") != "downloaded":
            return task_id, task
    return None, None


def _poll_until_ready(api_key, task_id, timeout_seconds, poll_interval, preferred_api_base=""):
    deadline = time.time() + max(0, int(timeout_seconds))
    last_result = {}
    last_raw = {}
    while True:
        result, raw, api_base = _query_result_auto(api_key, task_id, preferred_api_base)
        preferred_api_base = api_base
        last_result = result
        last_raw = raw
        if _is_success(result) and _extract_image_urls(result):
            return result, raw
        if _is_failed(result):
            error = result.get("error") or result.get("failure_reason") or _format_error(raw)
            raise ValueError(f"task failed: {error}")
        if time.time() >= deadline:
            return last_result, last_raw
        time.sleep(max(1, int(poll_interval)))


class GrsaiSubmitImageTask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "API密钥": ("STRING", {"default": "", "multiline": False}),
                "模型": (MODEL_OPTIONS, {"default": "nano-banana-fast"}),
                "提示词": ("STRING", {"default": "一张干净的产品海报，电影感灯光，高级质感", "multiline": True}),
                "图像比例": (ASPECT_RATIO_OPTIONS, {"default": "auto"}),
                "图像尺寸": (IMAGE_SIZE_OPTIONS, {"default": "1K"}),
                "质量": (QUALITY_OPTIONS, {"default": "自动"}),
            },
            "optional": {
                "图片1": ("IMAGE",),
                "图片2": ("IMAGE",),
                "图片3": ("IMAGE",),
                "图片4": ("IMAGE",),
                "图片5": ("IMAGE",),
                "图片6": ("IMAGE",),
                "图片7": ("IMAGE",),
                "图片8": ("IMAGE",),
                "图片9": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("任务ID", "执行信息")
    FUNCTION = "submit"
    CATEGORY = "Grsai/Image Async"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def submit(self, **kwargs):
        api_key = kwargs.get("API密钥", "")
        model = kwargs.get("模型", "nano-banana-fast")
        prompt = kwargs.get("提示词", "")
        aspect_ratio = kwargs.get("图像比例", "auto")
        image_size = kwargs.get("图像尺寸", "1K")
        quality = kwargs.get("质量", "自动")
        key = get_api_key(api_key)
        if not key:
            return ("", "缺少 API Key")

        image_urls = _collect_image_urls(*(kwargs.get(f"图片{i}") for i in range(1, 10)))
        payload = _build_payload(model, prompt, aspect_ratio, image_size, quality, image_urls)

        try:
            task_id, raw, api_base = _submit_image_task_auto(key, payload)
            _save_task(
                task_id,
                model=model,
                prompt=prompt,
                api_base=api_base,
                submitted_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status="submitted",
                progress=0,
                image_count=len(image_urls),
                request_payload=payload,
                raw_submit=raw,
            )
            return (task_id, f"[{model}] 提交成功: {task_id}")
        except Exception as exc:
            return ("", f"[{model}] 提交失败: {exc}")


class GrsaiDownloadImageResult:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "API密钥": ("STRING", {"default": "", "multiline": False}),
                "任务ID": ("STRING", {"default": "", "multiline": False}),
                "等待秒数": ("INT", {"default": 10, "min": 0, "max": 1800}),
                "轮询间隔": ("INT", {"default": 3, "min": 1, "max": 60}),
                "下载后标记完成": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("图片", "执行信息", "原始JSON")
    FUNCTION = "download"
    CATEGORY = "Grsai/Image Async"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def download(self, **kwargs):
        api_key = kwargs.get("API密钥", "")
        task_id = kwargs.get("任务ID", "")
        wait_seconds = kwargs.get("等待秒数", 10)
        poll_interval = kwargs.get("轮询间隔", 3)
        mark_downloaded = kwargs.get("下载后标记完成", True)
        key = get_api_key(api_key)
        if not key:
            return (_blank_image(), "缺少 API Key", "")

        selected_task_id, task = _select_task(task_id)
        if not selected_task_id:
            return (_blank_image(), "没有可下载的图像任务", "")

        model = task.get("model", "image")

        try:
            result, raw = _poll_until_ready(key, selected_task_id, wait_seconds, poll_interval, task.get("api_base", ""))
            urls = _extract_image_urls(result)
            if not urls:
                progress = result.get("progress", "?")
                status = result.get("status", "running")
                _save_task(selected_task_id, status=status, progress=progress, raw_query=raw)
                return (_blank_image(), f"[{model}] 尚未完成: {selected_task_id} | {status} {progress}%", json.dumps(raw, ensure_ascii=False, indent=2))

            images, paths = _download_result_images(selected_task_id, model, urls)
            status = "downloaded" if mark_downloaded else str(result.get("status") or "succeeded")
            _save_task(
                selected_task_id,
                status=status,
                progress=result.get("progress", 100),
                result_urls=urls,
                image_paths=paths,
                downloaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                raw_query=raw,
            )
            report = f"[{model}] 已下载 {len(images)} 张图片: {selected_task_id}"
            return (_images_to_tensor(images), report, json.dumps(raw, ensure_ascii=False, indent=2))
        except Exception as exc:
            _save_task(selected_task_id, last_error=str(exc))
            return (_blank_image(), f"[{model}] 下载失败: {exc}", "")


class GrsaiGenerateOneImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "API密钥": ("STRING", {"default": "", "multiline": False}),
                "模型": (MODEL_OPTIONS, {"default": "nano-banana-fast"}),
                "提示词": ("STRING", {"default": "一张干净的产品海报，电影感灯光，高级质感", "multiline": True}),
                "图像比例": (ASPECT_RATIO_OPTIONS, {"default": "auto"}),
                "图像尺寸": (IMAGE_SIZE_OPTIONS, {"default": "1K"}),
                "质量": (QUALITY_OPTIONS, {"default": "自动"}),
                "等待秒数": ("INT", {"default": 300, "min": 10, "max": 1800}),
                "轮询间隔": ("INT", {"default": 5, "min": 1, "max": 60}),
            },
            "optional": {
                "图片1": ("IMAGE",),
                "图片2": ("IMAGE",),
                "图片3": ("IMAGE",),
                "图片4": ("IMAGE",),
                "图片5": ("IMAGE",),
                "图片6": ("IMAGE",),
                "图片7": ("IMAGE",),
                "图片8": ("IMAGE",),
                "图片9": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("图片", "任务ID", "文本", "原始JSON")
    FUNCTION = "generate"
    CATEGORY = "Grsai/Image"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def generate(self, **kwargs):
        api_key = kwargs.get("API密钥", "")
        model = kwargs.get("模型", "nano-banana-fast")
        prompt = kwargs.get("提示词", "")
        aspect_ratio = kwargs.get("图像比例", "auto")
        image_size = kwargs.get("图像尺寸", "1K")
        quality = kwargs.get("质量", "自动")
        wait_seconds = kwargs.get("等待秒数", 300)
        poll_interval = kwargs.get("轮询间隔", 5)
        key = get_api_key(api_key)
        if not key:
            return (_blank_image(), "", "缺少 API Key", "")

        image_urls = _collect_image_urls(*(kwargs.get(f"图片{i}") for i in range(1, 10)))
        payload = _build_payload(model, prompt, aspect_ratio, image_size, quality, image_urls)

        try:
            task_id, submit_raw, api_base = _submit_image_task_auto(key, payload)
            _save_task(
                task_id,
                model=model,
                prompt=prompt,
                api_base=api_base,
                submitted_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status="submitted",
                progress=0,
                image_count=len(image_urls),
                request_payload=payload,
                raw_submit=submit_raw,
            )
            result, raw = _poll_until_ready(key, task_id, wait_seconds, poll_interval, api_base)
            urls = _extract_image_urls(result)
            if not urls:
                return (_blank_image(), task_id, f"尚未完成: {result.get('status', 'running')} {result.get('progress', '?')}%", json.dumps(raw, ensure_ascii=False, indent=2))

            images, paths = _download_result_images(task_id, model, urls[:1])
            _save_task(
                task_id,
                status="downloaded",
                progress=result.get("progress", 100),
                result_urls=urls,
                image_paths=paths,
                downloaded_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                raw_query=raw,
            )
            return (_images_to_tensor(images[:1]), task_id, _result_text(result), json.dumps(raw, ensure_ascii=False, indent=2))
        except Exception as exc:
            return (_blank_image(), "", str(exc), "")


NODE_CLASS_MAPPINGS = {
    "GrsaiSubmitImageTask": GrsaiSubmitImageTask,
    "GrsaiDownloadImageResult": GrsaiDownloadImageResult,
    "GrsaiGenerateOneImage": GrsaiGenerateOneImage,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "GrsaiSubmitImageTask": "1. Grsai 提交图像任务",
    "GrsaiDownloadImageResult": "2. Grsai 下载图像结果",
    "GrsaiGenerateOneImage": "Grsai 单张图像生成",
}
