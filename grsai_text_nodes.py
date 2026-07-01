# -*- coding: utf-8 -*-

import base64
import io
import json
import secrets
import time

import numpy as np
import requests
from PIL import Image


DEFAULT_API_BASE = "https://grsaiapi.com"
CHINA_API_BASE = "https://grsai.dakka.com.cn"
API_BASES = [CHINA_API_BASE, DEFAULT_API_BASE]

TEXT_MODELS = [
    "gpt-5.5",
    "gpt-5.4",
    "gemini-3.5-flash",
    "gemini-3.1-pro",
    "gemini-3.1-pro-preview",
    "gemini-3.1-flash-lite",
    "gemini-3-pro",
    "gemini-3-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

ZERO_WIDTH_CHARS = ["\u200b", "\u200c", "\u200d", "\ufeff", "\u180e", "\u200e", "\u200f"]
TIMEOUT_SECONDS = 180


def _get_api_key(input_key):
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
            code = error.get("code") or error.get("type")
            message = error.get("message")
            if code and message:
                return f"{code}: {message}"
            return str(message or code or error)
        for key in ("message", "msg", "raw_text"):
            if payload.get(key):
                return str(payload[key])
        return json.dumps(payload, ensure_ascii=False)
    return str(payload)


def _tensor_to_jpeg_data_url(image_tensor):
    if getattr(image_tensor, "ndim", 0) == 4:
        image_tensor = image_tensor[0]
    if hasattr(image_tensor, "detach"):
        array = image_tensor.detach().cpu().numpy()
    else:
        array = image_tensor.cpu().numpy()
    image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_text(payload):
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    return str(content or "").strip()


def _call_chat_once(api_key, api_base, payload):
    response = requests.post(
        api_base.rstrip("/") + "/v1/chat/completions",
        headers=_headers(api_key),
        json=payload,
        timeout=TIMEOUT_SECONDS,
    )
    data = _safe_json(response)
    if response.status_code >= 400:
        return "", f"HTTP {response.status_code}: {_format_error(data)}", data
    text = _extract_text(data)
    if not text:
        return "", f"empty or unexpected response: {_format_error(data)}", data
    return text, "", data


def _call_chat(api_key, payload):
    errors = []
    for api_base in API_BASES:
        text, error, data = _call_chat_once(api_key, api_base, payload)
        if not error:
            return text, "", data
        errors.append(f"{api_base}: {error}")
    return "", " | ".join(errors), data if "data" in locals() else {}


def _maybe_randomize(prompt, random_mode):
    if random_mode in {"随机", "random"}:
        return prompt + secrets.choice(ZERO_WIDTH_CHARS)
    return prompt


class GrsaiLLMTextNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "API密钥": ("STRING", {"default": "", "multiline": False}),
                "模型": (TEXT_MODELS, {"default": "gemini-2.5-flash"}),
                "系统提示词": ("STRING", {"default": "", "multiline": True}),
                "提示词": ("STRING", {"default": "你好，请用中文回答。", "multiline": True}),
                "温度": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "最大Token": ("INT", {"default": 4096, "min": 1, "max": 65536}),
                "随机模式": (["固定", "随机"], {"default": "固定"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("回复文本", "错误信息", "原始JSON")
    FUNCTION = "generate"
    CATEGORY = "Grsai/Text"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("随机模式") == "随机":
            return time.time_ns()
        return False

    def generate(self, **kwargs):
        api_key = kwargs.get("API密钥", "")
        model = kwargs.get("模型", "gemini-2.5-flash")
        system_prompt = kwargs.get("系统提示词", "")
        prompt = kwargs.get("提示词", "")
        temperature = kwargs.get("温度", 0.7)
        max_tokens = kwargs.get("最大Token", 4096)
        random_mode = kwargs.get("随机模式", "固定")
        key = _get_api_key(api_key)
        if not key:
            return ("", "缺少 API Key", "")

        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": _maybe_randomize(prompt.strip(), random_mode)})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        text, error, raw = _call_chat(key, payload)
        return (text, error, json.dumps(raw, ensure_ascii=False, indent=2))


class GrsaiVLMImageTextNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "API密钥": ("STRING", {"default": "", "multiline": False}),
                "模型": (TEXT_MODELS, {"default": "gemini-3.1-pro"}),
                "系统提示词": ("STRING", {"default": "", "multiline": True}),
                "提示词": ("STRING", {"default": "请描述这些图片。", "multiline": True}),
                "温度": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "最大Token": ("INT", {"default": 4096, "min": 1, "max": 65536}),
                "随机模式": (["固定", "随机"], {"default": "固定"}),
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

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("回复文本", "错误信息", "原始JSON")
    FUNCTION = "generate"
    CATEGORY = "Grsai/Text"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        if kwargs.get("随机模式") == "随机":
            return time.time_ns()
        return False

    def generate(self, **kwargs):
        api_key = kwargs.get("API密钥", "")
        model = kwargs.get("模型", "gemini-3.1-pro")
        system_prompt = kwargs.get("系统提示词", "")
        prompt = kwargs.get("提示词", "")
        temperature = kwargs.get("温度", 0.7)
        max_tokens = kwargs.get("最大Token", 4096)
        random_mode = kwargs.get("随机模式", "固定")
        key = _get_api_key(api_key)
        if not key:
            return ("", "缺少 API Key", "")

        content = [{"type": "text", "text": _maybe_randomize(prompt.strip(), random_mode)}]
        for image in (kwargs.get(f"图片{i}") for i in range(1, 10)):
            if image is not None:
                content.append({"type": "image_url", "image_url": {"url": _tensor_to_jpeg_data_url(image)}})

        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": content if len(content) > 1 else content[0]["text"]})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        text, error, raw = _call_chat(key, payload)
        return (text, error, json.dumps(raw, ensure_ascii=False, indent=2))


NODE_CLASS_MAPPINGS = {
    "GrsaiLLMTextNode": GrsaiLLMTextNode,
    "GrsaiVLMImageTextNode": GrsaiVLMImageTextNode,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "GrsaiLLMTextNode": "Grsai 文本对话",
    "GrsaiVLMImageTextNode": "Grsai 图文对话",
}
