"""本地 ComfyUI MiniMax-H3 适配器 —— 把短剧视频任务投给自建 ComfyUI。

与内置 `minimax-h3`（走 api.minimax.io 付费 API）并列，本适配器走
ComfyUI 的 /prompt HTTP 接口，在本机或远程 GPU 上离线生成，无 API 费用。

环境变量：
  COMFYUI_BASE_URL       默认 http://127.0.0.1:8188
  COMFYUI_H3_UNET        默认 minimax_h3_fl2va_pruned_int8_convrot.safetensors
  COMFYUI_H3_CLIP        默认 qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
  COMFYUI_H3_VIDEO_VAE   默认 minimax_h3_video_vae_int8_convrot.safetensors
  COMFYUI_H3_AUDIO_VAE   默认 minimax_h3_audio_vae_fp32.safetensors
  COMFYUI_H3_LORA        默认 minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
  COMFYUI_H3_TE_DEVICE   默认 cpu（22GB 卡上文本编码器放 CPU 才不 OOM）
  COMFYUI_H3_STEPS       默认 8（配 turbo LoRA）
  COMFYUI_H3_TIMEOUT     默认 7200 秒
  COMFYUI_H3_POLL        默认 5 秒
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping

try:
    from provider_adapters import AdapterFailure  # 复用既有异常类型
except Exception:  # 独立运行时兜底
    class AdapterFailure(RuntimeError):
        def __init__(self, message, *, code=None, request_id=None):
            super().__init__(message)
            self.code = code
            self.request_id = request_id


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else default


def _base() -> str:
    return _env("COMFYUI_BASE_URL", "http://127.0.0.1:8188").rstrip("/")


def _post(path: str, payload: Mapping[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        _base() + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:800]
        raise AdapterFailure(
            f"ComfyUI rejected the request: {detail}", code=f"http_{exc.code}"
        ) from exc
    except urllib.error.URLError as exc:
        raise AdapterFailure(
            f"ComfyUI is unreachable at {_base()}: {exc.reason}", code="unreachable"
        ) from exc


def _get(path: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(_base() + path)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise AdapterFailure(
            f"ComfyUI is unreachable at {_base()}: {exc.reason}", code="unreachable"
        ) from exc


def build_workflow(
    *,
    prompt: str,
    width: int,
    height: int,
    length: int,
    steps: int,
    seed: int | None = None,
) -> dict[str, Any]:
    """构造 H3 文生视频工作流（T2V，无首帧）。"""
    unet = _env("COMFYUI_H3_UNET", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    clip = _env("COMFYUI_H3_CLIP", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    vvae = _env("COMFYUI_H3_VIDEO_VAE", "minimax_h3_video_vae_int8_convrot.safetensors")
    avae = _env("COMFYUI_H3_AUDIO_VAE", "minimax_h3_audio_vae_fp32.safetensors")
    lora = _env("COMFYUI_H3_LORA", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")
    te_device = _env("COMFYUI_H3_TE_DEVICE", "cpu")

    wf: dict[str, Any] = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"model": ["1", 0], "lora_name": lora, "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": clip, "type": "minimax", "device": te_device}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vvae}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": avae}},
        "6": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
                         "width": width, "height": height, "length": length}},
        "7": {"class_type": "BasicGuider",
              "inputs": {"model": ["2", 0], "conditioning": ["6", 0]}},
        "8": {"class_type": "BasicScheduler",
              "inputs": {"model": ["2", 0], "scheduler": "simple",
                         "steps": steps, "denoise": 1.0}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "RandomNoise",
               "inputs": {"noise_seed": seed if seed is not None else 42}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["10", 0], "guider": ["7", 0], "sampler": ["9", 0],
                          "sigmas": ["8", 0], "latent_image": ["6", 1]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
        "14": {"class_type": "CreateVideo",
               "inputs": {"images": ["12", 0], "fps": 24, "audio": ["13", 0]}},
        "15": {"class_type": "SaveVideo",
               "inputs": {"video": ["14", 0], "filename_prefix": "video/oh_story",
                          "format": "mp4", "codec": "h264"}},
    }
    return wf


# H3 官方约束：短边 ≤768，面积 ≤768×1344，长宽为 32 的倍数
def _snap(value: int, multiple: int = 32) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def normalise_size(width: int, height: int) -> tuple[int, int]:
    w, h = _snap(width), _snap(height)
    short, long_ = (w, h) if w <= h else (h, w)
    if short > 768:                       # 短边不得超过 768
        scale = 768 / short
        w, h = _snap(int(w * scale)), _snap(int(h * scale))
        short, long_ = (w, h) if w <= h else (h, w)
    if short * long_ > 768 * 1344:        # 面积上限
        scale = (768 * 1344 / (short * long_)) ** 0.5
        w, h = _snap(max(32, int(w * scale))), _snap(max(32, int(h * scale)))
    return w, h


def _frames(seconds: float) -> int:
    """24fps，向上吸附到 17k+5 网格；训练区间 124–362 帧（5–15 秒）。"""
    raw = max(5, int(round(seconds * 24)))
    k = max(1, (raw - 5 + 16) // 17)
    return 17 * k + 5


def run(job: Mapping[str, Any]) -> tuple[Path, str | None]:
    """把一条短剧视频任务投给 ComfyUI 并等待产出。"""
    output = Path(job["outputs"][0])
    if output.suffix.casefold() != ".mp4":
        raise AdapterFailure("本地 H3 适配器要求输出 .mp4", code="bad_target")

    prompt = str(job.get("prompt") or "").strip()
    if not prompt:
        raise AdapterFailure("任务缺少 prompt", code="missing_prompt")

    params = dict(job.get("parameters") or {})
    resolution = str(params.get("resolution") or "768P").upper()
    ratio = str(params.get("ratio") or "16:9")
    duration = params.get("duration") or 5
    try:
        seconds = float(duration)
    except (TypeError, ValueError):
        raise AdapterFailure("duration 必须是数字秒", code="bad_duration")

    # 分辨率档 → 基准短边
    short_edge = {"480P": 480, "768P": 768, "2K": 768}.get(resolution, 768)

    # 画幅 → 宽高
    ratios = {
        "16:9": (short_edge * 16 // 9, short_edge),
        "9:16": (short_edge, short_edge * 16 // 9),
        "4:3": (short_edge * 4 // 3, short_edge),
        "3:4": (short_edge, short_edge * 4 // 3),
        "1:1": (short_edge, short_edge),
        "21:9": (short_edge * 21 // 9, short_edge),
        "adaptive": (short_edge * 16 // 9, short_edge),
    }
    w, h = ratios.get(ratio, ratios["16:9"])
    w, h = normalise_size(w, h)

    frames = _frames(min(max(seconds, 4.0), 15.0))
    steps = int(_env("COMFYUI_H3_STEPS", "8"))
    timeout = float(_env("COMFYUI_H3_TIMEOUT", "7200"))
    interval = float(_env("COMFYUI_H3_POLL", "5"))

    wf = build_workflow(prompt=prompt, width=w, height=h, length=frames, steps=steps)
    client_id = f"oh-story-{uuid.uuid4().hex[:12]}"
    submitted = _post("/prompt", {"prompt": wf, "client_id": client_id})
    prompt_id = submitted.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise AdapterFailure("ComfyUI 未返回 prompt_id", code="missing_prompt_id")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = _get(f"/history/{prompt_id}")
        entry = history.get(prompt_id)
        if isinstance(entry, Mapping):
            status = entry.get("status") or {}
            if status.get("completed") or status.get("status_str") == "success":
                saved = _extract_output(entry)
                if saved is None:
                    raise AdapterFailure("任务完成但没有产出文件", code="no_output")
                data = _download_saved(saved)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(data)
                return output, prompt_id
            if status.get("status_str") == "error":
                message = "ComfyUI 执行失败"
                for item in status.get("messages") or []:
                    if isinstance(item, list) and item and item[0] == "execution_error":
                        payload = item[1] if len(item) > 1 else {}
                        if isinstance(payload, Mapping):
                            message = str(payload.get("exception_message") or message)
                        break
                raise AdapterFailure(message[:500], code="execution_error",
                                     request_id=prompt_id)
        time.sleep(interval)

    raise AdapterFailure("等待 ComfyUI 产出超时", code="timeout", request_id=prompt_id)


def _extract_output(entry: Mapping[str, Any]) -> Mapping[str, Any] | None:
    outputs = entry.get("outputs") or {}
    for node_out in outputs.values():
        if not isinstance(node_out, Mapping):
            continue
        for item in node_out.get("images") or []:
            if isinstance(item, Mapping) and str(item.get("filename", "")).endswith(".mp4"):
                return item
        for item in node_out.get("videos") or []:
            if isinstance(item, Mapping) and item.get("filename"):
                return item
        for item in node_out.get("gifs") or []:
            if isinstance(item, Mapping) and item.get("filename"):
                return item
    return None


def _download_saved(item: Mapping[str, Any]) -> bytes:
    query = urllib.parse.urlencode({
        "filename": item.get("filename", ""),
        "subfolder": item.get("subfolder", ""),
        "type": item.get("type", "output"),
    })
    req = urllib.request.Request(f"{_base()}/view?{query}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.read()
    except urllib.error.URLError as exc:
        raise AdapterFailure(f"下载产出失败: {exc}", code="download_failed") from exc


if __name__ == "__main__":
    import sys
    try:
        job = json.load(sys.stdin.buffer)
        path, job_id = run(job)
        response = {"outputs": [{"target": job["outputs"][0], "source": str(path)}]}
        if job_id:
            response["provider_job_id"] = job_id
        json.dump(response, sys.stdout, ensure_ascii=True)
    except AdapterFailure as exc:
        json.dump({"error": str(exc), "code": getattr(exc, "code", None)},
                  sys.stdout, ensure_ascii=True)
        sys.exit(1)
