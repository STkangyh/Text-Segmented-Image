"""SAM 3 text prompt → instance masks + scores.

backend:
- official : facebookresearch/sam3 (pip install -e). README의 Sam3Processor.set_image / set_text_prompt API
- hf       : transformers.Sam3Model / Sam3Processor (post_process_instance_segmentation)
- mock     : GPU 없이 동작 확인용 (이미지 가운데 사각형). 실험 결과로 쓰면 안 됨.

모든 backend는 (masks: bool[N,H,W], scores: float[N]) 를 원본 이미지 크기로 돌려준다.
여러 instance를 하나의 mask로 합치는 규칙은 select_mask() 한 곳에만 있다 (A·B 공통).
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def _normalize_masks(masks, scores, hw: tuple[int, int], mask_threshold: float):
    m = _to_numpy(masks)
    s = _to_numpy(scores).reshape(-1).astype(np.float32)
    if m.size == 0:
        return np.zeros((0, *hw), bool), np.zeros((0,), np.float32)
    if m.ndim == 4:            # (N,1,H,W) → (N,H,W)
        m = m[:, 0]
    if m.ndim == 2:
        m = m[None]
    m = m > mask_threshold if m.dtype != bool else m
    if m.shape[1:] != hw:      # 혹시 해상도가 다르면 원본 크기로
        m = np.stack([np.array(Image.fromarray(x.astype(np.uint8) * 255).resize(
            (hw[1], hw[0]), Image.NEAREST)) > 127 for x in m])
    return m, s


def select_mask(masks: np.ndarray, scores: np.ndarray, hw: tuple[int, int], score_threshold: float = 0.5,
                combine: str = "union", empty_fallback: str = "top1") -> np.ndarray:
    """instance들 → 최종 binary mask 1장."""
    if len(scores) == 0:
        return np.zeros(hw, bool)
    keep = scores >= score_threshold
    if not keep.any():
        if empty_fallback == "top1":
            keep = np.zeros(len(scores), bool)
            keep[int(np.argmax(scores))] = True      # 최고점 1개
        else:
            return np.zeros(hw, bool)
    if combine == "top1":
        best = np.argmax(np.where(keep, scores, -np.inf))
        return masks[best].copy()
    return masks[keep].any(axis=0)


class MockSam3:
    model_id = "mock"

    def predict(self, image: Image.Image, text: str):
        w, h = image.size
        m = np.zeros((h, w), bool)
        m[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
        return m[None], np.array([0.9], np.float32)


def _autocast(dtype_name: str):
    """official sam3는 일부 weight가 bf16이라 CUDA autocast 안에서 돌려야 한다 (공식 예제와 같음).
    CUDA가 없거나 float32면 autocast 없이 돈다."""
    import contextlib

    import torch
    if dtype_name not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"sam3.dtype은 bfloat16 | float16 | float32 중 하나여야 합니다: {dtype_name}")
    if dtype_name == "float32" or not torch.cuda.is_available():
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=getattr(torch, dtype_name))


class OfficialSam3:
    def __init__(self, mask_threshold: float = 0.5, dtype: str = "bfloat16"):
        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:
            raise ImportError(
                "공식 sam3 패키지를 찾을 수 없습니다. `git clone https://github.com/facebookresearch/sam3 "
                "&& pip install -e sam3` 후 다시 실행하거나 --set sam3.backend=hf 를 쓰세요.") from e
        self.model_id = "facebookresearch/sam3"
        self.mask_threshold = mask_threshold
        self.dtype = dtype
        model = build_sam3_image_model()
        # empty_fallback=top1 을 위해 processor 내부 confidence 필터를 끈다 (최종 필터는 select_mask에서)
        try:
            self.processor = Sam3Processor(model, confidence_threshold=0.0)
        except TypeError:
            print("[warn] Sam3Processor가 confidence_threshold 인자를 받지 않습니다. "
                  "processor 기본 필터를 통과한 instance만 받으므로 top1 fallback이 제한될 수 있습니다.")
            self.processor = Sam3Processor(model)

    def predict(self, image: Image.Image, text: str):
        import torch
        with torch.inference_mode(), _autocast(self.dtype):
            state = self.processor.set_image(image)
            out = self.processor.set_text_prompt(state=state, prompt=text)
        return _normalize_masks(out["masks"], out["scores"], (image.height, image.width), self.mask_threshold)


class HFSam3:
    def __init__(self, model_id: str = "facebook/sam3", mask_threshold: float = 0.5):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        self.model_id = model_id
        self.mask_threshold = mask_threshold
        self.model = Sam3Model.from_pretrained(model_id, device_map="auto").eval()
        self.processor = Sam3Processor.from_pretrained(model_id)

    def predict(self, image: Image.Image, text: str):
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            outputs, threshold=0.0, mask_threshold=self.mask_threshold,
            target_sizes=inputs.get("original_sizes").tolist())[0]
        return _normalize_masks(res["masks"], res["scores"], (image.height, image.width), 0.5)


def build_sam3(scfg: dict):
    b = scfg.get("backend", "official")
    if b == "mock":
        return MockSam3()
    if b == "official":
        return OfficialSam3(scfg.get("mask_threshold", 0.5), scfg.get("dtype", "bfloat16"))
    if b == "hf":
        return HFSam3(scfg.get("model_id", "facebook/sam3"), scfg.get("mask_threshold", 0.5))
    raise ValueError(f"unknown sam3.backend: {b}")
