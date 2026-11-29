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
        x = x.detach()
        if str(x.dtype) != "torch.bool":     # bool mask는 float로 바꾸지 않는다 (큰 이미지에서 메모리 4배)
            x = x.float()
        x = x.cpu().numpy()
    return np.asarray(x)


def candidate_keep(probs, score_threshold: float, empty_fallback: str):
    """원본 크기로 upsample할 instance를 고른다.

    select_mask()가 실제로 쓰는 것은 score >= score_threshold 인 instance와 (fallback·top1용) 최고점 1개뿐이다.
    그 외 instance까지 원본 해상도로 키우면 큰 이미지에서 GPU 메모리가 모자란다
    (query 약 200개 × 원본 H×W float). 결과 mask는 모든 instance를 키웠을 때와 같다.
    """
    valid = probs > 0          # 이전 설정(공식 processor, confidence_threshold=0.0)과 같은 후보 범위
    keep = valid & (probs >= score_threshold)
    if empty_fallback == "top1" and bool(valid.any()):
        flat = keep.reshape(-1)
        flat[probs.reshape(-1).argmax()] = True      # 최고점 > 0 이므로 valid 안에 있다. 동점이면 첫 번째
    return keep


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


def _official_processor_class():
    """공식 Sam3Processor에서 _forward_grounding의 instance 선택만 candidate_keep()으로 바꾼 class.
    나머지(head 출력, box 변환, upsample)는 공식 코드와 같다."""
    import torch
    from sam3.model import sam3_image_processor as P

    class _Processor(P.Sam3Processor):
        def __init__(self, model, score_threshold: float, empty_fallback: str):
            super().__init__(model)
            self.score_threshold = score_threshold
            self.empty_fallback = empty_fallback

        @torch.inference_mode()
        def _forward_grounding(self, state):
            outputs = self.model.forward_grounding(
                backbone_out=state["backbone_out"], find_input=self.find_stage,
                geometric_prompt=state["geometric_prompt"], find_target=None)
            out_probs = outputs["pred_logits"].sigmoid()
            presence_score = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
            out_probs = (out_probs * presence_score).squeeze(-1)

            keep = candidate_keep(out_probs, self.score_threshold, self.empty_fallback)
            out_probs = out_probs[keep]
            out_masks = outputs["pred_masks"][keep]
            boxes = P.box_ops.box_cxcywh_to_xyxy(outputs["pred_boxes"][keep])

            img_h, img_w = state["original_height"], state["original_width"]
            scale_fct = torch.tensor([img_w, img_h, img_w, img_h]).to(self.device)
            out_masks = P.interpolate(out_masks.unsqueeze(1), (img_h, img_w),
                                      mode="bilinear", align_corners=False).sigmoid()
            state["masks_logits"] = out_masks
            state["masks"] = out_masks > 0.5
            state["boxes"] = boxes * scale_fct[None, :]
            state["scores"] = out_probs
            return state

    return _Processor


class OfficialSam3:
    def __init__(self, mask_threshold: float = 0.5, dtype: str = "bfloat16",
                 score_threshold: float = 0.5, empty_fallback: str = "top1"):
        try:
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:
            raise ImportError(
                "공식 sam3 패키지를 찾을 수 없습니다. `git clone https://github.com/facebookresearch/sam3 "
                "&& pip install -e sam3` 후 다시 실행하거나 --set sam3.backend=hf 를 쓰세요.") from e
        self.model_id = "facebookresearch/sam3"
        self.mask_threshold = mask_threshold
        self.dtype = dtype
        model = build_sam3_image_model()
        # processor는 select_mask()가 쓸 후보(threshold 이상 + 최고점 1개)만 원본 크기로 키운다.
        # 최종 선택 규칙은 select_mask() 한 곳에 그대로 있다.
        self.processor = _official_processor_class()(model, score_threshold, empty_fallback)

    def predict(self, image: Image.Image, text: str):
        import torch
        with torch.inference_mode(), _autocast(self.dtype):
            state = self.processor.set_image(image)
            out = self.processor.set_text_prompt(state=state, prompt=text)
        # masks_logits는 이름과 달리 processor가 sigmoid를 적용한 확률이다.
        # tensor 상태에서 비교해 dtype 반올림까지 기존 > 0.5와 같게 유지한다.
        masks = out["masks_logits"] > self.mask_threshold
        return _normalize_masks(masks, out["scores"], (image.height, image.width), self.mask_threshold)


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
        return OfficialSam3(scfg.get("mask_threshold", 0.5), scfg.get("dtype", "bfloat16"),
                            scfg.get("score_threshold", 0.5), scfg.get("empty_fallback", "top1"))
    if b == "hf":
        return HFSam3(scfg.get("model_id", "facebook/sam3"), scfg.get("mask_threshold", 0.5))
    raise ValueError(f"unknown sam3.backend: {b}")
