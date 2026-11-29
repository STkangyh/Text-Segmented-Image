"""query → noun phrase backend.

- qwen : Qwen2.5-VL-7B-Instruct (transformers). 이미지를 같이 보고 대상을 판단한다.
- mock : GPU 없이 파이프라인 동작만 확인 (query의 마지막 단어). 실험 결과로 쓰면 안 됨.
"""
from __future__ import annotations

from PIL import Image

from rewrite.prompts import build_prompt


class MockRewriter:
    model_id = "mock"

    def __call__(self, image: Image.Image, query: str, prompt_version: str) -> str:
        words = [w.strip("?.!,\"'") for w in query.split()]
        return words[-1] if words else "object"


class QwenRewriter:
    def __init__(self, model_id: str, dtype: str = "bfloat16", max_new_tokens: int = 24,
                 max_pixels: int | None = None, quantization: str | None = None):
        import torch
        from transformers import AutoProcessor

        try:  # transformers >= 4.50 계열
            from transformers import AutoModelForImageTextToText as ModelCls
        except ImportError:  # pragma: no cover
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        proc_kwargs = {"max_pixels": max_pixels} if max_pixels else {}
        self.processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
        load_kwargs = {"dtype": getattr(torch, dtype), "device_map": "auto"}
        if quantization == "4bit":  # Colab T4(16GB)처럼 7B bf16이 안 들어갈 때. bitsandbytes 필요
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        elif quantization:
            raise ValueError(f"rewrite.quantization 은 null 또는 '4bit' 입니다: {quantization!r}")
        self.model = ModelCls.from_pretrained(model_id, **load_kwargs).eval()
        self.model_revision = getattr(self.model.config, "_commit_hash", None)
        self.torch = torch

    def __call__(self, image: Image.Image, query: str, prompt_version: str) -> str:
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": build_prompt(query, prompt_version)},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def build_rewriter(rcfg: dict):
    backend = rcfg.get("backend", "qwen")
    if backend == "mock":
        return MockRewriter()
    if backend == "qwen":
        return QwenRewriter(rcfg["model_id"], rcfg.get("dtype", "bfloat16"),
                            rcfg.get("max_new_tokens", 24), rcfg.get("max_pixels"),
                            rcfg.get("quantization"))
    raise ValueError(f"unknown rewrite.backend: {backend}")
