"""이미지 + noun phrase → [0,1] heatmap (원본 H×W).

- daam : DAAM 라이브러리. StableDiffusionImg2ImgPipeline 을 daam.trace 로 감싸 word heatmap 계산
- hook : DAAM 없이 직접 hook (attn_hook.py). VAE encode → 지정 timestep noise → UNet 1회 forward
- mock : GPU 없이 동작 확인 (가운데 gaussian). 실험 결과로 쓰면 안 됨.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from diffusion.heatmap import aggregate, content_words, minmax, resize_heat, token_positions


def word_report(phrase: str) -> dict:
    """추론 결과와 분리한 단어별 진단 기록."""
    return {"requested": content_words(phrase), "successful": [], "failed": []}


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MockHeatmapper:
    model_id = "mock"

    def __call__(self, image: Image.Image, phrase: str) -> np.ndarray:
        self.word_report = word_report(phrase)
        # mock은 단어 attention을 계산하지 않는다.
        self.word_report["failed"] = [{"word": w, "error": "mock: 단어 attention 없음"}
                                      for w in self.word_report["requested"]]
        h, w = image.height, image.width
        yy, xx = np.mgrid[0:h, 0:w]
        g = np.exp(-(((yy - h / 2) / (h / 4)) ** 2 + ((xx - w / 2) / (w / 4)) ** 2))
        return minmax(g)


class HookHeatmapper:
    def __init__(self, dcfg: dict):
        import torch
        from diffusers import DDPMScheduler, StableDiffusionPipeline

        from diffusion.attn_hook import AttnStore, install_hooks

        self.torch = torch
        self.cfg = dcfg
        self.model_id = dcfg["model_id"]
        self.device = _device()
        dtype = getattr(torch, dcfg.get("dtype", "float16")) if self.device == "cuda" else torch.float32
        self.dtype = dtype
        pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
        self.vae = pipe.vae.to(self.device).eval()
        self.unet = pipe.unet.to(self.device).eval()
        self.text_encoder = pipe.text_encoder.to(self.device).eval()
        self.tokenizer = pipe.tokenizer
        self.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        self.store = AttnStore(dcfg.get("resolutions"))
        n = install_hooks(self.unet, self.store)
        print(f"[hook] cross-attention layer {n}개에 hook 설치, device={self.device}")

    def __call__(self, image: Image.Image, phrase: str) -> np.ndarray:
        self.word_report = word_report(phrase)
        torch = self.torch
        S = int(self.cfg.get("image_size", 512))
        template = self.cfg.get("prompt_template", "{phrase}")
        x = np.asarray(image.convert("RGB").resize((S, S), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device, self.dtype)
        ids = self.tokenizer(template.format(phrase=phrase), padding="max_length", truncation=True,
                             max_length=self.tokenizer.model_max_length, return_tensors="pt").input_ids
        positions = token_positions(self.tokenizer, template, phrase, self.tokenizer.model_max_length)
        self.word_report["failed"] = [
            {"word": w, "error": "token 위치 없음 (truncation 또는 빈 token)"}
            for w in self.word_report["requested"] if w not in positions]
        if not positions:
            raise ValueError(f"phrase {phrase!r} 에서 token을 찾지 못했습니다")
        gen = torch.Generator(device="cpu").manual_seed(int(self.cfg.get("seed", 0)))
        self.store.reset()
        with torch.inference_mode():
            latents = self.vae.encode(x).latent_dist.mean * self.vae.config.scaling_factor
            emb = self.text_encoder(ids.to(self.device))[0]
            for t in self.cfg.get("timesteps", [100, 200, 300]):
                noise = torch.randn(latents.shape, generator=gen, dtype=torch.float32).to(self.device, self.dtype)
                tt = torch.tensor([int(t)], device=self.device, dtype=torch.long)
                noisy = self.scheduler.add_noise(latents, noise, tt)
                self.unet(noisy, tt, encoder_hidden_states=emb)
        maps_by_res = self.store.mean_maps()
        if not maps_by_res:
            raise RuntimeError("저장된 attention이 없습니다 (resolutions 설정 확인)")
        word_maps = []
        for word, pos in positions.items():
            per_res = []
            for r, m in maps_by_res.items():
                wm = m[..., pos].sum(-1)[None, None]                     # (1,1,r,r)
                wm = torch.nn.functional.interpolate(wm, size=(64, 64), mode="bilinear", align_corners=False)
                per_res.append(minmax(wm[0, 0].cpu().numpy()))
            word_maps.append(np.mean(per_res, axis=0))
            self.word_report["successful"].append(word)
        heat = aggregate(word_maps, self.cfg.get("aggregate_words", "mean"))
        return minmax(resize_heat(heat, (image.height, image.width)))


class DaamHeatmapper:
    def __init__(self, dcfg: dict):
        import torch
        try:
            from daam import trace
        except ImportError as e:
            raise ImportError(
                "daam import 실패. requirements/member2-diffusion-daam.txt 환경(Python 3.10/3.11)을 쓰거나 "
                "--set diffusion.backend=hook 으로 실행하세요. (python -m diffusion.check_env)") from e
        from diffusers import StableDiffusionImg2ImgPipeline

        self.torch, self.trace = torch, trace
        self.cfg = dcfg
        self.model_id = dcfg["model_id"]
        self.device = _device()
        dtype = getattr(torch, dcfg.get("dtype", "float16")) if self.device == "cuda" else torch.float32
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            self.model_id, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, image: Image.Image, phrase: str) -> np.ndarray:
        self.word_report = word_report(phrase)
        torch = self.torch
        S = int(self.cfg.get("image_size", 512))
        prompt = self.cfg.get("prompt_template", "{phrase}").format(phrase=phrase)
        img = image.convert("RGB").resize((S, S), Image.BICUBIC)
        gen = torch.Generator(device="cpu").manual_seed(int(self.cfg.get("seed", 0)))
        word_maps, failed = [], []
        with torch.no_grad():
            with self.trace(self.pipe) as tc:
                self.pipe(prompt=prompt, image=img, strength=float(self.cfg.get("daam_strength", 0.5)),
                          num_inference_steps=int(self.cfg.get("daam_steps", 50)),
                          guidance_scale=float(self.cfg.get("daam_guidance", 7.5)), generator=gen)
                global_map = tc.compute_global_heat_map()
                word_maps, failed = self._word_maps(global_map)
        if not word_maps:
            raise RuntimeError(f"DAAM word heatmap 실패: {failed}")
        heat = aggregate([resize_heat(m, (64, 64)) for m in word_maps], self.cfg.get("aggregate_words", "mean"))
        return minmax(resize_heat(heat, (image.height, image.width)))

    def _word_maps(self, global_map):
        """기존 성공 단어의 순서·배열을 유지하며 실패 원인만 따로 모은다."""
        word_maps, failed = [], []
        for w in self.word_report["requested"]:
            try:
                wm = global_map.compute_word_heat_map(w)
            except Exception as e:  # DAAM이 단어 token을 못 찾는 경우
                failed.append((w, repr(e)))
                self.word_report["failed"].append({"word": w, "error": repr(e)[:500]})
                continue
            hm = getattr(wm, "heatmap", None)
            if hm is None:
                hm = getattr(wm, "value")
            word_maps.append(hm.detach().float().cpu().numpy() if hasattr(hm, "detach") else np.asarray(hm))
            self.word_report["successful"].append(w)
        return word_maps, failed


def build_heatmapper(dcfg: dict):
    b = dcfg.get("backend", "daam")
    if b == "mock":
        return MockHeatmapper()
    if b == "hook":
        return HookHeatmapper(dcfg)
    if b == "daam":
        return DaamHeatmapper(dcfg)
    raise ValueError(f"unknown diffusion.backend: {b}")
