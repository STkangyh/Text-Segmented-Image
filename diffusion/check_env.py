"""diffusion 환경 점검: 패키지 버전, GPU, daam / hook backend import 가능 여부.

python -m diffusion.check_env
"""
from __future__ import annotations

import sys

from common.runmeta import package_versions

EXPECT_DAAM = {"diffusers": "0.21.2", "transformers": "4.30.2", "accelerate": "0.23.0", "daam": "0.2.0"}


def main():
    v = package_versions(["torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "daam"])
    for k, x in v.items():
        print(f"  {k:16s} {x}")
    try:
        import torch
        print(f"  cuda available   {torch.cuda.is_available()}"
              + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    except ImportError:
        print("  torch 없음")

    ok_daam = ok_hook = False
    try:
        import daam  # noqa: F401
        from diffusers import StableDiffusionImg2ImgPipeline  # noqa: F401
        ok_daam = True
    except Exception as e:
        print(f"[daam] import 실패: {e!r}")
    try:
        from diffusers import StableDiffusionPipeline  # noqa: F401
        from diffusers.models.attention_processor import Attention  # noqa: F401

        from diffusion.attn_hook import install_hooks  # noqa: F401
        ok_hook = True
    except Exception as e:
        print(f"[hook] import 실패: {e!r}")

    if ok_daam:
        off = {k: (v.get(k), e) for k, e in EXPECT_DAAM.items() if v.get(k) != e}
        if off:
            print(f"[daam] import는 되지만 DAAM 0.2.0 기준 버전과 다릅니다: {off} → smoke test로 확인 필요")
    print(f"\nbackend=daam 사용 가능: {ok_daam}\nbackend=hook 사용 가능: {ok_hook}")
    if not (ok_daam or ok_hook):
        sys.exit(1)


if __name__ == "__main__":
    main()
