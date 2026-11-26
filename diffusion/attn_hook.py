"""DAAM 대안: UNet cross-attention probability를 직접 가로채는 diffusers attention processor.

diffusers 기본 `AttnProcessor`와 계산이 완전히 같고(출력 동일), cross-attention(attn2)일 때만
softmax(QK^T) 확률을 AttnStore에 누적한다. diffusers 0.21 ~ 0.3x 의 `Attention` API만 사용.
"""
from __future__ import annotations

import math
from collections import defaultdict

import torch


class AttnStore:
    """해상도별 cross-attention map 누적. maps[res] = (res*res, n_tokens) float32 합."""

    def __init__(self, resolutions: list[int] | None = None):
        self.resolutions = set(resolutions) if resolutions else None
        self.reset()

    def reset(self):
        self.sums: dict[int, torch.Tensor] = {}
        self.counts: dict[int, int] = defaultdict(int)

    def add(self, probs: torch.Tensor, batch_size: int) -> None:
        heads = probs.shape[0] // batch_size
        hw, n_tok = probs.shape[1], probs.shape[2]
        res = int(math.isqrt(hw))
        if res * res != hw or (self.resolutions and res not in self.resolutions):
            return
        # batch 0 (조건부) 만 사용, head 평균
        m = probs.view(batch_size, heads, hw, n_tok)[0].float().mean(0)
        self.sums[res] = self.sums[res] + m if res in self.sums else m
        self.counts[res] += 1

    def mean_maps(self) -> dict[int, torch.Tensor]:
        """res → (res, res, n_tokens)"""
        return {r: (s / self.counts[r]).view(r, r, -1) for r, s in self.sums.items()}


class StoreCrossAttnProcessor:
    """diffusers.models.attention_processor.AttnProcessor 와 동일한 계산 + cross-attn 확률 저장."""

    def __init__(self, store: AttnStore):
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, *args, **kwargs):
        is_cross = encoder_hidden_states is not None
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape)
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        if is_cross:
            self.store.add(attention_probs.detach(), batch_size)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def install_hooks(unet, store: AttnStore) -> int:
    """attn2(cross-attention)에만 저장 processor를 달고, self-attention은 빠른 기본 processor 유지."""
    from diffusers.models.attention_processor import AttnProcessor, AttnProcessor2_0

    fast = AttnProcessor2_0() if hasattr(torch.nn.functional, "scaled_dot_product_attention") else AttnProcessor()
    procs, n = {}, 0
    for name in unet.attn_processors.keys():
        if name.endswith("attn2.processor"):
            procs[name] = StoreCrossAttnProcessor(store)
            n += 1
        else:
            procs[name] = fast
    unet.set_attn_processor(procs)
    return n
