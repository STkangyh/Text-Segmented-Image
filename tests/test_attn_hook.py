"""직접 hook 한 cross-attention processor가 diffusers 기본 processor와 같은 출력을 내는지 검증.

SD 가중치 다운로드 없이 작은 random UNet으로 확인한다. diffusers가 설치된 환경에서만 실행.
"""
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from diffusion.attn_hook import AttnStore, install_hooks  # noqa: E402


def _tiny_unet():
    from diffusers import UNet2DConditionModel
    torch.manual_seed(0)
    return UNet2DConditionModel(
        sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32,
        attention_head_dim=8, norm_num_groups=8).eval()


def test_hook_preserves_output_and_records_maps():
    from diffusers.models.attention_processor import AttnProcessor
    unet = _tiny_unet()
    x = torch.randn(1, 4, 16, 16)
    t = torch.tensor([10])
    ctx = torch.randn(1, 77, 32)
    unet.set_attn_processor(AttnProcessor())
    with torch.no_grad():
        ref = unet(x, t, encoder_hidden_states=ctx).sample

    store = AttnStore()
    n = install_hooks(unet, store)
    assert n > 0
    with torch.no_grad():
        out = unet(x, t, encoder_hidden_states=ctx).sample
    assert torch.allclose(ref, out, atol=1e-4)

    maps = store.mean_maps()
    assert 16 in maps                        # 첫 down block 해상도 16x16
    m = maps[16]
    assert m.shape == (16, 16, 77)
    assert torch.allclose(m.sum(-1), torch.ones(16, 16), atol=1e-4)   # softmax 확률 합 = 1


def test_store_filters_resolution():
    unet = _tiny_unet()
    store = AttnStore(resolutions=[8])
    install_hooks(unet, store)
    with torch.no_grad():
        unet(torch.randn(1, 4, 16, 16), torch.tensor([10]), encoder_hidden_states=torch.randn(1, 77, 32))
    assert set(store.mean_maps()) <= {8}
