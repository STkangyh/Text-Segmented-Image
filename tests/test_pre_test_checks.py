"""test 평가 전 점검에서 나온 수정: mask 형식(PNG, mode L) 검사."""
import numpy as np
from PIL import Image

from common.config import load_config, mask_dir
from common.mask_io import save_mask
from common.runmeta import atomic_write_json
from data.reasonseg import dataset_from_config
from eval.check_masks import check_method


def test_check_masks_rejects_non_L_png(toy_root, tmp_path):
    cfg = load_config(None, [f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}"])
    samples = list(dataset_from_config(cfg))
    d = mask_dir(cfg, "M")
    for s in samples:
        save_mask(d / f"{s.image_id}.png", s.load_gt() == 1)
    atomic_write_json(d / "_run.json", {"backend": "fake"})
    assert check_method(cfg, "M", samples) == []

    # palette PNG: index 255가 검정이면 load_mask(convert L)에서는 배경이 된다 → 형식 오류로 잡아야 한다
    s = samples[0]
    arr = (s.load_gt() == 1).astype(np.uint8) * 255
    im = Image.fromarray(arr, mode="L").convert("P")
    im.putpalette([0, 0, 0] * 256)
    im.save(d / f"{s.image_id}.png")
    problems = check_method(cfg, "M", samples)
    assert any("mode L" in p for p in problems)

