import json

import numpy as np

from data.reasonseg import IGNORE, ReasonSegDataset, polygons_to_mask


def test_loader_reads_toy(toy_root):
    ds = ReasonSegDataset(toy_root, split="val")
    assert len(ds) == 6
    s = ds[0]
    assert s.image_id == "toy_000"
    assert s.query == s.queries[0]
    gt = s.load_gt()
    assert gt.shape == s.size_hw == (240, 320)
    assert set(np.unique(gt)) <= {0, 1, IGNORE}
    assert (gt == 1).any() and (gt == IGNORE).any()   # 짝수 index에는 ignore 영역이 있다


def test_query_index_and_limit(toy_root):
    ds = ReasonSegDataset(toy_root, split="val", query_index=1, limit=2)
    assert len(ds) == 2
    assert ds[0].query.endswith("(alt)")
    ds2 = ReasonSegDataset(toy_root, split="val", query_index=99)  # 범위 밖이면 마지막 query
    assert ds2[0].query.endswith("(alt)")


def test_ids_subset(toy_root):
    ds = ReasonSegDataset(toy_root, split="val", ids=["toy_003", "toy_001"])
    assert ds.ids == ["toy_001", "toy_003"]


def test_polygon_rules_match_lisa():
    shapes = [
        {"label": "target", "points": [[0, 0], [9, 0], [9, 9], [0, 9]]},     # 큰 target
        {"label": "ignore", "points": [[2, 2], [4, 2], [4, 4], [2, 4]]},     # 작은 ignore가 위에 덮임
        {"label": "flag", "points": [[0, 0], [9, 0], [9, 9], [0, 9]]},       # 무시
    ]
    m = polygons_to_mask(shapes, 10, 10)
    assert m[0, 0] == 1 and m[3, 3] == IGNORE
    assert (m == IGNORE).sum() == 9
    assert (m == 1).sum() == 100 - 9


def test_cp1252_fallback(tmp_path):
    from data.reasonseg import read_annotation
    p = tmp_path / "a.json"
    p.write_bytes(json.dumps({"text": ["café"]}, ensure_ascii=False).encode("cp1252"))
    assert read_annotation(p)["text"][0] == "café"
