"""ReasonSeg 로더.

원본 배포 형식 (LISA): {root}/{split}/ 아래에 <이름>.jpg 와 <이름>.json 이 짝으로 있다.
json 예:
    {"text": ["query 1", "query 2", ...],
     "is_sentence": true,
     "shapes": [{"label": "target", "points": [[x, y], ...], ...},
                {"label": "ignore", "points": [...]}]}

GT mask 생성은 LISA `utils/data_processing.py::get_mask_from_json` 과 동일하게 구현:
- label이 "flag" 인 polygon은 무시
- polygon을 면적 큰 순서로 칠하고 (작은 것이 위에 덮임)
- label에 "ignore" 가 들어가면 255(평가 제외), 아니면 1(target)
반환 mask 값: 0 = 배경, 1 = 물체, 255 = ignore.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IGNORE = 255
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def read_annotation(json_path: str | Path) -> dict:
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except UnicodeDecodeError:  # 일부 파일은 cp1252 (LISA 코드와 동일한 처리)
        with open(json_path, "r", encoding="cp1252") as f:
            return json.load(f)


def polygons_to_mask(shapes: list[dict], height: int, width: int) -> np.ndarray:
    valid, areas = [], []
    for shp in shapes:
        if shp.get("label", "").lower() == "flag":
            continue
        pts = np.array([shp["points"]], dtype=np.int32)
        tmp = np.zeros((height, width), dtype=np.uint8)
        cv2.polylines(tmp, pts, True, 1, 1)
        cv2.fillPoly(tmp, pts, 1)
        areas.append(int(tmp.sum()))
        valid.append(shp)

    mask = np.zeros((height, width), dtype=np.uint8)
    for idx in np.argsort(areas)[::-1]:
        shp = valid[idx]
        value = IGNORE if "ignore" in shp.get("label", "").lower() else 1
        pts = np.array([shp["points"]], dtype=np.int32)
        cv2.polylines(mask, pts, True, value, 1)
        cv2.fillPoly(mask, pts, value)
    return mask


@dataclass
class Sample:
    image_id: str
    image_path: Path
    json_path: Path
    query: str                     # 평가에 쓰는 query (queries[query_index])
    queries: list[str] = field(default_factory=list)
    is_sentence: bool = False      # ReasonSeg의 long(문장) / short(구) query 구분
    size_hw: tuple[int, int] = (0, 0)

    def load_image(self) -> Image.Image:
        return Image.open(self.image_path).convert("RGB")

    def load_gt(self) -> np.ndarray:
        """uint8 (H, W): 0 배경 / 1 물체 / 255 ignore"""
        anno = read_annotation(self.json_path)
        h, w = self.size_hw
        return polygons_to_mask(anno.get("shapes", []), h, w)


class ReasonSegDataset:
    def __init__(self, root: str | Path, split: str = "val", query_index: int = 0,
                 limit: int | None = None, ids: list[str] | None = None):
        self.root = Path(root)
        self.split = split
        self.split_dir = self.root / split
        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"{self.split_dir} 가 없습니다. ReasonSeg를 {self.root}/{{train,val,test}}/ 에 풀었는지, "
                "또는 --set paths.data_root=... 를 확인하세요. (toy: python -m data.make_toy_dataset)")
        self.query_index = query_index

        pairs = []
        for img in sorted(self.split_dir.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS and img.with_suffix(".json").exists():
                pairs.append((img.stem, img, img.with_suffix(".json")))
        if ids is not None:
            wanted = set(ids)
            pairs = [p for p in pairs if p[0] in wanted]
            missing = wanted - {p[0] for p in pairs}
            if missing:
                print(f"[warn] ids_file의 {len(missing)}개 ID가 {self.split_dir}에 없습니다 (예: {sorted(missing)[:3]})")
        if limit is not None:
            pairs = pairs[:limit]
        self._pairs = pairs
        self._cache: dict[int, Sample] = {}

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, i: int) -> Sample:
        if i not in self._cache:
            image_id, img, js = self._pairs[i]
            anno = read_annotation(js)
            queries = [str(t).strip() for t in anno.get("text", [])]
            if not queries:
                raise ValueError(f"{js}: 'text' 가 비어 있습니다")
            q = queries[min(self.query_index, len(queries) - 1)]
            with Image.open(img) as im:          # header만 읽어 크기 확인 (빠름)
                w, h = im.size
            self._cache[i] = Sample(image_id=image_id, image_path=img, json_path=js, query=q,
                                    queries=queries, is_sentence=bool(anno.get("is_sentence", False)),
                                    size_hw=(h, w))
        return self._cache[i]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    @property
    def ids(self) -> list[str]:
        return [p[0] for p in self._pairs]


def dataset_from_config(cfg: dict) -> ReasonSegDataset:
    d = cfg.get("data", {})
    ids = None
    if d.get("ids_file"):
        ids = [l.strip() for l in Path(d["ids_file"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    return ReasonSegDataset(cfg["paths"]["data_root"], split=d.get("split", "val"),
                            query_index=d.get("query_index", 0), limit=d.get("limit"), ids=ids)
