# HANDOFF

에이전트(Claude, Codex)와 사람이 작업을 넘겨줄 때 쓰는 메모. 규칙은 [AGENTS.md](AGENTS.md)의 "여러 에이전트가 같이 일할 때"를 본다.
새 항목은 위에 추가한다. 끝난 작업은 "진행 중"에서 지우고 "기록"으로 옮긴다.

## 진행 중

| branch | 누가 | 고치는 폴더 | 할 일 | 시작 |
|---|---|---|---|---|
| | | | | |

## 기록

### 2026-11-28 · codex/dev · Codex · 정성 분석 리뷰 반영
- 그림을 `results/figures/qualitative/<pick>[_<type>]/`에 저장하고 같은 이미지의 PNG를 교체한다.
- 반복 가능한 `--method`로 표시할 방법을 고른다(기본 A B C). `--compare B C_t040`처럼 비교 순서를 지정할 수 있다(기본 B C). `all_fail`은 선택한 모든 방법의 mask가 있고 각 IoU가 0.5 미만일 때만 고른다.
- 방법별 패널에 초록색 GT 윤곽선과 주황색 예측 영역을 겹쳐 그린다. 누락 mask는 방법별 장수로 한 번씩 출력한다.
- toy 데이터로 유형별 저장 경로, IoU 갱신 후 덮어쓰기, 사용자 지정 방법의 양방향 비교, 불완전한 사례 제외, 누락 경고 집계를 확인했다. `python -m pytest -p no:cacheprovider` 결과 41개 통과, diffusers가 없어 attention hook 테스트 모듈 1개 건너뜀.
- 실제 ReasonSeg 출력에서의 시각 확인은 수행하지 않았다.

### 2026-11-28 · codex/dev · Codex
- `8324923`에서 `eval.visualize` CLI와 toy 테스트를 추가했다. 이미지별 PNG는 split의 `results/figures/qualitative/`에 저장한다.
- `python -m pytest` 전체 39개 통과. diffusers가 없어 attention hook 테스트 모듈 1개는 건너뛰었다.
- toy 데이터와 mock mask로 유형 필터, 방법별 순위, 누락 파일 처리 및 PNG 생성을 확인했다. 실제 ReasonSeg와 GPU 모델 출력은 확인하지 않았다.
- 실제 출력 확인 예시: `python -m eval.visualize --split val --pick b_gt_c --type location --k 5`.

<!--
### YYYY-MM-DD · <branch> · <claude|codex|이름>
- 한 일:
- 확인한 것: (예: pytest 34 passed)
- 확인 못 한 것: (예: GPU에서 smoke_member2 미실행)
- 남은 일:
-->
