# HANDOFF

에이전트(Claude, Codex)와 사람이 작업을 넘겨줄 때 쓰는 메모. 규칙은 [AGENTS.md](AGENTS.md)의 "여러 에이전트가 같이 일할 때"를 본다.
새 항목은 위에 추가한다. 끝난 작업은 "진행 중"에서 지우고 "기록"으로 옮긴다.

## 진행 중

| branch | 누가 | 고치는 폴더 | 할 일 | 시작 |
|---|---|---|---|---|
| | | | | |

## 기록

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
