# test 계획 (결과를 보기 전에 고정)

- 고정한 날: 2026-12-05. 이 문서는 `main` `bd6d09e` 위에 작성했다.
- 작성 시점에 test split의 예측·평가를 돌린 기록은 없다([HANDOFF.md](HANDOFF.md) 기준). test 결과를 본 뒤에는 이 문서의 1~5절을 고치지 않는다. 바꿔야 하면 6절에 날짜·이유와 함께 덧붙인다.
- 목적: test 결과를 보고 비교 대상, 지표, subset, threshold를 고르는 일(leakage)을 막는다.

## 1. 비교 대상과 설정

| 항목 | 고정 값 |
|---|---|
| 데이터 | ReasonSeg test 779장, `query_index` 0 |
| 방법 | A (SAM 3 단독), B (Qwen → SAM 3), C_val (Qwen → DAAM, val에서 고른 threshold) |
| rewrite | Qwen2.5-VL-7B-Instruct, prompt `v1`, greedy, `max_new_tokens` 24, `max_pixels` 1003520, bfloat16, quantization 없음 |
| SAM 3 (A·B 같음) | official backend, `score_threshold` 0.5, `combine` union, `empty_fallback` top1, `mask_threshold` 0.5, bfloat16 |
| C | daam backend, SD v1.5, img2img `strength` 0.5, 50 steps, guidance 7.5, seed 0, fp16, `aggregate_words` mean |
| C threshold | **0.35** (val에서 gIoU 기준으로 고름). `python -m diffusion.rethreshold --split test --from-val`로만 적용한다 |
| 평가 | LISA 방식. ignore 제외, gIoU = 이미지별 IoU 평균, cIoU = ΣI/ΣU, union 0이면 IoU 1. 예측 파일이 없으면 빈 mask로 채점(`missing_pred: empty`) |
| CI | 이미지 단위 paired bootstrap 1000회, 95% percentile, seed 0 |

나머지 값은 `configs/default.yaml` 그대로다. `--set`으로 덮어쓰지 않는다.

## 2. 코드와 실행 기록

- 서버에서 test를 돌리기 직전에 `git rev-parse HEAD`를 HANDOFF에 적는다.
- 이 문서 이후 `rewrite/`, `sam3_seg/`, `diffusion/`, `eval/metrics.py`, `eval/bootstrap.py`, `configs/`를 바꿨다면 test 실행 전에 그 이유를 6절에 적는다. 출력 형식이나 로그만 바꾸는 수정은 예외다.
- rewrite는 test 전체를 한 번에 돌리고 `rewrites.json`을 고정한 뒤 A·B·C를 돌린다. B·C·C_val의 rewrites digest가 같아야 한다(평가 코드가 검사).
- 실패해서 다시 돌린 이미지는 ID와 이유를 HANDOFF에 적는다. 끝까지 실패한 이미지는 빼지 않고 빈 mask로 채점한다.

## 3. 주 비교 (하나)

- **test 전체 779장에서 C_val − B의 gIoU 차이**와 그 95% CI.
- CI 상한이 0보다 작으면 "같은 noun phrase를 줬을 때 DAAM은 SAM 3보다 gIoU가 낮다"고 쓴다. CI가 0을 포함하면 "차이를 확인하지 못했다"고 쓰고 "비슷하다"고 쓰지 않는다.
- val 참고값: −42.6 [−47.4, −37.5].

B − A와 C_val − A도 같은 방식으로 표에 넣는다. 다만 이 두 개는 주 비교가 아니라 설명용이다.

## 4. 보조 비교 (둘)

두 비교 모두 "C_val − B 격차가 subset에 따라 다른가"를 본다. 하나의 subset 안에서 Δ = gIoU(C_val) − gIoU(B)를 구하고, 두 subset의 Δ 차이를 본다.

| 이름 | 비교 | val 참고값 (CI 미계산) |
|---|---|---|
| 유형 | Δ(function) − Δ(part) | −46.4 − (−31.6) = −14.8 |
| 길이 | Δ(short) − Δ(long) | −44.2 − (−41.3) = −2.9 |

- **CI 계산**: 두 subset은 서로 다른 이미지이므로 subset마다 따로 이미지를 복원추출한다(층화 bootstrap, 1000회, seed 0). 매 회 각 subset 안에서는 C_val과 B를 같은 index로 계산하고(paired), 두 Δ의 차이를 모은 뒤 percentile CI를 낸다. `eval.evaluate`는 이 차이의 CI를 내지 않으므로 `eval.evaluate` 다음에 `python -m eval.subset_diff --split test`로 계산한다(결과: `results/subset_diffs.csv`, `results/type_by_length.csv`).
- **판단 기준**: 보조 비교가 두 개라서 Bonferroni로 각각 **97.5% CI**가 0을 포함하지 않을 때만 "격차가 subset에 따라 다르다"고 쓴다. 95% CI도 같이 적는다.
- 한쪽 subset이 10장 미만이면 숫자만 적고 판단하지 않는다(`MIN_N_FOR_SIG`와 같은 기준).
- 해석 주의: val에서 other는 전부 short였고 part는 대부분 long이었다. 유형과 길이가 섞여 있으므로 두 결과를 따로 해석하지 않는다. test의 유형 × 길이 표를 같이 적는다.

## 5. test 유형 라벨

- 유형과 우선순위는 val과 같다. location(위치) / function(용도·상식) / negation(부정문) / part(부분) / other(기타). 여러 개가 걸리면 negation > part > location > function > other로 하나만 고르고, 보조 유형은 `note`에 `type_2=`로 적는다(`eval/label_queries.py`).
- 초안: `python -m eval.label_queries --split test`. 팀원3이 `query_type`을 검수한다.
- **라벨러는 test의 예측 mask, IoU, 평가 결과를 보지 않는다.** query 텍스트만 보고 매긴다.
- **라벨을 다 매긴 뒤 평가를 돌린다.** 평가 전에 `labels.csv`의 sha256을 HANDOFF에 적어서, 결과를 본 뒤 라벨이 바뀌지 않았음을 보인다.
- **교차 라벨**: 다른 팀원 한 명이 무작위 100장을 따로 매긴다. 첫 번째 라벨러의 `query_type`과 `auto_type`은 보지 않는다. 뽑는 방법(이미지 ID 정렬 후 seed 0):

  ```bash
  python -c "import pandas as pd; d=pd.read_csv('outputs/test/labels.csv', dtype={'image_id': str}); d.sort_values('image_id').sample(n=100, random_state=0)[['image_id','query','is_sentence']].to_csv('outputs/test/labels_second100.csv', index=False)"
  ```

  일치율과 Cohen's κ를 보고한다. 불일치 행은 합의해서 고칠 수 있지만, 그것도 평가 전에 끝낸다. κ는 합의 전 값으로 보고한다.

## 6. 계획에서 벗어난 것

(test 실행 중이나 후에 계획과 달라진 것을 날짜, 무엇을, 왜 순서로 적는다. 없으면 "없음".)

- 2026-12-07 · `eval/bootstrap.py`에 `stratified_bootstrap_delta_diff`를 **추가**하고 `eval/subset_diff.py`를 새로 만들었다. 4절에서 미리 계획한 스크립트이고, 기존 함수(`bootstrap_ci`, `paired_bootstrap_diff`)는 바꾸지 않았으므로 주 비교 계산에는 영향이 없다. test 평가 전, test 결과를 보지 않은 상태에서 작성했다. 계획과 달라진 것은 아니며 2절 규칙에 따라 기록만 한다.
- 2026-12-15 · 교차 라벨을 한 명이 아니라 **두 명**이 따로 매겼다(두 명에게 부탁해서). 합의 전 κ를 세 쌍 모두와 Fleiss κ로 보고하고, 100장의 불일치는 **다수결**로 정했다(1행 변경). test 예측·평가 결과를 보기 전에 정했다. 자세한 값은 HANDOFF 2026-12-15 항목.
- 2026-12-15 · test 평가 전, 결과를 보지 않은 상태에서 다음을 정했다. Codex(gpt-6.1-sol high) 읽기 전용 리뷰의 지적을 반영했다.
  - **`eval.pairs` 지정**: `--set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'`로 돌린다. 기본 pair는 C를 가리켜서, 이 지정이 없으면 1·3절에 고정한 C_val − B가 계산되지 않는다. 1절의 "`--set`으로 덮어쓰지 않는다"에 대한 실행상 예외다. 비교 대상·방향, 모델 설정, threshold, bootstrap 횟수·CI·seed는 바꾸지 않는다. val 평가도 같은 지정으로 돌렸다.
  - **mask 검사 대상**: `eval.check_masks`는 기본으로 A·B·C만 보므로 `--method C_val`을 붙여 A·B·C·C_val을 모두 검사한다.
  - **우선순위와 어긋나는 107행 유지**: `note`의 `type_2`가 `query_type`보다 우선순위가 높은 107행은 고치지 않는다. `type_2`는 "부분일 수도"처럼 가능성을 적은 보조 메모로 보고, 5절의 우선순위는 라벨러가 두 유형이 모두 확실히 걸린다고 판단할 때 쓴다고 해석한다. val 라벨(200행 중 21행)과 같은 관행이다. 사람이 정했다.
  - **교차 라벨 기준 설명 차이**: 교차 라벨러(X1, X2)에게 기준을 설명할 때 function에 "상황 추론"을 넣었다. 5절과 `eval/label_queries.py`에는 "용도·상식"만 있다. 첫 라벨러(팀원3)는 이 설명 없이 매겼다. 보고서 한계에 적는다.
  - **blind 확인**: 라벨러 세 명(팀원3, X1, X2)이 모두 blind였다고 팀이 확인했다(2026-12-15, 사용자 전달). 교차 라벨러는 팀원3의 라벨을 보지 않았고, 라벨러는 test 예측 mask·IoU를 보지 않았다.
  - **코드 수정**(출력 검사만, 계산식은 그대로): `eval/check_masks.py`가 PNG·mode L 여부를 검사한다. `eval/evaluate.py`·`eval/label_queries.py`가 labels의 image_id를 문자열로 읽는다. `eval/subset_diff.py`가 중복 행, 라벨 누락, 두 방법의 이미지 집합 차이를 에러로 막고, `subset_diffs.csv`를 반올림하지 않는다.
  - **읽는 법**: `eval.evaluate`의 `*` 표시는 계획에 없는 유형별 비교와 cIoU에도 붙는다. 결론은 3절(전체 C_val − B gIoU 95% CI)과 4절(`subset_diffs.csv`의 97.5% CI, `judged`, `differs`)로만 낸다.

## 7. 이 문서에 없는 분석

여기 없는 비교(다른 유형, cIoU 기준 판단, prompt v2, hook backend, C 실패 원인 분석 등)는 모두 **탐색 결과**로 표시하고 결론의 근거로 쓰지 않는다. test 결과로 threshold, prompt, 설정을 다시 고르지 않는다.

## 남은 일 (test 평가 전)

- [x] 4절의 층화 bootstrap 스크립트(`eval/subset_diff.py`)와 테스트(`tests/test_subset_diff.py`). val 점추정: 유형 −14.80, 길이 −2.85 (위 표의 −2.9는 반올림한 Δ끼리 뺀 값이라 0.05 차이). 2026-12-07.
- [x] test 유형 라벨과 교차 라벨 100장, κ 기록. 2026-12-15, HANDOFF 참고.
- [x] 서버 실행 commit과 `labels.csv` sha256을 HANDOFF에 기록.
- [x] test 평가 전 Codex 리뷰와 그 지적 반영(6절 2026-12-15 두 번째 항목).

## test 결과 (2026-12-15, 1~5절은 바꾸지 않았다)

- 주 비교: C_val − B gIoU −45.2 [−47.9, −42.8] → "같은 noun phrase를 줬을 때 DAAM은 SAM 3보다 gIoU가 낮다".
- 보조 비교: 유형 −7.61, 97.5% [−17.45, 2.25] / 길이 −0.23, 97.5% [−6.53, 6.17] → 둘 다 "차이를 확인하지 못함".
- 자세한 값은 HANDOFF 2026-12-15 test-eval-results 항목. 실행 commit은 2026-12-06 항목, 최종 sha256은 2026-12-15 항목.
