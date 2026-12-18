# HANDOFF

에이전트(Claude, Codex)와 사람이 작업을 넘겨줄 때 쓰는 메모. 규칙은 [AGENTS.md](AGENTS.md)의 "여러 에이전트가 같이 일할 때"를 본다.
새 항목은 위에 추가한다. 끝난 작업은 "진행 중"에서 지우고 "기록"으로 옮긴다.

## 진행 중

| branch | 누가 | 고치는 폴더 | 할 일 | 시작 |
|---|---|---|---|---|

## 기록

### 2026-12-18 · claude/handoff-pr1-followup · Claude (로컬 Mac, GPU 없음) · PR #1 merge 뒤 HANDOFF 정리
- 한 일: 12-17 기록의 "남은 일"에서 끝난 두 항목(노트북 업로드, 보고서 요약)에 끝난 날짜와 위치를 적었다.
- 확인한 것: PR #1을 merge하기 전에 로컬 Mac에서 `test_C_results.zip`의 heatmap과 `outputs/test/results/per_image.csv`로 12-17 기록의 test 숫자를 다시 계산했다. 정중앙 픽셀 기준선 21.3%, threshold 곡선 최고점 0.4, 실패 분류 5칸의 장수·평균 IoU·B 성공률, "C 실패 676장 중 B 성공 491장, 둘 다 실패 185장, C만 성공 8장"이 모두 같았다. 무작위 픽셀 기준선은 GT 면적 비율의 기댓값으로 계산하면 12.9%로, 기록의 12.3%와 조금 다르다. 계산 방식(무작위 추출, ignore 포함 여부)이 달라서 생긴 차이로 보인다. 보고서에는 test 무작위 값을 쓰지 않는다.
- 확인 못 한 것: timestep 표(hook backend, GPU 필요)와 val 숫자.

### 2026-12-18 · claude/readme-submit-files · Claude (로컬 Mac, GPU 없음) · README 제출 파일 목록 보완
- 한 일: README "재현 방법 (제출용)"에 "GPU 없이 숫자만 확인하기" 소절을 넣고, 제출 파일 목록에 `masks/{A,B,C,C_val}/`와 `heatmaps/C/`를 더했다. `/opt/tsi/SAM3_REF`를 확인하지 못했다는 문장은 Docker Hub image 빌드 기록으로 확인한 내용으로 바꿨다.
- 확인한 것: scratch 폴더에서 test로 `check_masks` → `evaluate` → `subset_diff`를 돌려 결과 파일 4개가 `outputs/test/results/`와 바이트까지 같았다. `test_C_results.zip`의 heatmap으로 `rethreshold --split test --from-val`을 돌려 C_val mask 779장이 원래와 모두 같았고, `oracle_threshold --split test`는 oracle 31.7, pointing 313/776으로 보고서와 같았다. pytest 121 passed, 1 skipped. `smoke_member3.sh` 통과.
- 확인 못 한 것: GPU 단계(rewrite, SAM 3, DAAM)와 `smoke_member1/2`, val 전체(로컬에 val 원본 없음), `data.prepare_reasonseg`(zip 없음).

### 2026-12-18 · claude/readme-reproduce · Claude (로컬 Mac, GPU 없음) · README 재현 방법 절
- 한 일: README에 "재현 방법 (제출용)" 절을 넣었다(환경, 모델과 설정, 실행 순서, 코드와 같이 낼 파일). "환경 기록" 표도 채웠다. 제출할 때 Docker image는 내지 않고 Dockerfile로 대신한다는 내용이다.
- 값의 출처: 로컬 `outputs/test/masks/{A,B,C,C_val}/_run.json`, `outputs/test/rewrites.json` meta, `astrago/Dockerfile`, `astrago/README.md`. greedy decoding은 `rewrite/backends.py`의 `do_sample=False`로 확인했다.
- 확인 못 한 것: 실행 image 안의 `/opt/tsi/SAM3_REF`(Dockerfile 고정값 `31cb7e6`만 확인). `facebook/sam3`·SD 1.5 checkpoint의 HF revision은 기록이 없다. val `_run.json`은 로컬에 없어 test 기록으로 적었다.
- pytest: 121 passed, 1 skipped.

### 2026-12-17 · claude/c-test-diagnosis · 팀원2 Colab 실행, Claude 작성·검증 · C test 진단과 timestep 탐색 (모두 탐색 결과)
- TEST_PLAN 7절의 **탐색 결과**다. 주 비교·보조 비교(12-15 기록)는 바꾸지 않는다. 공식 방법 C는 DAAM + threshold 0.35(val에서 선택) 그대로다.
- val 백업(`backup_outputs_1206.tgz`)을 받지 못해 test로 실행했다. 그래서 "설정 비교를 test에서 했다"는 점을 해석에 붙인다.
- 실행 commit `81acb850b4967e4faf8430044a42f854c01041c3`(main). 노트북 2개, Colab:
  - `E_test_C_analysis.ipynb` (CPU): C 진단, 실패 분류, 예시 그림
  - `E_timestep_explore_test.ipynb` (T4): hook backend timestep 비교
- 입력:
  - 12-06 C test 산출물(`test_C_results`): heatmaps/C, masks/C, masks/C_val 각 779장, `rewrites.json` digest `5bef30cca09c`(B·C·C_val과 같음). `_words.jsonl` 기준 DAAM 단어 실패 0장.
  - 이미지·GT: LISA 공개 폴더의 `test.zip` → `data.prepare_reasonseg`, 779장.
  - 유형 라벨: `labels_r3_preconsensus.csv`(sha256 `ba6add11…`, 일치 확인)에 12-15 합의 1행(`1415494775_d0be78c418_o` function → part)을 반영. note 문구가 달라 sha256은 최종본(`3a92e1ed…`)과 다르지만, 이 라벨로 다시 계산한 유형별 gIoU 15개(A·B·C_val × 5유형)가 12-15 `results.csv`와 모두 같다.
- 재현 확인: C_val의 이미지별 intersection·union이 `per_image_C_val.csv`와 779장 모두 같다. gIoU 23.05, cIoU 25.42.

**1. C 진단 (test, 빈 GT 3장 제외 776장)**

| 항목 | val (11-29 기록) | test |
|---|---|---|
| threshold 0.35 (val 선택) | 23.3 | 23.05 |
| Otsu | 22.8 | 23.77 |
| test 곡선 최고점 (보고 금지) | – | 0.4에서 23.55 |
| oracle (이미지별 최적 threshold, 상한) | 33.2 | 31.69 (cIoU 36.19) |
| pointing (최댓값이 GT 안) | 39.3% (77/196) | 40.3% (313/776) |
| 기준선: 정중앙 / 무작위 픽셀 | 19.4% / 13.6% | 21.3% / 12.3% |

- threshold 곡선은 0.05에서 약 13, 0.4에서 23.6, 0.95에서 약 0. 0.35는 최고점 근처(0.3~0.45)에 있다.

**2. 실패 분류 (성공 기준 IoU 0.5, 최댓값 한 점으로 위치 판정)**

| 분류 | 비율 (장수) | C_val 평균 IoU | 같은 이미지에서 B 성공(IoU ≥ 0.5) |
|---|---|---|---|
| 성공 | 12.9% (100) | 0.68 | 92.0% |
| 범위 실패, 최적 threshold로 회복 가능 | 6.2% (48) | 0.33 | 83.3% |
| 범위 실패, 회복 불가 | 21.3% (165) | 0.21 | 77.0% |
| 위치 실패 (최댓값이 GT 밖) | 55.3% (429) | 0.12 | 69.0% |
| 최댓값이 ignore 영역 | 4.4% (34) | 0.30 | 82.4% |

- C가 성공하지 못한 676장 중 72.6%(491장)는 B가 같은 phrase로 성공했다. 둘 다 실패 185장(23.8%), C만 성공 8장.
- 유형별 위치 실패: function 52.7%, part 63.6%, other 64.4% (location 11장, negation 9장은 값만). 길이별: short 67.2%, long 51.4%.

**3. timestep 탐색 (hook backend, test 779장, threshold Otsu, 해상도 16+32, prompt v1 phrase)**

| 설정 | gIoU | C(DAAM, Otsu) 대비 paired [95% CI] | oracle | pointing |
|---|---|---|---|---|
| C (DAAM, `masks/C`) | 23.8 | – | 31.7 | 40.3% |
| hook t=50 | 25.9 | +2.1 [1.4, 3.0] | 36.5 | 45.0% |
| hook t=100 | 26.2 | +2.4 [1.7, 3.2] | 36.8 | 46.1% |
| hook t=300 | 26.0 | +2.2 [1.5, 3.0] | 36.9 | 47.0% |
| hook t=500 | 25.0 | +1.3 [0.5, 2.0] | 33.8 | 43.8% |
| hook [100, 200, 300] (repo 기본) | 26.9 | +3.2 [2.4, 4.0] | 38.4 | 50.3% |

- C_val(0.35) 대비로는 +2.0~+3.9, 모두 CI가 0을 포함하지 않는다.
- 가장 높은 설정도 B(68.3)와 41%p 이상 차이. heatmap 추출 방식이나 노이즈 단계를 바꿔도 격차는 거의 줄지 않는다.
- hook이 DAAM보다 높은 이유는 확인하지 않았다(가설: DAAM img2img는 다시 그리는 동안 그림이 원본에서 멀어질 수 있다).

- 확인한 것: 위 재현 확인, 두 노트북의 진단 계산이 같은 입력에서 같은 값을 냄, timestep 노트북의 C 재현값(23.05 / 31.69 / 313/776).
- 확인 못 한 것: val 숫자 대조와 val에서의 timestep 비교(백업 없음). hook 실행 환경 버전은 `timestep_run_env.json`에만 있다.
- 결과 위치: 팀원2 Google Drive `ml-project/explore_test/analysis/`, `ml-project/explore_test/timestep/` (git 밖). 그림: `test_threshold_curve.png`, `test_C_examples.png`, `timestep_examples.png`.
- 남은 일:
  - 노트북 2개를 `diffusion/notebooks/`에 올린다. → 2026-12-18에 PR #1로 main에 들어갔다.
  - 보고서: 방법 C 설명, C 진단·timestep 탐색 요약 (탐색 결과로 표시). → `ml 보고서 초안_수정8.docx` 4.3절과 5.5절에 넣었다. hook 수치에는 "test를 보며 설정을 탐색한 Colab 노트북 결과로, 방법 C의 공식 성능으로 보고하지 않는다"라는 단서를 붙였다.
  - val 백업과 test 전체를 팀 Drive에 백업 (12-06, 12-15 기록의 남은 일과 같음).

### 2026-12-15 · claude/test-eval-results · Claude 실행 (로컬 Mac, GPU 없음) · test 평가 결과
- 실행 commit `e853b4a2885d2edcf7e54eb8980db0b1784e1b17`(main). 입력:
  - `tsi_test_outputs.tgz`의 masks(A, B, C, C_val 각 779장)와 `rewrites.json`. sha256 `d17d8b6e…`, Downloads의 `rewrites.json`과 같다.
  - `labels.csv` sha256 `3a92e1ed…`. 12-15 기록과 같다.
- 실행 (TEST_PLAN 1·6절 그대로):
  1. `eval.check_masks --split test --method A --method B --method C --method C_val` → 네 폴더 모두 OK. 779/779, 누락 0, 크기·형식(PNG, mode L, 0/255) 통과. B·C·C_val digest `5bef30cca09c`.
  2. `eval.evaluate --split test --method A --method B --method C_val --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'` → 경고 없음(resize 0, 라벨 누락 0, missing 0).
  3. `eval.subset_diff --split test`.
- **주 비교 (3절)**: 전체 779장 C_val − B gIoU **−45.2 [−47.9, −42.8]**. CI 상한이 0보다 작으므로 "같은 noun phrase를 줬을 때 DAAM은 SAM 3보다 gIoU가 낮다". val은 −42.6 [−47.4, −37.5]였다.
- 설명용 (3절):

  | 방법 | gIoU (95% CI) | cIoU (95% CI) |
  |---|---|---|
  | A | 32.0 [29.3, 34.5] | 25.6 [21.3, 29.8] |
  | B | 68.3 [65.9, 70.6] | 63.4 [57.1, 69.2] |
  | C_val | 23.0 [21.4, 24.7] | 25.4 [21.8, 28.4] |

  - B − A: gIoU +36.3 [33.3, 39.6].
  - C_val − A: gIoU −8.9 [−11.4, −6.4].
- **보조 비교 (4절, 97.5% CI로 판단)**:

  | 비교 | 점추정 | 95% CI | 97.5% CI | 판단 |
  |---|---|---|---|---|
  | Δ(function, n=600) − Δ(part, n=99) | −7.61 (−47.79 − (−40.18)) | [−16.13, 0.75] | [−17.45, 2.25] | 차이를 확인하지 못함 |
  | Δ(short, n=189) − Δ(long, n=590) | −0.23 (−45.41 − (−45.17)) | [−5.90, 5.75] | [−6.53, 6.17] | 차이를 확인하지 못함 |

  - 유형 × 길이: function 492 long / 108 short, part 80 / 19, other 14 / 46, location 4 / 7, negation 0 / 9.
- 그 밖의 숫자는 모두 탐색 결과(7절)다. 유형별 표, cIoU, `diffs.csv`의 `*` 표시가 여기에 해당한다. negation은 9장이라 숫자만 적는다.
- 결과 위치: 로컬 `outputs/test/results/`(`results.csv`, `diffs.csv`, `per_image.csv`, `subset_diffs.csv`, `type_by_length.csv`, `figures/`). git 밖이다.
- 계획에서 벗어난 것: 없음(6절에 적은 예외 그대로).
- 남은 일:
  - `outputs/test/`(results, masks, labels 파일)를 팀 Drive에 백업.
  - 보고서에 결과와 한계를 쓴다. 한계: B − A에 이미지 입력 효과가 섞임(12-09), 교차 라벨 기준 설명 차이(12-15).

### 2026-12-15 · claude/pre-test-eval-fixes · Claude 수정, Codex 리뷰 · test 평가 직전 점검
- Codex(gpt-6.1-sol high, 읽기 전용) 리뷰를 받았다. 판정: "고친 뒤 진행". 주 비교, 층화 bootstrap, LISA 정의, digest 검사, 최종 라벨 sha256은 계획과 맞다고 확인했다. Codex는 test 평가를 돌리지 않았고 test mask도 열지 않았다.
- 차단 4건 처리 (자세한 내용은 TEST_PLAN 6절):
  1. `check_masks`가 C_val을 빼먹는다 → test에서는 `--method A --method B --method C --method C_val`로 돌린다.
  2. `--set eval.pairs`는 필요하지만 1절 문구와 충돌한다 → 실행상 예외로 6절에 적었다.
  3. 우선순위와 어긋나는 107행 → **유지**(사람이 결정). 해석은 6절.
  4. blind 확인과 기준 설명 차이 → 라벨러 세 명 모두 blind였다고 팀이 확인했다(사용자 전달). "상황 추론" 설명 차이는 6절과 보고서 한계에 적는다.
- 권장 3건 반영:
  - `check_masks`가 PNG·mode L·uint8을 검사한다. 예전 검사는 palette PNG(index 255 = 검정)를 통과시켰는데, `load_mask`에서는 배경으로 읽혔다. 재현해서 확인했다.
  - labels의 image_id를 문자열로 읽는다(`evaluate`, `label_queries`).
  - `subset_diff`가 중복 행, 라벨 누락, 두 방법의 이미지 집합 차이를 에러로 막는다. `subset_diffs.csv`는 반올림하지 않는다.
- 테스트: `tests/test_pre_test_checks.py`(palette PNG 거부), `tests/test_subset_diff.py`에 3개 추가. `python -m pytest`: 121 passed, 1 skipped.
- Codex 재검토(같은 모델, 읽기 전용): "평가 진행 가능". 남은 차단·권장 없음.
- 남은 일: main merge 후 test 평가.
  1. `tsi_test_outputs.tgz`의 masks와 rewrites.json을 `outputs/test/`로 옮긴다.
  2. `check_masks`(C_val 포함) → `evaluate`(pair 지정) → `subset_diff`.

### 2026-12-15 · claude/test-labels-final · 사람 라벨, Claude 계산 · test 교차 라벨과 최종 labels.csv
- 교차 라벨: 팀원3이 아닌 두 명(X1, X2)이 `labels_second100.csv`의 100장(seed 0)을 따로 매겼다. TEST_PLAN은 한 명을 계획했는데 두 명에게 부탁해서 셋이 되었다. 두 파일 모두 100장 ID·query가 목록과 같다.
- 합의 전 일치도 (`query_type` 기준, R3 = 팀원3):

  | 쌍 | 일치 | Cohen's κ |
  |---|---|---|
  | R3 – X1 | 91/100 | 0.760 |
  | R3 – X2 | 87/100 | 0.728 |
  | X1 – X2 | 80/100 | 0.562 |
  | 셋 | 79/100 전원 일치 | Fleiss κ 0.677 |

  - 갈린 21행은 모두 2 대 1이다. 소수 쪽은 X2 12행, X1 8행, R3 1행.
  - 갈린 유형: ① 상황 판단 query("the winner of this game" 등)의 other / function 경계, 라벨러마다 일관되지 않다. ② "where" 질문의 location / function(X2만 location, 4행). ③ 부분인지 애매한 것(로고, 시간 표시부, salad 재료)의 part / function.
  - 영향 가능성: Claude가 교차 라벨러에게 기준을 설명할 때 function에 "상황 추론"을 넣었다. 원래 문서에는 "용도·상식"만 있다. X1의 상황 판단 → function은 이 설명의 영향일 수 있다.
- 합의(사람이 결정, 2026-12-15): 100장은 **다수결**. 바뀐 행은 1행이다. `1415494775_d0be78c418_o`(chicken salad 재료) function → part, note에 표시했다. 나머지 679장은 R3 그대로.
- 최종 `outputs/test/labels.csv` sha256 **`3a92e1ed2f22338a63237f79b8703a33d4464471d1bd2f32bd982361ab85a82a`**. 분포: function 600, part 99, other 60, location 11, negation 9. 합의 전과의 차이는 위 1행과 파일 끝 줄바꿈뿐이다.
- 로컬 `outputs/test/`에 보관 (git 밖):
  - `labels_r3_preconsensus.csv` (`ba6add11…`)
  - `labels_second100_X1.xlsx` (`827ef90a…`)
  - `labels_second100_X2.xlsx` (`9873af91…`)
  - `labels_draft_auto.csv`
- blind 확인: 이 항목을 쓸 때는 답을 받기 전이었다. 같은 날 팀이 확인했다(사용자 전달): X1·X2는 팀원3의 파일을 보지 않았고, 라벨러는 test 예측을 보지 않았다. X1의 note 표현("상황 판단", "비유", "비교")이 팀원3과 비슷한 것은 Claude의 기준 설명에서 왔을 수 있다.
- 남은 일: test 평가. `eval.check_masks` → `eval.evaluate --split test` → `eval.subset_diff --split test`. 예측 mask는 `~/Downloads/tsi_test_outputs.tgz`에 있다.

### 2026-12-14 · claude/test-labels-reviewed · 팀원3 라벨, Claude 확인 · test 유형 라벨 1차 검수본
- 받은 것: 팀원3이 `query_type`을 직접 검수한 779행(사용자가 전달한 내용). xlsx와 csv 두 파일이 왔고 라벨·note가 완전히 같다. 교차 라벨은 아직 없다.
- 로컬 Mac의 `outputs/test/labels.csv`에 넣었다. **교차 라벨·합의 전** sha256: `ba6add117ff8508fe32aeb3c20490d7faf65c4e1dd32904d8a9e0dc2c13cd97a`. 규칙 초안은 `labels_draft_auto.csv`로 남겼다.
- 확인한 것: image_id·query·`auto_type`이 초안과 모두 같다. 중복, 빈 라벨, 잘못된 유형 이름 없음. 초안에서 238행이 바뀌었다(other → function 134행이 가장 많다).
  - 분포: function 601, part 98, other 60, location 11, negation 9. negation은 10장 미만이라 숫자만 적는다.
- 주의: `note`의 `type_2`가 `query_type`보다 우선순위가 높은 행이 107개다(function에 part 41, location 34, negation 2 / other에 function 23 등 29 / location에 part 1). 5절의 우선순위를 글자 그대로 적용하면 유형이 바뀔 행이다. "부분일 수도"처럼 애매해서 보조로 적은 경우가 많고, val 라벨에도 200행 중 21행 있다. 바꾸지 않았다. 유지할지는 사람이 평가 전에 정한다.
- 확인 못 한 것: 라벨러가 예측 mask·IoU를 보지 않았는지는 파일로 확인할 수 없다.
- 교차 라벨용 빈 시트 `outputs/test/labels_second100_blank.xlsx`를 만들었다(`labels_second100.csv`와 같은 100장, 같은 순서). 팀원3이 아닌 사람이 `labels.csv`를 보지 않고 채운다.
- 남은 일: 교차 라벨 100장 → 합의 전 일치율·κ → 합의 → 최종 `labels.csv` sha256 기록 → test 평가. test 평가는 아직 돌리지 않았다.

### 2026-12-09 · claude/report-notes · Claude · test 라벨 초안과 보고서 한계 문장
- test 라벨 초안 (사람이 test.zip을 받고, Claude가 로컬 Mac에서 실행):
  - `python -m data.prepare_reasonseg --zips ~/Downloads/test.zip --out datasets/ReasonSeg` → 779쌍.
  - `python -m eval.label_queries --split test` → `outputs/test/labels.csv` 779행. image_id와 query가 test `rewrites.json`과 모두 일치함을 확인했다.
  - 규칙 초안(`auto_type`): function 396, other 189, part 127, location 39, negation 28. `query_type`은 아직 `auto_type`을 그대로 복사한 상태이고, 사람 검수 전이다.
  - 초안 sha256 `6451ed1100e98a95…`. 이 값은 검수 전 초안의 것이고, 평가 전에 최종 `labels.csv`의 sha256을 따로 적어야 한다.
  - 교차 라벨용 `outputs/test/labels_second100.csv`: TEST_PLAN 5절 명령 그대로(seed 0), 100행, 열은 `image_id`, `query`, `is_sentence`. sha256 `524b3c2e9b1ccff3…`.
  - 두 파일은 `outputs/` 아래라 git에 없다. 팀원에게는 따로 전달한다.
- 보고서 한계 절에 넣을 문장. Qwen 입력이 이미지와 query 둘 다임을 `rewrite/backends.py`에서 확인했다.
  > 방법 B의 Qwen2.5-VL은 query와 함께 이미지를 입력받아 noun phrase를 만들기 때문에, B − A의 차이에는 query를 짧은 phrase로 바꾼 효과와 MLLM이 이미지를 보고 대상을 찾아낸 효과가 섞여 있으며, 이 실험만으로는 두 효과를 분리할 수 없다(B와 C는 같은 phrase를 쓰므로 주 비교인 C − B에는 영향이 없다).
  - 두 효과를 나누려면 이미지 없이 query만 넣는 B′를 돌려야 한다. 돌리지 않았고 숫자도 없다. 돌린다면 TEST_PLAN 7절에 따라 탐색 분석으로 표시한다.
- 남은 일: 팀원3의 `query_type` 검수, 다른 팀원의 교차 라벨 100장, κ 계산과 합의, 최종 `labels.csv` sha256 기록, 그다음 test 평가.

### 2026-12-07 · claude/stratified-bootstrap · Claude · 보조 비교용 층화 bootstrap
- 한 일:
  - `eval/bootstrap.py`에 `stratified_bootstrap_delta_diff` 추가. 기존 함수는 그대로다.
  - `eval/subset_diff.py` 새로 만듦. `results/per_image.csv`와 `labels.csv`를 읽어 Δ(function)−Δ(part), Δ(short)−Δ(long)을 계산한다. Δ = gIoU(C_val) − gIoU(B).
  - subset마다 따로 복원추출하고, subset 안에서는 paired로 계산한다. 1000회, seed 0. 95%와 97.5%(Bonferroni) CI를 내고, 양쪽 n≥10이고 97.5% CI가 0을 포함하지 않을 때만 `differs`로 표시한다.
  - 출력은 `results/subset_diffs.csv`와 유형 × 길이 표 `results/type_by_length.csv`.
  - `tests/test_subset_diff.py` 6개 추가. 점추정, CI 순서, seed 재현, paired 동작, n<10 판단 안 함, 0으로 시작하는 ID 보존을 본다.
  - TEST_PLAN 4절에 실행 명령을 적고, 6절에 `eval/bootstrap.py` 변경을 기록하고, 남은 일에 체크했다.
- 사용: `python -m eval.evaluate --split test` 다음에 `python -m eval.subset_diff --split test`.
- 확인한 것:
  - `python -m pytest`: 117 passed, 1 skipped.
  - val 백업(`backup_outputs_1206.tgz`의 `outputs/val/results/per_image.csv`, `outputs/val/labels.csv`)으로 돌렸다. 점추정이 기존 `diffs.csv`의 Δ와 같다.
    - 유형: −46.36 − (−31.56) = **−14.80**, 95% [−29.66, −0.51], 97.5% [−31.95, 1.45] → 차이를 확인하지 못함.
    - 길이: −44.16 − (−41.31) = **−2.85**, 95% [−12.60, 7.50], 97.5% [−14.86, 8.66] → 차이를 확인하지 못함.
    - val 유형 × 길이: function 88 long / 55 short, part 22 / 5, other 0 / 18.
  - val에서 유형 비교는 95% CI로는 0 밖이지만 97.5% CI로는 0을 포함한다. 계획한 기준(97.5%)으로는 "확인하지 못함"이다. val 값은 참고용이다.
- 확인 못 한 것: test에는 아직 돌리지 않았다(라벨과 test 평가가 먼저다).
- 남은 일: test 유형 라벨과 교차 라벨 100장, `labels.csv` sha256 기록, 로컬 test 평가.

### 2026-12-06 · claude/test-run-record · 사람이 서버 실행, Claude 검증 · test 779장 예측 생성과 Astrago 이전
- 배경: Astrago는 2026-12-06 밤까지만 쓸 수 있다. 그 뒤로는 서버의 `/data/reasonseg`(결과, 모델 캐시, venv)를 쓸 수 없다고 본다.
- 한 일 (서버, 사람이 실행. [TEST_PLAN.md](TEST_PLAN.md) 1·2절 설정 그대로):
  - 실행 commit `41c5eec1679e49b57573f05518aa591c135f2db1`.
  - `rewrite.run --split test`: 779장, 6분 24초, digest `5bef30cca09c3b9c…`.
  - `sam3_seg.run --method A/B --split test`: 각각 779장, failed 0 (B 3분 8초).
  - `diffusion.run --split test` (daam): 779장, failed 0, 28분. 처음 실행은 `venvs/daam/bin/python`이 없다는 에러로 시작하지 못해서 `FORCE=1 bash astrago/setup_venv.sh daam`로 venv를 다시 만든 뒤 돌렸다.
  - `diffusion.rethreshold --split test --from-val`: C_val 779장, failed 0.
  - `eval.evaluate --split test`는 돌리지 않았다. TEST_PLAN 5절대로 test 유형 라벨을 먼저 매긴다.
- Claude가 로컬에서 확인한 것 (받은 압축 파일 기준):
  - A, B, C, C_val mask와 `heatmaps/C`가 각 779장. 이미지 ID 집합이 `rewrites.json`의 779개와 같다. mask는 모두 8-bit grayscale(`L`)이고 값은 0과 255뿐이다.
  - B·C·C_val의 `rewrites_digest`가 같다(`5bef30cc…`). rewrites meta: Qwen2.5-VL-7B-Instruct(revision `cc59489…`), prompt v1, bfloat16, quantization 없음, `max_pixels` 1003520, `max_new_tokens` 24. 빈 phrase 0개.
  - `_run.json`의 settings와 versions가 val과 같다. 다른 것은 경로와 시작 시간뿐이다. 다시 만든 daam venv도 python 3.10.22, torch 2.1.2+cu121, diffusers 0.21.2, transformers 4.30.2, daam 0.2.0으로 val과 같다. SAM 3 쪽은 torch 2.10.0+cu128, transformers 5.9.0, sam3 0.1.0.
  - C_val의 threshold는 0.35이고, 출처는 val `c_threshold.json`(gIoU 기준, n=200, 2026-11-29 생성)이다.
  - test 로그(rewrite, sam3, diffusion)에 Traceback이 없다.
  - 그래서 TEST_PLAN 6절(계획에서 벗어난 것)에 적을 것은 없다고 판단했다.
- 확인 못 한 것: mask H×W가 원본 이미지와 같은지(로컬에 test 이미지 없음, 평가 때 `eval.check_masks`로 확인). 예측 품질은 보지 않았다.
- 파일 위치 (서버 밖, git 제외):
  - `backup_outputs_1206.tgz` (99 MB): val 전부. masks(A, B, C, C_val), heatmaps, `rewrites.json`, `labels.csv`, `results`, `results_1129`, `results_1130`. 11/29 항목에서 위치를 몰랐던 results_1130이 여기 있다.
  - `tsi_test_outputs.tgz` (396 MB): `outputs/test`(rewrites, masks 4개, heatmaps/C)와 서버 `logs/`.
  - 둘 다 현재 서버를 돌린 팀원의 Mac Downloads에만 있다. 팀 구글 드라이브에 올려야 한다.
- 남은 일: 압축 파일 두 개를 팀 드라이브에 올리기. test 유형 라벨과 교차 라벨 100장. 보조 비교용 층화 bootstrap 스크립트. 그 뒤 로컬에서 test 이미지(GT)를 받아 평가. 평가 전에 `labels.csv` sha256을 기록한다.

### 2026-12-05 · claude/test-plan · Claude + 팀원(사람) · test 계획 고정
- 한 일: [TEST_PLAN.md](TEST_PLAN.md)를 새로 만들어 test 결과를 보기 전에 고정할 것을 적었다. 방법과 설정, 주 비교(test 전체 C_val − B gIoU 하나), 보조 비교 두 개, test 유형 라벨 절차, 교차 라벨이 들어 있다.
- 사람이 정한 것: 보조 비교는 Δ(function) − Δ(part)와 Δ(short) − Δ(long) 두 개(Δ = C_val − B gIoU). 교차 라벨은 무작위 100장.
- Claude가 정한 것 (test 전에는 바꿀 수 있음): 보조 비교 판단은 Bonferroni 97.5% CI로 한다. subset 차이의 CI는 층화 bootstrap(subset마다 따로 복원추출, 안에서는 paired)으로 낸다. 평가 전에 `labels.csv` sha256을 기록한다. κ는 합의 전 값으로 보고한다.
- 확인한 것: pytest 통과. val 참고값(Δ function −46.4, part −31.6, short −44.2, long −41.3)은 HANDOFF의 기존 숫자에서 계산했다.
- 확인 못 한 것: test를 정말 아무도 안 돌렸는지는 HANDOFF 기록으로만 확인했다(서버는 보지 않음).
- 남은 일: 보조 비교용 층화 bootstrap 스크립트(`eval/`), test 유형 라벨과 교차 라벨, 서버 실행 commit 기록.

### 2026-12-05 · claude/other18-human-review · Claude + 팀원(사람) · other 18장 사람 독립 분류와 합의
- 한 일: 아래 2026-11-30 항목의 AI 분류(Claude + astra 합의)를 사람 한 명이 따로 분류해 대조했다. 판정자는 원본 이미지·GT overlay·query·phrase만 보고 4범주(대상 교체 / 선택 단서 손실 / 대상 보존 / 판정 보류) 중 하나를 골랐다. AI 분류와 A/B/C 예측·IoU는 보지 않았다(검수 페이지에서 접힌 `<details>`로 가림).
- 독립 일치: 10/18, Cohen's κ 0.38. 사람 분포는 보존 9, 손실 4, 교체 3, 보류 2. AI 분포는 손실 9, 보존 5, 교체 3, 보류 1.
- 불일치 8장 (사람 → AI): 862728 cookies 교체→손실, 840300 basketball players 보존→손실, 776331 shadows 보존→손실, 231082 palm trees 보존→손실, 141564 mario characters 보존→손실, 170318 black gloves 보류→교체, 151656 rusty ships 보류→손실, 134357 caves 손실→보류.
- 합의: 불일치 8장 모두 정의("phrase만으로 정답을 이미지 안 다른 후보와 구별할 수 있는가")를 다시 확인한 뒤 AI 판정으로 정했다. 사람 판정자는 query와 phrase를 함께 보고 판단한 경우가 많았다고 했다. 최종 집계는 2026-11-30 항목과 같다(교체 3, 손실 9, 보존 5, 보류 1).
- 한계: 사람 판정자 1명. 합의 과정에서 Claude가 AI 판정 근거를 설명했으므로 최종 라벨은 AI 쪽으로 기울었을 수 있다(8장 모두 AI 판정으로 결정). 이 분류의 신뢰도를 보여 주는 숫자는 독립 일치율(10/18, κ 0.38)이고, "사람이 처음부터 검수했다"고 쓰지 않는다. 판정자 사이에서 범주 정의가 흔들렸으므로, test에서 쓰려면 정의와 예시를 먼저 문서로 고정한다.
- 발표(2026-12-02): other18 슬라이드에 "팀원 1명이 AI 분류와 예측을 보지 않고 따로 분류해 10/18 일치(κ 0.38), 불일치 8장은 정의를 다시 확인해 합의"로 적었다.
- 파일: 검수 페이지와 라벨표는 로컬 `outputs_review/other18/`(`index.html`, `human_labels.tsv`: no, image_id, phrase, human_independent, ai_consensus, agree, final_after_discussion). `outputs*/` 규칙에 따라 git에 올리지 않았다.
- 확인 못 한 것: 두 번째 사람 판정자, test.

### 2026-11-30 · claude/other-cases · Claude + astra · val 유형 other 18장 사례 분석
- 한 일: 서버에서 `python -m eval.visualize --split val --type other --pick random --k 18 --method A --method B --method C_val`로 그림 18장을 만들었다(사람이 실행, `outputs/val/results/figures/qualitative/random_other/`). Claude와 astra(gpt-6.2-astra)가 각자 분류한 뒤 다른 판정 3건과 집계 기준을 상의해 합의했다.
- 분류 기준(1단계, rewrite 의미): 대상 교체(phrase가 GT와 다른 물체), 선택 단서 손실(phrase가 GT와 이미지 안 다른 후보에 모두 맞음), 대상 보존(phrase로 같은 대상 특정 가능), 판정 보류. 2단계로 B mask가 무엇을 덮었는지 기록했다.
- 합의 결과: 대상 교체 3, 선택 단서 손실 9, 대상 보존 5, 판정 보류 1.

  | 범주 | 이미지(앞 6자리) · query → phrase (A → B IoU) |
  |---|---|
  | 대상 교체 | 604450 reflection of the object → coins (0.95 → 0.00), 998317 something hot and light → firewood (0.82 → 0.00), 170318 the man who seems to lose → black gloves (0.44 → 0.00) |
  | 선택 단서 손실 (a) 정답과 다른 후보를 함께 덮음 | 명확 5: 862728 stacked cookies → cookies (0.97 → 0.26), 840300 shooting a free throw → basketball players (0.95 → 0.74), 767040 may need repair → black cars (0.49 → 0.51, A도 두 차), 765775 tongue out → dogs (0.01 → 0.28, A는 혀만), 141564 stronger Mario → mario characters (0.76 → 0.58, A도 작은 마리오). 확신 낮음 2: 231082 solitary tree → palm trees (0.84 → 0.82), 776331 shadow of the red car → shadows (0.89 → 0.89) |
  | 선택 단서 손실 (b) 다른 후보만 덮음 | 151656 fastest sinking ship → rusty ships (0.00 → 0.00, A도 같은 다른 배) |
  | 선택 단서 손실 (c) 정답 후보만 덮음 | 115360 already won → wrestlers (0.95 → 0.84, 정답 선수 일부 누락) |
  | 대상 보존 | 850060 different from the other plants → flowers (0.01 → 0.93, A는 화면 거의 전체), 565280 closer to lipstick color → red cars (0.98 → 0.98), 523516 reaches the sky → palm trees (0.85 → 0.87), 219574 unopened flower bud → unopened flower buds (0.72 → 0.21, GT도 여러 봉오리인데 B가 대부분 놓침), 151252 speaking currently → people speaking (0.95 → 0.00, B가 다른 참석자 선택) |
  | 판정 보류 | 134357 places for further exploration → caves (세 방법 모두 0.16, 암벽 전체를 덮음) |

- B IoU 0.00인 5장: 대상 교체 3, 다른 배 선택 1(A도 같음), 대상 보존인데 다른 사람 선택 1. 빈 예측은 0장이고, 5장 모두 "다른 instance까지 union으로 합친" 경우가 아니다. 170318은 B가 덮은 장갑 일부가 GT ignore(마젠타)와 겹친다. 998317에서 B가 덮은 작은 조각의 정체는 불확실하다.
- 해석 (경향): other에서 B가 A보다 낮은 것은 Qwen의 대상 교체(3장, 모두 B 0점)와 선택 단서 손실(9장 중 7장에서 B가 다른 후보까지 덮음)이 섞인 결과로 보인다. 복수형 자체가 원인이라고는 말할 수 없다(flower buds·caves는 GT도 여럿). rewrite가 확실히 도운 사례는 850060 하나다. C에서는 그림자(776331, 0.04)와 가는 야자수(523516, 0.02)에서 heatmap이 차·건물로 끌려갔다.
- 판정이 갈렸던 것: 776331은 Claude가 보존 → 손실로 바꿈("of the red car"가 빠짐). 151252는 Claude가 손실(단수와 "currently"가 빠짐), astra가 보존("speaking"이 남음, 다른 발언자 확인 불가) → 보존으로 합의하되 확신 낮음. 134357은 astra가 보존 → 보류로 바꿈.
- 한계: 두 판정자 모두 IoU가 찍힌 그림을 보고 분류했다(blind 아님). 사람 판정자 검수 없음(→ 2026-12-05 항목에서 사람 1명이 독립 분류). 그림 해상도로 작은 추가 영역(231082, 776331)의 정체는 확신하기 어렵다. 18장 사례라 비율을 일반화하지 않는다.
- 남은 일: 팀원 한 명이 IoU를 가리고 1단계 분류를 다시 매겨 일치율을 본다. prompt v2(구별 단서 유지)는 이 결과만으로 정하지 않는다. 한다면 별도 output root에서 B·C를 함께 다시 돌리고 탐색 결과로만 보고한다.

### 2026-11-30 · claude/plot-font-candidates · Claude 작성, Codex(sol) 리뷰 · 서버 그림 글자가 전부 □로 나오던 문제
- 증상: 서버의 `eval.visualize` 그림에서 영어 제목·query까지 모든 글자가 □로 나왔다. 서버에서 `korean_font_path()`가 matplotlib 동봉 `LastResortHE-Regular.ttf`를 반환했다(사람이 확인). 이 폰트는 모든 글자를 상자 glyph로 매핑해 한글 glyph 검사를 통과한다. 기존 코드는 후보 이름을 우선순위로만 쓰고 폰트 전체를 훑었다.
- 한 일: `eval/plot_font.py`가 `FONT_CANDIDATES` 이름의 폰트만 보고, 한글 라벨 글자와 영문 대·소문자·숫자·제목 구두점 glyph가 모두 있어야 고른다. 없으면 기존대로 DejaVu Sans와 영어 라벨. 테스트 3개 추가(후보 밖 폰트 무시, 라틴 glyph 누락, LastResort만 있을 때 DejaVu 적용까지).
- Codex(gpt-6.1-sol high) 리뷰: merge 가능. 비차단 2건(라틴 검사 글자 부족, 선택→적용 연결 테스트 없음)을 반영했다. `.ttc`의 첫 face만 검사하는 기존 한계는 남는다.
- 확인한 것: pytest 전체 통과. Mac에서는 그대로 AppleGothic을 고른다.
- 확인 못 한 것: 서버에서 새 그림. `git pull` 후 그림을 다시 만들면 된다(`eval.visualize`는 같은 이름으로 덮어쓴다).
- 남은 일: 그림에 한글을 쓰려면 이미지에 `fonts-noto-cjk`를 넣어야 한다(재빌드, 사람이 결정). 지금 그림은 영어만 써서 필요 없다.

### 2026-11-30 · claude/val-types · Claude · 서버 val 유형별 평가 결과
- 한 일 (서버, 사람이 실행): 유형 라벨을 `outputs/val/labels.csv`로 올리고 `eval.evaluate --split val --method A --method B --method C_val`(pair 3개)을 다시 돌렸다. `labels.csv에 없는 이미지` 경고 없음. 전체·short·long 숫자는 11/29와 같다.
- 확인한 것 (서버 출력, gIoU %, 차이는 paired ΔgIoU %p [95% CI], *는 CI가 0 미포함이고 n≥10):

  | 유형 | n | A | B | C_val | C_val−B | B−A | C_val−A |
  |---|---|---|---|---|---|---|---|
  | function | 143 | 37.7 | 69.7 | 23.3 | −46.4 [−52.2, −40.6] * | +32.0 [24.5, 39.4] * | −14.4 [−20.7, −8.2] * |
  | part | 27 | 21.1 | 56.9 | 25.3 | −31.6 [−45.1, −19.3] * | +35.8 [17.9, 53.5] * | +4.2 [−7.0, 15.6] |
  | other | 18 | 65.3 | 44.8 | 22.3 | −22.5 [−37.6, −6.8] * | −20.4 [−41.9, 1.9] | −43.0 [−61.1, −23.1] * |
  | location | 9 | 44.3 | 69.3 | 21.2 | −48.1 [−65.7, −28.6] | +25.0 [−12.4, 63.4] | −23.1 [−55.6, 12.1] |
  | negation | 3 | 24.2 | 82.0 | 18.2 | −63.8 [−78.9, −36.7] | +57.8 [0.0, 87.8] | −6.0 [−36.7, 12.1] |

  - cIoU는 `results.csv`, `diffs.csv`에 있다. C_val−B의 cIoU 차이도 function·part에서 CI가 0을 포함하지 않는다. other에서는 −17.1 [−47.4, 1.1]로 0을 포함한다.
- 해석 (경향, astra 검토 반영):
  - C_val의 gIoU는 다섯 유형 모두 B보다 낮다. n≥10인 유형에서 C_val−B는 function −46.4, part −31.6, other −22.5%p. 세 유형 사이에서 격차 자체가 다른지는 검정하지 않았다. 절댓값 순으로는 negation·location이 더 크므로 "function에서 가장 크다"고 쓰지 않는다.
  - other는 A의 gIoU가 B보다 높은 유일한 유형이다(B−A −20.4 [−41.9, 1.9]). other 18장은 "the stronger Mario", "the man who seems to lose"처럼 비교·상태·상황 판단으로 대상을 가리키는 짧은 구이고 전부 short다. rewrite가 수식어나 대상을 바꿨는지는 18장의 원문·rewrite·GT·A/B mask를 대조해 봐야 한다: `python -m eval.visualize --split val --type other --pick random --k 18 --method A --method B --method C_val`.
  - part에서 A의 gIoU가 가장 낮다(A 21.1, C_val 25.3, B 56.9). C_val−A +4.2 [−7.0, 15.6]은 우열을 판단할 수 없다는 뜻이지 "비슷하다"는 뜻이 아니다.
  - gIoU와 cIoU의 방향이 다른 곳: other B−A(gIoU −20.4, cIoU +8.0, 둘 다 CI가 0 포함), function C_val−A(gIoU −14.4 *, cIoU +1.8 [−4.6, 6.8]).
  - location(9)·negation(3)은 값만 기술한다. bootstrap은 관측한 이미지만 다시 뽑으므로 CI가 0을 제외해도 일반화 근거가 약하다(3장이면 가능한 표본 구성이 10가지뿐).
  - 유형과 길이가 섞여 있다(other 전부 short, part 22/27 long). 별표는 개별 CI 기준이고 다중 비교 보정은 없다.
  - 라벨: 팀원3 한 명이 keyword 초안을 검토(72장 수정, other→function 44장). 보조 유형 51장도 주 유형 하나만 집계. 교차 검수 없음, 라벨링 때 결과를 봤는지는 기록 없음.
- test 전에 정할 것 (astra 제안): 주 비교는 전체 C_val−B ΔgIoU 하나. 유형 간 비교는 미리 하나만 정하고(예: function과 part의 C_val−B 차이), 그 차이 자체의 CI를 구한다. 한쪽이라도 10장 미만이면 기술값만. 나머지는 탐색 결과로 표시. test 라벨은 예측·IoU를 열기 전에 유형 정의와 우선순위를 문서로 고정하고, 두 번째 팀원이 일부를 독립 라벨링해 일치율을 기록한다.
- 팀 공유 문서: "val 결과" 절에 유형별 표와 위 해석을 추가했다(rev 41). astra(gpt-6.2-astra) 검토로 해석 문장을 고쳤다(rev 42). 처음 쓴 other 예시 "the cesspit"은 실제로 function 라벨이라 뺐다. 숫자 옮김·반올림 오류는 없었다.
- 확인 못 한 것: 라벨 교차 검수(팀원1), other 사례 그림, test.
- 남은 일: test에서 볼 유형 비교를 test 결과 전에 정한다. test 라벨은 예측·IoU를 보지 않고 매긴다.

### 2026-11-30 · claude/labels-quickref · Claude · val 유형 라벨 검사, 서버 명령 빠른 참조
- 한 일: 팀원3이 만든 val 유형 라벨(`2026.11.30.labels.csv`, 엑셀 원본 `.xlsx` 포함)을 검사했다. 파일은 로컬 `datasets/`에 있다(git 제외). [astrago/README.md](astrago/README.md) 맨 앞에 워크로드 생성 값, 실행 명령어, 접속 후 명령, 자주 쓰는 실행을 모은 "0. 빠른 참조"를 넣었다.
- 확인한 것 (라벨 파일만, 로컬):
  - 200행, `image_id` 중복 없음, 확장자 없음. 열은 `image_id, query, is_sentence, auto_type, query_type, note`. 줄 끝 쉼표 때문에 이름 없는 빈 열이 하나 더 있지만 `eval.evaluate`는 `image_id`·`query_type`만 읽으므로 영향 없다. `eval.label_queries`를 다시 돌리면 `query_type`·`note`는 보존되고 빈 열은 사라진다.
  - `query_type`은 모두 허용 값. 분포: function 143, part 27, other 18, location 9, negation 3.
  - 유형 × 길이(short/long): function 55/88, part 5/22, other 18/0, location 7/2, negation 2/1.
  - keyword 자동 라벨에서 72행을 사람이 고쳤다. 가장 많은 것은 other → function 44행. 51행은 `note`에 보조 유형(`type_2=`)이 있다.
- 확인 못 한 것: 라벨의 `image_id`가 서버 val 200장과 맞는지(로컬에 데이터·결과 없음), 유형별 gIoU·cIoU. 서버에서 `outputs/val/labels.csv`로 올리고 `eval.evaluate`를 돌렸을 때 `labels.csv에 없는 이미지` 경고가 없으면 맞는 것이다.
- 해석할 때 주의:
  - function이 72%라 function 결과는 전체와 거의 같다. location(9)·negation(3)은 CI가 너무 넓어 유형 간 차이를 주장하기 어렵다. 사례 분석으로만 쓰거나 작은 유형을 묶는 것을 고려한다.
  - other는 전부 short라 길이 subset과 겹친다.
  - 이 기준을 test 라벨에도 그대로 쓴다. test 라벨은 예측과 IoU를 보지 않고 매긴다.
- 남은 일: 서버에서 val 유형별 평가. test 라벨링.

### 2026-11-29 · claude/handoff-1129 · Claude · 서버 val 실행 결과와 현재 상태 (오늘 전체 정리)
- 한 일 (서버, 사람이 실행):
  - Astrago 서버 구축: `gpu_check` 전부 OK, `first_setup` 완료(데이터 val·test, pytest, daam·hook venv). SAM 3 gated model 허용 받음.
  - val 200장 전 과정: rewrite(Qwen2.5-VL-7B, prompt v1) → SAM 3 A·B → DAAM C → `sweep_threshold`로 0.35 선택 → `rethreshold --from-val`로 `C_val` → 평가. 중간에 SAM 3 dtype 오류와 큰 이미지 OOM을 고쳤다(위 claude/sam3-autocast, claude/sam3-memory). 실패분만 다시 채워 failed 0.
  - `diffusion.oracle_threshold`로 C oracle·pointing 분석. 중앙·무작위 픽셀 기준선은 서버에서 따로 계산.
  - main `75a7b82`(astra-fixes merge 후)로 val을 다시 평가해 숫자가 그대로인 것 확인. 결과 표는 `outputs/val/results_1129/`에 복사해 두었다.
- 확인한 것 (서버 출력, val 200장, 누락 0, 괄호는 bootstrap 95% CI):
  - gIoU / cIoU: A 38.0 [32.8, 43.8] / 19.4 [13.9, 27.4], B 65.9 [60.8, 70.8] / 55.1 [46.0, 65.3], C_val(threshold 0.35) 23.3 [20.3, 26.4] / 20.2 [15.7, 25.5].
  - paired 차이 gIoU / cIoU: B−A +27.9 [20.5, 34.9] / +35.7 [23.2, 48.1], C_val−B −42.6 [−47.4, −37.5] / −34.9 [−45.6, −24.8], C_val−A −14.7 [−20.2, −9.5] / +0.9 [−6.1, 5.7](CI가 0 포함).
  - query 길이별 gIoU: short(n=87) A 45.9, B 62.7, C_val 18.5 / long(n=113) A 31.9, B 68.3, C_val 27.0. long에서 C_val−A −4.9 [−10.9, 0.6]는 CI가 0 포함.
  - GT 면적 비율 3분위 IoU(small/mid/large): A 26.9/42.8/44.4, B 63.2/63.4/71.1. 빈 GT 4장(small에 포함), union=0 사례 0.
  - B·C·C_val의 rewrites digest 일치(val 앞자리 `4ba3488cfdab`).
  - C threshold sweep: 0.35 → 23.3, 0.40 → 23.2, Otsu 22.8(곡선이 완만).
  - C oracle(이미지별로 후보 20개 중 최적 threshold): gIoU 33.2(상한), 이때 cIoU 28.5. pointing(heatmap 최댓값이 GT 안, 빈 GT 제외 n=196) 39.3%, 중앙 픽셀 19.4%, 무작위 픽셀 13.6%.
  - 서버를 끄기 전에 A·B·C·C_val mask와 heatmaps/C가 각각 200장, `rewrites.json`, `results/`가 `/data/reasonseg` 아래에 있는 것을 확인하고 워크로드를 껐다.
- 확인 못 한 것: test split 전체, 유형 라벨(`labels.csv`), hook backend ablation, GPU에서 새 `_words.jsonl` 생성. 위치 실패와 범위 실패 중 어느 쪽이 C의 IoU를 더 깎는지는 pointing만으로 판단할 수 없다.
- 팀 공유 문서: Claude Docs "ReasonSeg 팀 프로젝트 진행 공유 (11/29)"에 위 결과와 해석, 서버 사용법, 다음 할 일을 정리했다. astra(gpt-6.2-astra) 검수를 반영했다. 문서는 작성자만 볼 수 있어 공유는 사람이 한다.
- 남은 일 (test 전):
  - 모두: 비교 대상(A·B·C_val), 핵심 비교(C_val − B), 주 지표(gIoU), 볼 subset을 test 결과를 보기 전에 정한다. test에 쓸 commit을 고정하고 서버에서 `git rev-parse HEAD`를 기록한다.
  - 팀원3: `python -m eval.label_queries --split val`로 유형 라벨 기준을 정한다. test 라벨은 예측과 IoU를 보지 않고 매긴다. long−short 차이를 주장하려면 subset 차이 자체의 CI를 계산한다.
  - 팀원2: peak가 대상 밖인 사례를 phrase별로 묶어 실패 유형을 본다. GPU ablation은 가설 하나만 한다.
  - 팀원1: test rewrite를 한 번에 끝내고 고정한 뒤 A·B를 돌린다. 다시 돌린 이미지는 ID를 기록한다.
  - 서버를 다시 켜면 tmux 세션을 새로 만들고, 팀원2 창에서는 `use_env daam`을 먼저 실행한다.

### 2026-11-29 · codex/astra-fixes · Codex 작성, Claude 리뷰 · astra 점검에서 나온 코드 문제 5건
- 한 일: (1) `eval.evaluate`·`eval.visualize`가 rewrites를 쓰는 방법(B, C*, backend daam/hook 등)의 `rewrites_digest`가 없으면 에러를 내고, 현재 split의 `rewrites.json` digest와도 대조한다. `--allow-digest-mismatch`는 지웠다(AGENTS.md 규칙 1). (2) `eval.pairs`에 없는 방법이 있으면 경고하고, README의 test 평가 예시를 A·B·C_val과 3 pair로 고쳤다. (3) rewrite resume이 `dtype`·`max_pixels`·`max_new_tokens`·`model_revision`을 대조한다. 예전 meta에 없는 키는 경고 한 줄 후 비교를 생략한다. (4) DAAM·hook의 단어별 성공·실패를 `heatmaps/<방법>/_words.jsonl`에 남긴다(새로 추론한 이미지만). (5) official SAM 3가 `sam3.mask_threshold`를 `masks_logits`(sigmoid 확률)에 적용한다. 0.5에서는 이전과 같다.
- Claude 리뷰: digest는 기록(rewrite/sam3_seg/diffusion run, rethreshold가 C의 값을 복사)과 eval 재계산이 같은 `rewrites_digest()`를 쓰므로 서버 val의 B·C·C_val은 그대로 통과한다. A는 digest를 기록하지 않고 대상에서도 빠진다. 기존 meta의 `max_new_tokens`는 config 값(24)이 그대로 기록돼 있어 새 기본값과 같다. Ctrl+C로 멈춘 이미지가 `_words.jsonl`에 성공처럼 남던 점을 고쳤다(`BaseException`).
- 확인한 것: pytest 105 passed, 1 skipped. mock으로 예전 meta 결과를 `--force` 없이 resume·평가하고 rewrites·mask·heatmap 바이트와 수정 시간이 그대로인 것.
- 확인 못 한 것: 서버 val 결과로 실제 `eval.evaluate` 재실행, GPU에서 `_words.jsonl` 생성. gpt-6.1-sol 리뷰는 사용 한도로 못 함.
- 남은 일: `--overwrite`로 다시 돌리면 `_words.jsonl`에 같은 이미지가 중복으로 쌓인다(append). 읽을 때 image_id별 마지막 줄을 쓴다.

### 2026-11-29 · codex/plot-font · Codex 작성, Claude 리뷰 · 그래프 한글 폰트 fallback
- 한 일: `eval/plot_font.py`가 실제 한글 glyph가 있는 폰트를 찾고(cache), 없으면 그림 속 글자만 영어로 바꾼다(`plots.py` subset 라벨, `visualize.py`의 "(no mask)"). 콘솔 출력은 한국어 그대로.
- 확인한 것: pytest 61 passed, 1 skipped. 한글 폰트가 없을 때 Glyph UserWarning이 나지 않는 테스트.
- 확인 못 한 것: Astrago 서버에서 실제 그림.
- 남은 일: 한글 라벨을 서버 그림에서도 쓰려면 이미지에 `fonts-noto-cjk` 등을 넣어야 함(재빌드 필요, 사람이 결정).

### 2026-11-29 · codex/c-oracle · Codex 작성, Claude 리뷰 · C oracle 분석
- 한 일: `python -m diffusion.oracle_threshold --split val`. 저장된 heatmap으로 global threshold(val `c_threshold.json`) 대비 이미지별 oracle threshold의 gIoU/cIoU 상한, pointing accuracy(최댓값 픽셀이 GT 안인지, 빈 GT 제외), best threshold 분포를 `results/c_oracle_per_image.csv`, `c_oracle_summary.json`에 저장. `masks/`에는 쓰지 않고 JSON에 oracle 표시.
- 확인한 것: pytest 65 passed, 1 skipped. 리뷰에서 동점 규칙, 빈 GT·누락 처리, provenance 대조를 확인.
- 확인 못 한 것: 서버 val 200장 실제 수치.
- 남은 일: 서버에서 실행해 C가 "위치를 못 찾는지"와 "범위를 못 맞추는지" 판단.

### 2026-11-29 · codex/visualize-available · Codex · 정성 분석 후보의 mask 확인
- 한 일: `eval.visualize`의 모든 선택 방식에서 표시할 방법과 비교에 필요한 방법의 mask가 모두 있는 이미지만 후보로 삼는다. 제외 수와 후보 수를 출력하고, 후보가 없으면 경로·split·method 확인 경고를 출력하며 그림을 만들지 않는다. mask 누락 제목을 `(mask 없음)`으로 명확히 했다. heatmap과 noun phrase 누락은 후보 조건에 넣지 않았다.
- 확인한 것: 부분 mask 데이터의 random/worst/best, 후보 0장, 비교 방법 mask 조건, heatmap·noun phrase 누락 경고를 테스트했다. `python -m pytest -q -p no:cacheprovider` 통과. `git diff --check` 통과.
- 확인 못 한 것: 서버의 실제 `outputs_smoke` 시각화와 GPU 실행.
- 남은 일: Claude가 working tree 변경을 리뷰하고 commit한다. 요청에 따라 Codex는 commit하지 않았다.

### 2026-11-29 · claude/sam3-memory · Claude · SAM 3 큰 이미지 GPU 메모리 부족
- 한 일: 서버 val 실행에서 A 6장, B 2장이 `NVML_SUCCESS == r INTERNAL ASSERT FAILED (CUDACachingAllocator.cpp)`로 실패했다. MIG에서 CUDA 메모리가 모자랄 때 나는 에러다. 원인은 processor의 `confidence_threshold=0.0` 때문에 query 약 200개를 전부 원본 해상도(float)로 upsample한 것이다. `_forward_grounding`을 바꿔 `select_mask()`가 실제로 쓰는 후보(score >= threshold + 최고점 1개)만 upsample한다. 최종 mask는 이전과 같다(test로 확인). bool mask를 float로 바꾸지 않게 `_to_numpy`도 고쳤다.
- 확인한 것: Mac pytest 51 passed, 1 skipped. 후보를 줄여도 이전(score > 0 후보 전부)과 select_mask 결과가 같은 것(threshold 0.5·0, union/top1 × fallback top1/empty, 빈 입력, 0점, 경계, 동점). override한 `_forward_grounding`은 Dockerfile의 고정 commit `31cb7e6`의 `sam3_image_processor.py`와 대조했다(main과 파일이 같음).
- Codex 리뷰(read-only): threshold 0에서 0점 후보가 들어가는 차이를 지적 → `probs > 0` 조건을 넣어 이전과 같게 고쳤다.
- 확인 못 한 것: 서버 GPU에서 실패한 8장 재실행. 원인이 OOM이라는 진단은 서버에서 실패 이미지가 새 코드로 성공하는지로 확인해야 한다(Codex 리뷰 지적: NVML assert만으로는 확정 못 함).
- 남은 일: 서버에서 새 코드로 이미 성공한 이미지 일부를 다른 폴더(`--method-name A_check`)에 다시 만들어 기존 mask와 픽셀 단위로 같은지 확인한 뒤, `--overwrite` 없이 A·B를 다시 실행해 실패한 이미지만 채운다. 후보가 많은 큰 이미지에서는 여전히 메모리가 클 수 있다(후보별 upsample 후 바로 union하면 줄일 수 있음, 아직 안 함).

### 2026-11-29 · claude/sam3-autocast · Claude · SAM 3 official backend dtype 오류
- 한 일: 서버 smoke_member1에서 SAM 3 A·B가 5장 모두 `RuntimeError: mat1 and mat2 must have the same dtype, but got BFloat16 and Float`로 실패했다(`set_image` → ViT `fc2`). official backend의 `set_image`/`set_text_prompt`를 공식 예제처럼 `torch.autocast("cuda", dtype=bfloat16)` 안에서 돌리도록 고쳤다. dtype은 `sam3.dtype`(기본 bfloat16)으로 바꿀 수 있고, official backend일 때 `_run.json` settings에 기록된다(A·B 같은 값).
- 확인한 것: Mac에서 pytest 49 passed, 1 skipped. CPU에서는 autocast 없이 도는 것, 잘못된 dtype이면 에러 나는 것.
- 확인 못 한 것: 서버 GPU에서 smoke_member1 재실행.
- 남은 일: 서버에서 `bash scripts/smoke_member1.sh` 다시 돌려 A·B mask 5장이 나오는지 확인. `configs/default.yaml`에 `sam3.dtype` 키를 추가했다(공통 폴더).

### 2026-11-28 · codex/threshold-sweep · Codex · 방법 C의 val threshold 선택

- `diffusion.sweep_threshold`가 val heatmap을 한 번씩 읽고 gIoU·cIoU(%)를 비교해 CSV, 곡선 PNG, 선택값과 출처를 담은 `c_threshold.json`을 저장한다. 기본 후보는 0.05 간격의 숫자 19개와 Otsu다. 숫자와 Otsu의 점수가 모두 같으면 숫자를 우선한다.
- `c_threshold.json`에 val의 backend, model_id, prompt_version, query_index, threshold를 제외한 settings를 저장한다. `--from-val`은 현재 split의 `masks/C/_run.json`과 이 항목들을 대조해 일치하면 `masks/C_val/`에 선택값을 적용한다. `val_rewrites_digest`는 val 입력의 출처로만 보관하고, C_val의 `rewrites_digest`에는 현재 split의 digest를 기록한다. README 팀원2 절에 이 기준을 반영했다.
- `rethreshold --force`는 기존 출력 폴더의 설정 불일치를 허용한다. 기존 mask까지 다시 만들 때는 `--overwrite`를 함께 쓴다. sweep은 누락된 heatmap이 있을 때만 누락 장수를 출력한다.
- toy 테스트에서 val과 test의 noun phrase와 기존 threshold가 달라도 선택값이 적용되고, backend, model_id, prompt_version, query_index, timesteps 중 하나라도 다르면 중단되는 것을 확인했다. 출력 설정이 다를 때 resume 거부 및 `--force --overwrite` 재실행, heatmap 누락 유무에 따른 출력도 확인했다.
- `python -m pytest -p no:cacheprovider` 전체 48개 통과. diffusers 미설치로 attention hook 테스트 모듈 1개를 건너뛰었다. 실제 ReasonSeg와 GPU backend 검증은 남아 있다. 변경은 작업 트리에 있다.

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
