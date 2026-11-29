# HANDOFF

에이전트(Claude, Codex)와 사람이 작업을 넘겨줄 때 쓰는 메모. 규칙은 [AGENTS.md](AGENTS.md)의 "여러 에이전트가 같이 일할 때"를 본다.
새 항목은 위에 추가한다. 끝난 작업은 "진행 중"에서 지우고 "기록"으로 옮긴다.

## 진행 중

| branch | 누가 | 고치는 폴더 | 할 일 | 시작 |
|---|---|---|---|---|

## 기록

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
