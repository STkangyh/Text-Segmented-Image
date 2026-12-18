# Training-free Reasoning Segmentation 비교 (ReasonSeg)

ReasonSeg benchmark에서 추가 학습 없이(training-free) 세 가지 text-conditioned segmentation 방법을 비교한다.

| 방법 | 파이프라인 | 출력 |
|---|---|---|
| **A** SAM 3 단독 | 원본 query → SAM 3 text prompt → mask | `masks/A/` |
| **B** MLLM + SAM 3 | Qwen2.5-VL-7B가 query → noun phrase → SAM 3 → mask | `masks/B/` |
| **C** MLLM + Diffusion | **같은** noun phrase → SD 1.5 cross-attention map (DAAM) → threshold → mask | `masks/C/` |

핵심은 **B vs C 통제 비교**다. 둘의 차이가 segmenter(SAM 3 vs diffusion attention)뿐이 되도록
MLLM 출력은 **한 번만** 생성해 `rewrites.json`에 캐시하고, B와 C는 반드시 그 파일을 읽는다.
각 방법은 `masks/<방법>/_run.json`에 rewrites digest(sha256)를 기록하고, `eval`은 B와 C의 digest가
다르면 에러를 낸다.

평가: gIoU, cIoU (LISA 프로토콜) + query 유형별(위치 / 용도·상식 / 부정문 / 부분 / 기타) 집계 + bootstrap 95% CI + 방법 간 paired bootstrap 차이.

---

## 폴더 구조

```
configs/default.yaml      공통 config (경로, 모델, threshold, bootstrap 등)
common/                   config 로더, mask 저장 규칙, 이미지 단위 resume 루프, _run.json
data/                     ReasonSeg 로더, toy dataset 생성기, 데이터 확인 스크립트
rewrite/                  [팀원1] query → noun phrase (Qwen2.5-VL) → rewrites.json
sam3_seg/                 [팀원1] SAM 3 text prompt → masks/A, masks/B
diffusion/                [팀원2] DAAM / 직접 hook cross-attention → masks/C (+ heatmaps/C), notebooks/ (test 진단·hook 탐색)
eval/                     [팀원3] labels.csv, gIoU·cIoU, 유형별 집계, bootstrap CI, 그래프
requirements.txt          공통 + eval (CPU)
requirements/             역할별 GPU 환경 (버전 고정)
notebooks/                Colab notebook (팀원1)
astrago/                  Astrago GPU 서버용 Docker 이미지, GPU 점검, 데이터 받기, venv, tmux 실행 안내
scripts/                  reproduce_eval.py (채점자용 원클릭 재현·검증, OS 무관) 및 smoke_member*.sh
tests/                    pytest (가짜 mask로 metric 검증, mock backend로 전체 파이프라인 검증)
```

> `sam3/`가 아니라 `sam3_seg/`인 이유: SAM 3 공식 패키지 이름이 `sam3`이고 `pip install -e`로 설치된다.
> repo 루트에 `sam3/` 폴더가 있으면 Python이 그 폴더를 먼저 import해서 공식 패키지가 가려진다.

모든 명령은 **repo 루트에서** `python -m <폴더>.<파일>` 형태로 실행한다.

## 팀원 간 인터페이스 (파일이 전부)

모든 산출물은 `{output_root}/{split}/` 아래에 쌓인다 (기본 `outputs/val/`).

| 파일 | 만드는 사람 | 읽는 사람 | 형식 |
|---|---|---|---|
| `rewrites.json` | 팀원1 | 팀원1(B), 팀원2(C) | `{"meta": {...}, "items": {"<이미지ID>": {"query", "noun_phrase", "raw_output"}}}` |
| `masks/A/<이미지ID>.png` | 팀원1 | 팀원3 | 8-bit grayscale, 원본과 같은 H×W, **255 = 물체, 0 = 배경** |
| `masks/B/<이미지ID>.png` | 팀원1 | 팀원3 | 위와 동일 |
| `masks/C/<이미지ID>.png` | 팀원2 | 팀원3 | 위와 동일 |
| `heatmaps/C/<이미지ID>.png` | 팀원2 | 팀원2·3 | 정규화된 attention heatmap (0~255). GPU 없이 threshold 재조정용 |
| `masks/<방법>/_run.json` | 각 방법 | eval | backend, model, rewrites digest, 패키지 버전 |
| `labels.csv` | 팀원3 | eval | `image_id, query, is_sentence, auto_type, query_type, note` |
| `results/results.csv` 등 | 팀원3 | 모두 | 아래 "팀원3" 참고 |

- **이미지ID** = ReasonSeg 이미지 파일명에서 확장자를 뺀 것.
- **query** = 이미지의 `text` 리스트 중 `data.query_index`번째 (기본 0, LISA val/test 평가와 동일).
- 모든 실행은 **이미지 단위 저장 + 재실행 시 skip**이다. 세션이 끊기면 같은 명령을 다시 실행하면 된다.
  설정을 바꿔서 다시 만들려면 `--overwrite --force` (기존 `_run.json`과 핵심 설정이 다르면 섞이지 않게 에러가 난다).
- 다른 사람 결과를 받으면 `python -m eval.check_masks --method B` 로 형식부터 확인한다.

## 공통 준비

```bash
pip install -r requirements.txt
python -m pytest            # GPU 없이 1분 안에 끝남 (가짜 mask + mock backend)
```

**데이터**: [LISA GitHub](https://github.com/dvlab-research/LISA) README가 가리키는
[ReasonSeg Google Drive 폴더](https://drive.google.com/drive/folders/125mewyg5Ao6tZ3ZdJ-1-E3n04LGVELqy)에서
`val.zip`(264MB, 200장)과 `test.zip`(1.12GB, 779장)을 받는다. 팀 Drive에 한 번만 올려 두고 같이 쓴다.
zip 안의 폴더 구조와 관계없이 아래 명령이 `datasets/ReasonSeg/{val,test}/`(`*.jpg` + 같은 이름의 `*.json`)로 풀어 준다.
경로가 다르면 `--set paths.data_root=/path/to/ReasonSeg`.

```bash
python -m data.prepare_reasonseg --zips ~/Downloads/val.zip ~/Downloads/test.zip --out datasets/ReasonSeg
python -m data.check_data --split val      # 이미지 수, query 예시, mask 면적 통계
```

데이터 없이 코드를 확인하려면 toy dataset을 쓴다:

```bash
python -m data.make_toy_dataset --out datasets/toy --n 6
# 이후 모든 명령에 --set paths.data_root=datasets/toy --output-root outputs_toy
```

---

## 팀원1 — rewrite + SAM 3 (대용량 GPU)

환경: `requirements/member1-rewrite-sam3.txt` 상단 주석대로 (Python 3.12, torch 2.10 cu128, SAM 3 공식 repo, HF 로그인).
`facebook/sam3`는 gated model이므로 **HF에서 접근 승인을 먼저** 받는다.

**Colab에서 할 때**: [notebooks/member1_colab.ipynb](notebooks/member1_colab.ipynb)를 위에서부터 실행한다.
Drive 연결, 설치, 데이터 준비, 5장 smoke test(그림으로 확인), `rewrites.json`, A·B mask, 넘기기 전 확인까지 들어 있다.
코드는 notebook이 GitHub([STkangyh/Text-Segmented-Image](https://github.com/STkangyh/Text-Segmented-Image))에서 clone한다.
**Astrago 서버에서 할 때**: [astrago/README.md](astrago/README.md). MIG 3g.40gb면 bf16 그대로 돌아가고, 데이터는 서버에서 직접 받는다.

Colab GPU는 L4/A100을 권장한다. T4(16GB)에서는 Qwen2.5-VL-7B가 bf16으로 올라가지 않아서 notebook이 자동으로
`rewrite.quantization=4bit`, `rewrite.dtype=float16`으로 바꾼다. 이 설정은 `rewrites.json` meta에 기록되고,
설정이 섞이면 이어서 실행할 때 멈춘다. val과 test는 같은 설정으로 만든다.

```bash
# 0) 5장 smoke test (실제 모델) — 처음 한 번
bash scripts/smoke_member1.sh

# 1) rewrites.json 생성 (B, C 공통 입력)  ── 가장 먼저 끝내서 팀원2에게 공유
python -m rewrite.run --split val

# 2) A: 원본 query → SAM 3
python -m sam3_seg.run --method A --split val
# 3) B: rewrites.json의 noun phrase → SAM 3
python -m sam3_seg.run --method B --split val
```

- prompt는 `rewrite/prompts.py`에 버전(`v1`, ...)으로 관리한다. prompt를 바꾸면 버전을 올리고 rewrites.json을 새로 만든다.
- SAM 3은 한 concept에 여러 instance mask를 낸다. 기본은 `score >= 0.5`인 instance의 **union**,
  하나도 없으면 최고점 1개(`empty_fallback: top1`). A와 B는 반드시 같은 설정을 쓴다.
- `sam3.backend: hf` 로 바꾸면 공식 repo 대신 `transformers.Sam3Model`을 쓴다 (설치가 더 간단).

## 팀원2 — diffusion (Colab 또는 팀원1 GPU)

입력: 팀원1이 공유한 `rewrites.json`을 `outputs/<split>/rewrites.json`에 둔다 (Drive 공유 권장).
Astrago 서버에서는 `bash astrago/setup_venv.sh daam` (또는 `hook`) 후 `use_env daam` ([astrago/README.md](astrago/README.md)).

**환경 두 가지** (DAAM이 오래된 diffusers에 묶여 있어서):

| backend | requirements | Python | 비고 |
|---|---|---|---|
| `daam` (기본) | `member2-diffusion-daam.txt` | 3.10 / 3.11 | DAAM 0.2.0 + diffusers 0.21.2 + transformers 4.30.2 고정. Colab(3.12)에서는 tokenizers 빌드가 실패할 수 있음 |
| `hook` (대안) | `member2-diffusion-hook.txt` | 3.12 OK | DAAM 없이 UNet cross-attention processor를 직접 교체. 최신 diffusers 사용 |

```bash
python -m diffusion.check_env                          # 버전 확인 + daam import 테스트
bash scripts/smoke_member2.sh daam                     # 5장 smoke test (안 되면: hook)
python -m diffusion.run --split val                    # backend=daam
python -m diffusion.run --split val --set diffusion.backend=hook
```

Colab 예시 (세션 끊김 대비: 출력은 Drive에, 같은 셀 재실행하면 이어서 진행):

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/<팀폴더>/repo
!pip -q install -r requirements/member2-diffusion-hook.txt
!python -m diffusion.run --split val --set diffusion.backend=hook \
    --output-root /content/drive/MyDrive/<팀폴더>/outputs
```

- 두 backend 모두 이미지를 512×512로 resize → heatmap → 원본 크기로 되돌린 뒤 threshold.
  - `daam`: `StableDiffusionImg2ImgPipeline`(strength 0.5)을 `daam.trace`로 감싸 word heatmap을 얻는다.
  - `hook`: 실제 이미지를 VAE encode → timestep {100,200,300}에서 noise 추가 → UNet 1회 forward하며
    16×16·32×32 cross-attention을 평균. 생성 과정이 없어서 빠르고 결정적이다.
- noun phrase의 content word(불용어 제외)별 heatmap을 평균(`aggregate_words`)한다.
  새로 추론한 이미지의 요청·성공·실패 단어와 에러 요약은 `heatmaps/<방법>/_words.jsonl`에 기록한다.
  resume으로 건너뛴 기존 이미지는 재추론하지 않으므로 단어 로그가 없을 수 있다.
- threshold 기본값은 Otsu. heatmap이 `heatmaps/C/`에 저장되므로 GPU 없이 다시 자를 수 있다:
  `python -m diffusion.rethreshold --threshold 0.4 --method-name C_t040`
  (**threshold는 val에서 고르고 test에 그대로 적용**할 것 — test에서 고르면 leakage.)
- val에서 고른 threshold를 test에 적용할 때는 두 split의 `masks/C/_run.json`에서 backend, model_id, prompt_version, query_index와 threshold를 제외한 모든 settings가 일치해야 한다.
  `c_threshold.json`의 `val_rewrites_digest`는 val 입력의 출처 기록이다. split마다 이미지 ID와 noun phrase가 달라지므로 digest는 split 간 대조에서 제외한다.
  1. `python -m diffusion.sweep_threshold --split val` (기본 gIoU, 결과는 `val/results/`)
  2. `python -m diffusion.rethreshold --split test --from-val`
  3. `python -m eval.evaluate --split test --method A --method B --method C_val --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'`
- heatmap과 threshold 중 어디서 성능이 제한되는지 분석: `python -m diffusion.oracle_threshold --split val`
  (GPU 불필요). global과 이미지별 oracle의 gIoU/cIoU, pointing accuracy, best threshold 분포를
  `results/c_oracle_per_image.csv`, `results/c_oracle_summary.json`에 저장하며 `masks/`에는 쓰지 않는다.
  global은 현재 split의 `c_threshold.json`(없으면 val 결과)을 사용하고, 둘 다 없으면 `--threshold 0.35`를 쓴다.
  **oracle은 GT로 이미지별 threshold를 고른 grid 내 상한이며 방법 성능으로 보고하지 않는다.**
  pointing은 빈 GT를 제외하고 ignore 최댓값은 실패로 따로 센다. test 분석을 threshold 선택에 쓰면 leakage다.
- 어떤 backend를 썼는지는 `masks/C/_run.json`에 기록된다. 보고서에 명시할 것.

## 팀원3 — 평가 (GPU 불필요)

```bash
pip install -r requirements.txt

# 1) query 유형 라벨 초안 생성 (keyword 규칙) → query_type 열을 직접 검수·수정
python -m eval.label_queries --split val
#    이미 labels.csv가 있으면 사람이 고친 query_type은 보존하고 새 이미지만 추가한다.

# 2) 각 방법 mask 형식 확인
python -m eval.check_masks --method A --method B --method C --split val

# 3) 평가
python -m eval.evaluate --split val
# test: val에서 고른 threshold의 C_val을 A·B와 비교
python -m eval.evaluate --split test --method A --method B --method C_val \
    --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'
```

출력 (`outputs/<split>/results/`):

- `results.csv` — method × subset(all, 유형별, short/long query) 의 n, gIoU, cIoU, 각 95% CI (단위 %)
- `diffs.csv` — 방법 쌍별 paired bootstrap 차이와 CI (`eval.pairs`, 기본 B−A, C−B, C−A)
- `per_image.csv` — 이미지별 intersection / union / IoU (정성 분석용 사례 고르기)
- `figures/giou_by_type.png`, `figures/ciou_by_type.png`
- 터미널에 결과 표 출력

query 유형 (`query_type` 값):

| 코드 | 의미 | 예 |
|---|---|---|
| `location` | 위치 | "the cup on the left of the laptop" |
| `function` | 용도·상식 | "something used to cut paper" |
| `negation` | 부정문 | "the person not wearing a hat" |
| `part` | 부분 | "the part of the car that ..." |
| `other` | 기타 | |

한 query에 여러 유형이 걸리면 `negation > part > location > function > other` 순으로 하나만 붙인다 (자동 초안 기준. 검수 시 이 규칙을 유지할 것).

### 평가 정의 (LISA와 동일)

- GT mask: polygon 중 label에 `ignore`가 들어간 영역은 **채점에서 제외**, `flag`는 무시.
- 이미지별 IoU = I / U (union이 0이면 1). **gIoU** = 이미지별 IoU의 평균, **cIoU** = ΣI / ΣU.
- 예측 파일이 없으면 빈 mask로 채점하고 결과에 `missing` 수를 표시한다 (`eval.missing_pred`).
- bootstrap: 이미지를 복원추출(기본 1000회) → percentile CI. 방법 간 차이는 같은 resample index를 써서(paired) 계산.
- `diffs.csv`의 `*_sig`(CI가 0을 포함하지 않음)는 n ≥ 10인 subset에만 표시한다. 부정문처럼 작은 유형은 수치만 보고 해석에 주의.

## 재현 방법 (제출용)

보고서의 숫자를 처음부터 다시 만드는 순서를 적는다. Docker image는 따로 제출하지 않는다. image는 [astrago/Dockerfile](astrago/Dockerfile)로 다시 만들 수 있다. 모델 weight는 image에 들어 있지 않아서 실행할 때 Hugging Face에서 받는다.

### 실제로 쓴 환경

아래 값은 각 실행의 `_run.json`과 `rewrites.json` meta에 기록된 값이다.

| 항목 | rewrite, A, B | C (DAAM) | 평가 |
|---|---|---|---|
| 실행 위치 | Astrago 서버, A100 MIG `3g.40gb` | 같은 서버 | 로컬 Mac (GPU 없음) |
| image / 환경 | `0hoooni/tsi-gpu:0.1` (digest `sha256:ce2050909141…`) | 같은 image 안의 `daam` venv (`bash astrago/setup_venv.sh daam`) | `requirements.txt` |
| Python | 3.12.3 | 3.10.22 | |
| torch | 2.10.0+cu128 | 2.1.2+cu121 | |
| transformers | 5.9.0 | 4.30.2 | |
| 그 밖의 패키지 | sam3 0.1.0 | diffusers 0.21.2, daam 0.2.0 | |

- SAM 3 공식 repo는 Dockerfile에서 commit `31cb7e624e4fe95301b1be1d4e809111593d2e45`로 고정했다. 실행 image(`0hoooni/tsi-gpu:0.1`) 내부 `/opt/tsi/SAM3_REF`와 Docker Hub 빌드 기록 모두에서 이 commit이 그대로 기록되어 있음을 직접 확인했다.
- SAM 3 checkpoint(`facebook/sam3`)와 SD 1.5 checkpoint의 Hugging Face revision은 기록하지 않았다. Qwen만 revision을 기록했다.

### 모델과 설정

| 단계 | 모델 | 설정 |
|---|---|---|
| rewrite (B, C 공통) | `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` | prompt `v1`, bfloat16, 양자화 없음, greedy, `max_new_tokens` 24, `max_pixels` 1003520 |
| A, B | SAM 3 (official backend) | bfloat16, `score >= 0.5`인 instance의 union, 하나도 없으면 최고점 1개 |
| C | `stable-diffusion-v1-5/stable-diffusion-v1-5` + DAAM | img2img strength 0.5, 50 steps, guidance 7.5, seed 0, float16, 512×512, 단어별 heatmap 평균 |
| C_val | C의 heatmap을 다시 자름 | threshold 0.35 (val 200장에서 gIoU 기준으로 고름, `c_threshold.json`) |

query는 이미지마다 첫 번째(`query_index` 0)를 쓴다. bootstrap은 1000회, seed 0이다.

### 채점자용 빠른 실행 (GPU 불필요, macOS·Linux·Windows 공통)

아래 명령은 `requirements.txt`만 설치하면 OS와 무관하게 실행된다.

```bash
pip install -r requirements.txt

# 1) 데이터 없이 코드·전체 파이프라인 검증 (pytest + toy/mock 5장)
python scripts/reproduce_eval.py --smoke

# 2) 제출 산출물로 보고서 test 표·진단 수치 일괄 재현 (val 포함 시 --split all)
python scripts/reproduce_eval.py --split test
```

- 대용량 산출물(`masks/`, `heatmaps/`)은 제출 패키지 또는 함께 제출한 Google Drive 링크에서 받아 `outputs/<split>/`에 두면 `check_masks` → `evaluate` → `subset_diff` → `oracle_threshold`(heatmap 존재 시)를 한 번에 실행한다.
- 필수 파일이 빠진 경우 스크립트가 누락 경로 목록을 안내한다.

### 실행 순서

Hugging Face에서 `facebook/sam3` 접근 승인을 먼저 받고 `huggingface-cli login`을 한다. 명령은 모두 repo 루트에서 실행한다.

```bash
# 0) 데이터
python -m data.prepare_reasonseg --zips val.zip test.zip --out datasets/ReasonSeg

# 1) rewrite (GPU, 기본 환경)
python -m rewrite.run --split val
python -m rewrite.run --split test

# 2) A, B (GPU, 기본 환경)
python -m sam3_seg.run --method A --split val
python -m sam3_seg.run --method B --split val
python -m sam3_seg.run --method A --split test
python -m sam3_seg.run --method B --split test

# 3) C (GPU, daam venv)
python -m diffusion.run --split val
python -m diffusion.run --split test

# 4) threshold는 val에서만 고르고 test에는 그대로 쓴다 (GPU 불필요)
python -m diffusion.sweep_threshold --split val
python -m diffusion.rethreshold --split val --from-val
python -m diffusion.rethreshold --split test --from-val

# 5) 평가 (GPU 불필요)
python -m eval.check_masks --split test --method A --method B --method C --method C_val
python -m eval.evaluate --split test --method A --method B --method C_val \
    --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'
python -m eval.subset_diff --split test
```

val도 4)까지 만든 뒤 5)의 `--split test`를 `--split val`로 바꿔 평가한다. test에서 무엇을 미리 정했는지는 [TEST_PLAN.md](TEST_PLAN.md)에 있다.

### GPU 없이 숫자만 확인하기

제출한 파일을 아래 위치에 두면 1)~4)를 건너뛰고 5)만 돌려 보고서의 표를 다시 만들 수 있다. 정답 mask는 0)으로 만든 `datasets/ReasonSeg`에서 읽으므로 0)은 먼저 해야 한다.

```text
outputs/<split>/labels.csv
outputs/<split>/rewrites.json
outputs/<split>/masks/{A,B,C,C_val}/
outputs/<split>/heatmaps/C/
outputs/val/results/c_threshold.json
```

`rewrite.run`은 이미 있는 `rewrites.json`을 이어서 쓰므로, 이 파일을 두면 Qwen을 다시 돌리지 않는다. heatmap까지 두면 `python -m diffusion.rethreshold --split test --from-val`로 C_val mask를 다시 만들 수 있고 `python -m diffusion.oracle_threshold --split test`로 oracle 상한과 pointing 정확도를 다시 계산할 수 있다. 2026-12-18에 로컬 Mac(GPU 없음)에서 test로 확인했을 때, 5)의 결과 파일 4개와 다시 만든 C_val mask 779장이 저장된 것과 같았다.

### 코드와 같이 내야 하는 파일

`outputs/`는 git에 없다. 아래 파일은 제출물에 따로 넣는다.

- `outputs/{val,test}/labels.csv`: 사람이 매긴 query 유형 라벨. `eval.label_queries`가 만드는 것은 keyword 규칙 초안이라 최종 라벨과 다르다. test 라벨의 sha256은 `3a92e1ed…`이다.
- `outputs/{val,test}/rewrites.json`: Qwen 출력. GPU나 라이브러리가 다르면 같은 설정이어도 noun phrase가 달라질 수 있어서 B와 C의 숫자를 그대로 맞추려면 이 파일을 쓴다. digest는 val `4ba3488c…`, test `5bef30cc…`이다.
- `outputs/val/results/c_threshold.json`: C_val의 threshold 0.35가 들어 있다. 4)의 test 명령이 이 파일을 읽는다.
- `outputs/{val,test}/masks/{A,B,C,C_val}/`: 예측 mask와 각 폴더의 `_run.json`. GPU 없이 5)를 돌리려면 필요하다. 크기는 test 약 63 MB, val 약 14 MB다.
- `outputs/{val,test}/heatmaps/C/`: 방법 C의 DAAM heatmap. C_val을 다시 만들거나 oracle·pointing 분석을 다시 할 때 쓴다. C·C_val mask와 함께 `test_C_results.zip`(약 400 MB), `val_C_results.zip`(약 90 MB)에 들어 있다.

---

## Smoke test

| 명령 | 무엇을 검증 | GPU |
|---|---|---|
| `python -m pytest` | metric 정확성(가짜 mask), 로더, resume, rewrites digest 검사, mock backend 전체 파이프라인 | X |
| `bash scripts/smoke_member1.sh` | Qwen2.5-VL + SAM 3 실제 모델로 5장 → rewrites.json, masks/A, masks/B | O |
| `bash scripts/smoke_member2.sh [daam\|hook]` | SD 1.5 실제 모델로 5장 → masks/C | O |
| `bash scripts/smoke_member3.sh` | toy dataset + mock mask로 eval 전 과정 | X |

smoke 결과는 `outputs_smoke/`에 따로 쌓이므로 본 실험 결과와 섞이지 않는다.
첫 실행 시 ReasonSeg 데이터가 없으면 toy dataset을 자동으로 만든다.

**현재 검증 상태 (repo 생성 시점)**

- 확인됨 (CPU, Python 3.13, torch 2.11, diffusers 0.32.2): `pytest` 34개 전부 통과(hook 검증 포함), `smoke_member3.sh` 전 과정 통과.
  팀원1 Colab notebook은 셀 문법 검사, 그리고 toy zip + mock backend로 같은 명령 순서를 실행해 확인했다 (Colab·GPU에서는 아직 미실행).
  hook processor의 UNet 출력이 diffusers 기본 `AttnProcessor` 출력과 같고(atol 1e-4), 저장된 attention map의 확률 합이 1임을 확인했다.
- 아직 확인 안 됨: 실제 모델을 쓰는 경로(Qwen2.5-VL, SAM 3 official/hf, DAAM, hook + SD 1.5). GPU와 모델 다운로드가 필요하다.
  각 팀원이 첫날 `smoke_member1.sh`, `smoke_member2.sh`를 돌려서 확인한다.
  - `tests/test_attn_hook.py`는 diffusers가 설치된 환경에서만 실행된다. 작은 random UNet으로 hook 출력이 diffusers 기본 processor와 같은지 비교하는 테스트이고, 팀원2 환경에서 `python -m pytest tests/test_attn_hook.py`로 먼저 돌려 본다.
  - SAM 3 official의 `Sam3Processor(model, confidence_threshold=...)` 인자는 버전에 따라 없을 수 있다. 없으면 경고를 출력하고 기본 필터를 그대로 쓴다.

## 환경 기록 (실험 후 채우기)

| 항목 | 값 |
|---|---|
| GPU / CUDA | A100 MIG `3g.40gb` / cu128 (팀원1), cu121 (팀원2) |
| torch | 2.10.0+cu128 (팀원1), 2.1.2+cu121 (팀원2) |
| transformers (팀원1) | 5.9.0 |
| sam3 repo commit | `31cb7e624e4fe95301b1be1d4e809111593d2e45` (Dockerfile 고정값. image 안에서 직접 확인하지 못함) |
| diffusion backend 실제 사용 | daam |
| diffusers / transformers (팀원2) | 0.21.2 / 4.30.2 |
| C threshold (val에서 선택) | 0.35 |

`_run.json`에 패키지 버전이 자동 기록되니 그 값을 옮겨 적으면 된다.
