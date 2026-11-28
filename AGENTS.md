# AGENTS.md

이 저장소에서 일하는 AI 에이전트(Claude Code, OpenAI Codex 등)가 먼저 읽는 규칙이다.
사람용 자세한 설명은 [README.md](README.md)와 [astrago/README.md](astrago/README.md)에 있다. 여기에는 에이전트가 지켜야 할 것만 적는다.

## 프로젝트 한 줄 요약

ReasonSeg에서 학습 없이(training-free) 세 방법을 비교하는 ML 수업 팀 프로젝트 (3명, 3주).

- **A**: SAM 3 단독 (원본 query → SAM 3)
- **B**: Qwen2.5-VL-7B가 query를 noun phrase로 바꿈 → SAM 3
- **C**: 같은 noun phrase → SD 1.5 cross-attention (DAAM 또는 직접 hook) → threshold

핵심은 **B와 C의 통제 비교**다. 두 방법의 차이는 segmenter 하나뿐이어야 한다.

## 폴더와 담당

| 폴더 | 담당 | 내용 |
|---|---|---|
| `rewrite/`, `sam3_seg/` | 팀원1 | query → noun phrase → `rewrites.json`, SAM 3 → `masks/A`, `masks/B` |
| `diffusion/` | 팀원2 | `masks/C`, `heatmaps/C` |
| `eval/` | 팀원3 | `labels.csv`, gIoU·cIoU, 유형별 집계, bootstrap CI |
| `common/`, `configs/`, `data/` | 공통 | 고치면 세 영역이 다 영향을 받는다. 바꾸기 전에 사람에게 먼저 묻는다 |
| `astrago/`, `notebooks/`, `scripts/` | 실행 환경 | Astrago 서버, Colab, smoke test |

## 깨면 안 되는 규칙

1. **B와 C는 같은 `rewrites.json`을 읽는다.** MLLM은 한 번만 돌린다. `masks/<방법>/_run.json`에 rewrites digest(sha256)가 기록되고, `eval`은 B와 C의 digest가 다르면 에러를 낸다. 이 검사를 끄거나 우회하지 않는다.
2. **mask 형식**: 8-bit grayscale PNG, 원본과 같은 H×W, 255 = 물체, 0 = 배경. 파일 이름은 `<이미지ID>.png`이고, 이미지ID는 ReasonSeg 파일명에서 확장자를 뺀 것이다.
3. **threshold 같은 하이퍼파라미터는 val에서만 고르고 test에는 그대로 쓴다.** test 결과를 보고 고르면 leakage다.
4. **A와 B는 같은 SAM 3 설정**(score threshold, union, `empty_fallback`)을 쓴다.
5. **prompt를 바꾸면** `rewrite/prompts.py`의 버전(`v1`, `v2`, ...)을 올린다. 기존 버전을 덮어쓰지 않는다.
6. **평가 정의는 LISA와 같다.** `ignore` 영역은 채점에서 빼고, gIoU는 이미지별 IoU의 평균, cIoU는 ΣI / ΣU다. union이 0이면 IoU는 1이다.
7. 실행은 이미지 단위로 저장하고, 다시 실행하면 이미 있는 것은 건너뛴다(resume). `_run.json`의 핵심 설정이 다르면 섞이지 않게 에러를 내는 동작을 유지한다.
8. 폴더 이름은 `sam3/`가 아니라 `sam3_seg/`다. 공식 패키지 `sam3`가 가려지므로 repo 루트에 `sam3/`를 만들지 않는다.
9. 데이터셋(`datasets/`)과 결과(`outputs*/`)는 git에 올리지 않는다.

## 실행과 테스트

모든 명령은 **repo 루트에서** `python -m <폴더>.<파일>` 형태로 실행한다.

```bash
python -m pytest                 # GPU 없이 1분 안. 고친 뒤에는 반드시 돌린다
bash scripts/smoke_member3.sh    # toy dataset + mock mask로 eval 전 과정 (GPU 없음)
```

- 데이터 없이 확인할 때는 `python -m data.make_toy_dataset --out datasets/toy --n 6`을 쓰고, 이후 명령에 `--set paths.data_root=datasets/toy --output-root outputs_toy`를 붙인다.
- `smoke_member1.sh`, `smoke_member2.sh`는 실제 모델과 GPU가 필요하다. 로컬 Mac에서는 돌리지 않는다. 결과를 추측해서 "통과했다"고 쓰지 않는다.
- `tests/test_attn_hook.py`는 diffusers가 있는 환경에서만 돈다. 기본 python에서 skip되는 것은 정상이다.

### 환경이 세 가지다

| 환경 | 용도 | 핵심 버전 |
|---|---|---|
| 기본 python (`requirements/member1-rewrite-sam3.txt`) | 팀원1, 팀원3 | Python 3.12, torch 2.10 cu128, transformers 5.x, sam3 공식 repo |
| `hook` venv (`member2-diffusion-hook.txt`) | 팀원2 대안 | 기본 torch를 공유, diffusers 0.32.2 |
| `daam` venv (`member2-diffusion-daam.txt`) | 팀원2 기본 | Python 3.10, torch 2.1.2, diffusers 0.21.2, transformers 4.30.2 |

requirements의 버전 고정을 이유 없이 풀지 않는다. 특히 daam 쪽은 오래된 diffusers에 묶여 있다.

## 코드 스타일

- 주변 코드의 스타일을 따른다. 새 의존성은 꼭 필요할 때만 넣고, 넣으면 해당 requirements 파일에 버전을 고정한다.
- 설정값은 코드에 박지 말고 `configs/default.yaml`에 두고 `--set key=value`로 덮어쓸 수 있게 한다.
- 사용자에게 보이는 출력, 주석, 문서는 **한국어**로 쓰고 기술 용어는 영어 그대로 둔다 (예: "threshold는 val에서 고른다").

## 여러 에이전트가 같이 일할 때 (Claude + Codex)

대화 내용은 에이전트끼리 공유되지 않는다. git과 [HANDOFF.md](HANDOFF.md)로만 주고받는다.

1. **같은 폴더에서 동시에 고치지 않는다.** 에이전트마다 자기 git worktree와 branch에서 일한다.
   ```bash
   git worktree add ../tsi-codex -b codex/<작업이름>
   git worktree add ../tsi-claude -b claude/<작업이름>
   ```
   branch 이름은 `claude/...`, `codex/...`로 시작한다.
2. **시작 전에** `HANDOFF.md`의 "진행 중" 표에 branch, 고칠 폴더, 할 일을 적는다. 다른 에이전트가 이미 잡은 폴더는 고치지 않는다. 겹쳐야 하면 사람에게 묻는다.
3. **끝나면** pytest를 돌리고 commit한다. 그리고 `HANDOFF.md`에 한 일, 확인한 것과 확인 못 한 것, 남은 일을 적는다. 다른 에이전트는 이 내용만 보고 이어받는다.
4. **merge와 push는 사람이 시킬 때만** 한다. `main`에 직접 commit하지 않는다.
5. 다른 에이전트의 branch를 리뷰할 때는 버그와 위의 "깨면 안 되는 규칙" 위반을 먼저 본다. 고치고 싶으면 그 branch를 직접 고치지 말고 `HANDOFF.md`나 리뷰 메모로 남긴다.

## 하지 말 것

- 비밀 정보(HF token, 비밀번호, `.code-server-password`)를 코드, 로그, commit에 넣지 않는다.
- 서버에서 확인하지 않은 GPU 결과나 숫자를 지어내지 않는다. 확인 못 했으면 "확인 못 함"이라고 쓴다.
- `outputs/`의 다른 사람 결과를 지우거나 덮어쓰지 않는다 (`--overwrite --force`는 사람이 시킬 때만).
