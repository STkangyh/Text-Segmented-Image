# Astrago GPU 서버에서 돌리기

wearable-research에서 쓰는 Astrago 구성(Docker 이미지 + GPU 점검 + 서버에서 직접 데이터 받기 + tmux)을 이 프로젝트에 맞게 옮긴 것이다.
MIG `3g.40gb`(A100의 40 GiB slice)면 Qwen2.5-VL-7B를 bf16으로 그대로 올릴 수 있다. Colab T4처럼 4-bit로 줄이지 않아도 된다.

| 파일 | 하는 일 |
|---|---|
| `Dockerfile` | PyTorch 2.10 (CUDA 12.8, Python 3.12) + code-server + 팀원1·3 패키지(transformers 5.9.0) + SAM 3 공식 repo(commit 고정) + gdown, uv |
| `gpu_check.py` | `python astrago/gpu_check.py` (이미지 안 `/opt/tools/`에도 있지만 repo 쪽이 최신). GPU·driver, 모델 세 개가 메모리에 들어가는지, 데이터 경로 쓰기, HF_HOME 위치, 인터넷, HF gated model 접근 |
| `env.sh` | 터미널마다 `source`. HF 캐시·venv·결과를 전부 데이터셋 경로 아래로, thread 16개 제한, `use_env base/hook/daam` |
| `setup_venv.sh` | 팀원2용 venv (`hook`: 이미지 torch 공유 / `daam`: Python 3.10 + torch 2.1.2 + DAAM 고정 버전) |
| `get_reasonseg.sh` | ReasonSeg val/test를 LISA Google Drive에서 직접 받아 `datasets/ReasonSeg/`로 풀기. 다시 실행하면 이어서 받기 |

환경을 이미지 하나와 venv 두 개로 나눈 이유는 transformers 버전이다. 팀원1은 5.9.0(Sam3Model)을 쓰고,
DAAM은 4.30.2에 묶여 있으며 Python 3.12에서는 설치가 안 된다. hook은 4.48.3이다. 셋이 한 python에 같이 들어갈 수 없다.

## 1. 이미지 빌드하고 Docker Hub에 올리기 (Mac, 한 사람만)

**이미 올려 둠: `0hoooni/tsi-gpu:0.1`** (2026-11-28, digest `sha256:ce2050909141…`). Dockerfile이나 requirements를 바꿨을 때만 태그를 올려서(`0.2`) 다시 빌드한다.

Mac은 arm64이고 서버는 amd64다. **반드시 `--platform linux/amd64`** 로 빌드한다. 빌드는 **repo 루트에서** 한다.

```bash
docker login
docker buildx build --platform linux/amd64 -f astrago/Dockerfile -t <dockerhub-id>/tsi-gpu:0.1 --push .
```

- 베이스 이미지 약 4.4 GB, 추가 레이어 약 1–2 GB.
- 이미지에는 코드, 데이터, 토큰이 들어가지 않는다 (`.dockerignore`가 requirements와 `gpu_check.py`만 보냄). 그래서 Docker Hub 저장소를 public으로 두어도 된다. public이면 Astrago에서 "Private Image" 설정이 필요 없다.

## 2. Astrago 워크로드 설정

| 항목 | 값 |
|---|---|
| 잡 종류 | 인터랙티브 잡 |
| GPU | 토글 켜고 MIG `3g.40gb` 1개 |
| CPU / MEM | 예: 16 Core / 125 GB (core 수가 다르면 `NCPU=<수> source astrago/env.sh`) |
| 이미지 | Custom → `0hoooni/tsi-gpu:0.1` (public, amd64, 압축 5.3 GB) |
| 데이터셋 경로 | 워크스페이스 데이터셋(예: 이름 `reasonseg`) → Mount Path `/data/reasonseg` (다르면 `WS=<경로> source astrago/env.sh`) |
| 실행 명령 | 아래 명령 한 줄 그대로 |
| 포트 | 8080 → 서비스 포트 30000–32767 중 하나 |

**실행 명령** (Command 칸에 한 줄로):

```bash
bash -c 'cd /data/reasonseg && (test -d Text-Segmented-Image || git clone -q https://github.com/STkangyh/Text-Segmented-Image.git); if [ -f Text-Segmented-Image/astrago/start.sh ]; then exec bash Text-Segmented-Image/astrago/start.sh; else exec code-server --cert=false --auth=none --bind-addr=0.0.0.0:8080 /data/reasonseg; fi'
```

워크로드가 뜰 때마다 [start.sh](start.sh)가 아래를 한다.
1. repo가 없으면 clone하고, 있으면 `git pull --ff-only`. 로컬 수정이 있거나 인터넷이 안 되면 pull을 건너뛰고 그대로 뜬다.
2. code-server 터미널을 열면 `env.sh`가 자동으로 적용된다. `source`를 따로 안 해도 된다.
3. code-server를 repo 폴더로 연다. clone이 실패하면 `/data/reasonseg`로 연다.

code-server 비밀번호를 걸려면 터미널에서 한 번 아래를 실행하고 워크로드를 다시 시작한다. 파일이 없으면 비밀번호 없이(`--auth=none`) 뜬다.

```bash
openssl rand -base64 12 > /data/reasonseg/.code-server-password && cat /data/reasonseg/.code-server-password
```

## 3. 처음 한 번 (워크스페이스당)

**코드**는 위 실행 명령이 `/data/reasonseg/Text-Segmented-Image`에 clone한다 (데이터셋 경로 아래라 워크로드를 지워도 남는다). 직접 갱신할 때는 `git pull`.

**나머지는 tmux 안에서** 한다. 웹 터미널이 끊겨도 계속 돈다.

```bash
tmux -u new -s setup
source /data/reasonseg/Text-Segmented-Image/astrago/env.sh      # 웹 터미널용. code-server 터미널은 자동 적용
hf auth login                                              # facebook/sam3 gated 승인 받은 계정, read 전용 token
python astrago/gpu_check.py                             # [FAIL]이 없어야 함. HF 접근 OK 확인
bash astrago/first_setup.sh 2>&1 | tee -a $WS/logs/first_setup.log    # 데이터 + pytest + 팀원2 venv (20–40분)
```

`first_setup.sh`는 아래를 차례로 한다. 끊기면 다시 실행하면 끝난 단계는 건너뛴다.
1. `get_reasonseg.sh`: val 264 MB + test 1.12 GB → `datasets/ReasonSeg/`
2. `python -m pytest -q`: 기본 python에서는 attn_hook 1개 skip (diffusers 없음)
3. `setup_venv.sh daam` (약 6 GB). 실패하면 경고만 하고 넘어간다 → 팀원2는 hook을 쓴다
4. `setup_venv.sh hook` (약 1 GB) + hook venv에서 pytest

- `get_reasonseg.sh`가 Google Drive 다운로드 한도에 걸리면 브라우저로 받은 `val.zip`·`test.zip`을 웹 UI로 `/data/reasonseg/_zips/`에 올리고 다시 실행한다.
- HF 토큰은 `$HF_HOME/token`, 즉 `/data/reasonseg/hf_cache/token`에 저장된다. 워크스페이스 데이터셋에 접근하는 사람은 이 토큰을 읽을 수 있다. **read 권한만 있는 fine-grained token**을 쓴다.
- 모델은 처음 실행할 때 `$HF_HOME`으로 받는다 (Qwen 약 16 GB, SAM 3 약 3.5 GB, SD 1.5 약 4 GB). 다음 워크로드부터는 다시 받지 않는다.

## 4. 돌리기 (tmux 창 하나에 한 사람)

`Ctrl+b` 다음 `d`로 빠져나와도 계속 돈다. 다시 붙을 때는 `tmux -u attach -t m1`이다. 끊기면 같은 명령을 다시 실행한다.
이미지 단위로 저장하므로 끝난 이미지는 건너뛴다.

**팀원1** (이미지 기본 python):

```bash
tmux -u new -s m1
source /data/reasonseg/Text-Segmented-Image/astrago/env.sh && mkdir -p $WS/logs
bash scripts/smoke_member1.sh                                  # 5장, 실제 모델
python -m rewrite.run --split val      2>&1 | tee -a $WS/logs/rewrite_val.log
python -m sam3_seg.run --method A --split val 2>&1 | tee -a $WS/logs/sam3_A_val.log
python -m sam3_seg.run --method B --split val 2>&1 | tee -a $WS/logs/sam3_B_val.log
```

**팀원2** (`rewrites.json`이 나온 뒤):

```bash
tmux -u new -s m2
source /data/reasonseg/Text-Segmented-Image/astrago/env.sh && use_env daam    # 또는 use_env hook
bash scripts/smoke_member2.sh daam
python -m diffusion.run --split val 2>&1 | tee -a $WS/logs/diffusion_val.log
# hook: python -m diffusion.run --split val --set diffusion.backend=hook
```

**팀원3** (GPU 불필요, 이미지 기본 python):

```bash
source /data/reasonseg/Text-Segmented-Image/astrago/env.sh
python -m eval.label_queries --split val
python -m eval.evaluate --split val
```

- 결과는 `/data/reasonseg/Text-Segmented-Image/outputs/<split>/`에 쌓인다. 같은 워크스페이스를 쓰면 팀원끼리 따로 주고받을 필요가 없다.
- **같은 split의 `rewrites.json`은 한 환경에서만 만든다.** Colab(T4, 4-bit)에서 이미 만들었다면 그 파일을 그대로 가져와 쓴다.
  서버에서 bf16으로 이어 만들려고 하면 meta가 달라서 `rewrite.run`이 멈춘다 (설정이 섞이는 것을 막으려고 일부러 그렇게 했다).
- SAM 3(약 6 GiB)과 SD 1.5(약 5 GiB)는 40 GiB에 같이 들어간다. 그래서 `m1`의 A·B와 `m2`의 C를 동시에 돌려도 된다. `gpu_check.py`의 "모델이 들어가는지" 항목과 `nvidia-smi`로 확인한다.

## 주의

- 데이터, 모델 캐시, venv, 결과는 반드시 데이터셋 경로(`/data/reasonseg`) 아래에 둔다. `env.sh`가 그렇게 설정한다. 컨테이너의 다른 위치는 워크로드를 지우면 사라진다.
- CPU가 256 core로 보여도 할당은 16 core다. `env.sh`가 `OMP_NUM_THREADS` 등을 16으로 둔다.
- 비밀번호 파일이 없으면 `--auth=none`이라 포트를 아는 사람은 누구나 code-server에 들어올 수 있다. 서비스 포트가 외부에 열려 있다면 위의 `.code-server-password`를 만든다.
- 이미지의 SAM 3 commit은 `/opt/tsi/SAM3_REF`에 있다. 루트 README의 "환경 기록" 표에 적는다.

## 확인한 것 (2026-11-28, Mac에서 amd64 에뮬레이션, GPU 없음)

- 이미지 빌드 성공 (약 9.8 GB). 안에서 `sam3`(공식), `Sam3Model`, `Qwen2_5_VLForConditionalGeneration` import OK. torch 2.10.0+cu128, numpy 1.26.4.
- 이미지 기본 python에서 pytest 전부 통과 (attn_hook은 diffusers가 없어서 skip). `setup_venv.sh hook` 후 hook venv에서는 attn_hook까지 전부 통과. torch는 이미지 것을 그대로 쓴다.
- `setup_venv.sh daam`: Mac에서 torch 2.1.2, diffusers 0.21.2, transformers 4.30.2, daam 0.2.0으로 설치되고 import OK (서버에서는 cu121 torch).
- `get_reasonseg.sh val`: 실제 Drive에서 받아 200쌍으로 풀림. 다시 실행하면 건너뛰고, zip이 있으면 다시 받지 않음.
- **아직 못 한 것**: 실제 GPU에서의 실행. 서버에서 `gpu_check.py`와 `scripts/smoke_member1.sh`부터 돌려 본다.
