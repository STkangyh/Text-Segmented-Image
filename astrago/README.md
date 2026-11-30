# Astrago GPU 서버에서 돌리기

wearable-research에서 쓰는 Astrago 구성(Docker 이미지 + GPU 점검 + 서버에서 직접 데이터 받기 + tmux)을 이 프로젝트에 맞게 옮긴 것이다.
MIG `3g.40gb`(A100의 40 GiB slice)면 Qwen2.5-VL-7B를 bf16으로 그대로 올릴 수 있다. Colab T4처럼 4-bit로 줄이지 않아도 된다.

| 파일 | 하는 일 |
|---|---|
| `Dockerfile` | PyTorch 2.10 (CUDA 12.8, Python 3.12) + code-server + 팀원1·3 패키지(transformers 5.9.0) + SAM 3 공식 repo(commit 고정) + gdown, uv |
| `gpu_check.py` | `python astrago/gpu_check.py` (이미지 안 `/opt/tools/`에도 있지만 repo 쪽이 최신). GPU·driver, 모델 세 개가 메모리에 들어가는지, 데이터 경로 쓰기, HF_HOME 위치, 인터넷, HF gated model 접근 |
| `env.sh` | 터미널 환경 (start.sh가 자동 적용). HF 캐시·venv·결과를 전부 데이터셋 경로 아래로, thread 16개 제한, `use_env base/hook/daam` |
| `setup_venv.sh` | 팀원2용 venv (`hook`: 이미지 torch 공유 / `daam`: Python 3.10 + torch 2.1.2 + DAAM 고정 버전) |
| `get_reasonseg.sh` | ReasonSeg val/test를 LISA Google Drive에서 직접 받아 `datasets/ReasonSeg/`로 풀기. 다시 실행하면 이어서 받기 |
| `start.sh` | 워크로드 실행 명령이 부름. git pull, 터미널에 `env.sh` 자동 적용, code-server 시작 |
| `first_setup.sh` | 처음 한 번: 데이터 받기 → pytest → 팀원2 venv |

환경을 이미지 하나와 venv 두 개로 나눈 이유는 transformers 버전이다. 팀원1은 5.9.0(Sam3Model)을 쓰고,
DAAM은 4.30.2에 묶여 있으며 Python 3.12에서는 설치가 안 된다. hook은 4.48.3이다. 셋이 한 python에 같이 들어갈 수 없다.

## 0. 빠른 참조 (복붙용)

이미 셋업을 한 번 끝낸 워크스페이스에서 **워크로드를 새로 만들 때** 쓰는 값이다. 자세한 설명은 아래 2–4장에 있다.
꺼 둔 워크로드를 **제어**의 전원 아이콘으로 다시 켤 때는 입력값이 그대로 남아 있으므로 이 표를 다시 넣지 않아도 된다.

**워크로드 생성 화면**

| 칸 | 값 |
|---|---|
| 작업 유형 | 인터랙티브 잡 (IDE) |
| 워크로드 이름 | `tsi-m1` / `tsi-m2` / `tsi-eval` |
| GPU | 토글 켜기 → MIG `3g.40gb` 슬라이더 **1** (평가만 하면 끄기) |
| 자원 | 사용자 설정, CPU **16**, MEM **125** |
| 이미지 | Custom, Private Image 끔, `0hoooni/tsi-gpu:0.1` |
| 데이터셋 경로 | 타입 워크스페이스 → `ASTRAGO NFS ...` → Mount Path `/data/reasonseg` |
| 환경 변수 | 없음 |
| 포트 | `vscode` / `8080` 줄의 서비스 포트에 `31001` / `31002` / `31003` |

**실행 명령어** (한 줄 그대로):

```bash
bash -c 'cd /data/reasonseg && (test -d Text-Segmented-Image || git clone -q https://github.com/STkangyh/Text-Segmented-Image.git); if [ -f Text-Segmented-Image/astrago/start.sh ]; then exec bash Text-Segmented-Image/astrago/start.sh; else exec code-server --cert=false --auth=none --bind-addr=0.0.0.0:8080 /data/reasonseg; fi'
```

**뜬 뒤 웹터미널에서**:

```bash
tmux -u new -s m1                                                # 팀원2는 m2, 팀원3은 eval. 다시 붙기: tmux -u attach -t m1
source /data/reasonseg/Text-Segmented-Image/astrago/env.sh      # repo 폴더로 이동까지 한다. 팀원2는 이어서 use_env daam
git pull --ff-only && git rev-parse --short HEAD                 # 실행한 commit을 기록해 둔다
nvidia-smi -L                                                    # MIG 3g.40gb 1개
```

**자주 쓰는 실행** (전부 resume된다. 끊기면 같은 명령을 다시 실행):

```bash
python -m rewrite.run --split val 2>&1 | tee -a $WS/logs/rewrite_val.log                    # 팀원1
python -m sam3_seg.run --method A --split val 2>&1 | tee -a $WS/logs/sam3_A_val.log         # 팀원1
python -m sam3_seg.run --method B --split val 2>&1 | tee -a $WS/logs/sam3_B_val.log         # 팀원1
python -m diffusion.run --split val 2>&1 | tee -a $WS/logs/diffusion_val.log                # 팀원2 (use_env daam 후)
python -m diffusion.rethreshold --split test --from-val                                     # 팀원2, val threshold를 test에 적용
python -m eval.evaluate --split val --method A --method B --method C_val --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'   # 팀원3
```

- test는 `--split val`을 `--split test`로 바꾼다. threshold는 val에서만 고른다.
- 유형별 집계는 `outputs/<split>/labels.csv`가 있을 때만 나온다. 로컬에서 만든 라벨은 code-server 탐색기로 그 경로에 올린다.

## 1. 이미지 빌드하고 Docker Hub에 올리기 (Mac, 한 사람만)

**이미 올려 둠: `0hoooni/tsi-gpu:0.1`** (2026-11-28, digest `sha256:ce2050909141…`). Dockerfile이나 requirements를 바꿨을 때만 태그를 올려서(`0.2`) 다시 빌드한다.

Mac은 arm64이고 서버는 amd64다. **반드시 `--platform linux/amd64`** 로 빌드한다. 빌드는 **repo 루트에서** 한다.

```bash
docker login
docker buildx build --platform linux/amd64 -f astrago/Dockerfile -t <dockerhub-id>/tsi-gpu:0.1 --push .
```

- 베이스 이미지 약 4.4 GB, 추가 레이어 약 1–2 GB.
- 이미지에는 코드, 데이터, 토큰이 들어가지 않는다 (`.dockerignore`가 requirements와 `gpu_check.py`만 보냄). 그래서 Docker Hub 저장소를 public으로 두어도 된다. public이면 Astrago에서 "Private Image" 설정이 필요 없다.

## 2. Astrago에서 워크스페이스·워크로드 만들기

Astrago 사용법 PDF(8쪽짜리 화면 캡처 가이드)와 같은 순서다. 괄호 안 쪽수는 그 PDF의 쪽이다. 화면 문구는 PDF 캡처 기준이라 조금 다를 수 있다.

### 2-1. 워크스페이스 만들기 (1쪽, 팀에서 한 번)

상단 **워크스페이스** → **+ 워크스페이스 생성**.

| 칸 | 넣을 값 |
|---|---|
| 워크스페이스 이름 | `reasonseg` (아무 이름이나 됨) |
| 워크스페이스 설명 | `ML 팀 프로젝트: training-free ReasonSeg 비교` |
| 할당 리소스 | CPU 16 Core, 메모리 125 GB, MIG `3g.40gb` 1개 (화면에 나온 최대값 그대로) |

→ **워크스페이스 생성**.

- 할당 리소스는 워크스페이스 전체의 한도다. MIG가 1개면 GPU 워크로드는 **한 번에 하나만** 뜬다. 팀원1과 팀원2가 GPU를 동시에 쓰려면 MIG 2개를 할당할 수 있는지 확인한다. 안 되면 같은 워크로드 하나를 tmux 창으로 나눠 쓴다 (4번 참고. 40 GiB에 SAM 3 + SD 1.5가 같이 들어간다).
- 팀원이 같은 워크스페이스를 쓰려면 워크스페이스에 팀원을 추가해야 할 수 있다 (PDF에는 없음. 메뉴에 멤버 설정이 있는지 확인).

### 2-2. 워크로드 만들기 (2–3쪽)

워크스페이스 카드 클릭 → **+ 워크로드 생성**.

**작업 유형**: **인터랙티브 잡 (IDE)** 선택 (배치 잡 아님).

**메타데이터**

| 칸 | 넣을 값 |
|---|---|
| 워크로드 이름 | `tsi-m1` (팀원1), `tsi-m2` (팀원2), `tsi-eval` (팀원3). 이름 규칙은 입력칸 안내문을 따른다 (영문 소문자·숫자·`-`면 안전) |
| 워크로드 설명 | 예: `rewrite + SAM 3 (A, B)` |

### 2-3. 리소스와 이미지 (4쪽)

| 칸 | 넣을 값 |
|---|---|
| 노드 | 싱글 노드 |
| GPU 선택 | 토글 **켜기** → MIG 목록에서 **`3g.40gb`** 칸 클릭 (팀원3 평가만 할 때는 토글 끄기) |
| 자원 프리셋 | 사용자 설정 자원 할당 |
| MIG - 3g.40gb | 슬라이더 **1** (처음에 0으로 되어 있으니 꼭 올리기) |
| CPU | **16** Core (최대) |
| MEM | **125** GB (최대) |
| 이미지 | **Custom** 선택, Private Image **끔**, 칸에 `0hoooni/tsi-gpu:0.1` |

- 이미지 이름 앞에 `docker.io/`나 `https://`를 붙이지 않는다. public 이미지라 Private Image 설정이 필요 없다.
- CPU를 16이 아닌 값으로 했다면 터미널에서 `NCPU=<그 값> source astrago/env.sh`로 thread 수를 맞춘다.
- 처음 뜰 때 이미지(압축 5.3 GB)를 받느라 몇 분 걸릴 수 있다. 같은 노드에서 두 번째부터는 빠르다.

### 2-4. 데이터셋 경로 (5–6쪽)

**작업** 칸에서 소스코드와 모델 경로는 비워 둔다 (코드는 실행 명령이 GitHub에서 받는다). **데이터셋 경로**만 추가한다.

1. **+ 데이터셋 경로 추가** → "데이터셋 경로 추가하기" 창이 뜬다.
2. 타입 **워크스페이스**.
3. 데이터셋 경로 목록이 비어 있으면 오른쪽 위 **+ 데이터셋 경로 추가** → "공유 데이터셋 경로 추가" 창:
   - 데이터셋 경로 목록에서 `ASTRAGO NFS ...` 항목 선택 (PDF에서는 `test_1`)
   - Default Mount Path: **`/data/reasonseg`**
   - **추가**
4. 다시 "데이터셋 경로 추가하기" 창에서 방금 그 NFS 항목 선택, Mount Path **`/data/reasonseg`** → **확인**.

- 목록에 아무것도 안 나오면 타입을 **사용자**로 눌렀다가 다시 **워크스페이스**로 돌아오면 나온다 (PDF 6쪽).
- Mount Path는 꼭 `/data/reasonseg`로 한다. 스크립트 기본값이 이 경로다. 다르게 했다면 실행 명령의 `/data/reasonseg` 두 곳과 터미널의 `WS=`를 같이 바꿔야 한다.
- **이 경로만 남는다.** 컨테이너의 다른 곳(`/workspace`, `/root` 등)은 워크로드를 지우면 사라진다. 코드, 데이터, 모델 캐시, venv, 결과가 전부 `/data/reasonseg` 아래에 쌓이게 스크립트가 맞춰 두었다.
- 같은 NFS 항목을 다른 프로젝트(예: wearable-research가 `/data/test`로 쓰는 `test_1`)와 같이 쓰면 두 프로젝트 파일이 같은 폴더에 보인다. 이 프로젝트가 만드는 것은 `Text-Segmented-Image/`, `hf_cache/`, `venvs/`, `_zips/`, `logs/`, `.cache/`, `.code-server-password`뿐이라 이름은 겹치지 않는다.
- 이 NFS 경로는 팀원 워크로드(`tsi-m1`, `tsi-m2`, `tsi-eval`)가 모두 같이 본다. 그래서 `rewrites.json`이나 mask를 따로 주고받지 않아도 된다.

### 2-5. Command, 환경 변수, 포트 (7쪽)

**실행 명령어** 칸에 아래 한 줄을 그대로 붙여 넣는다 (PDF 예시의 `code-server ...` 대신).

```bash
bash -c 'cd /data/reasonseg && (test -d Text-Segmented-Image || git clone -q https://github.com/STkangyh/Text-Segmented-Image.git); if [ -f Text-Segmented-Image/astrago/start.sh ]; then exec bash Text-Segmented-Image/astrago/start.sh; else exec code-server --cert=false --auth=none --bind-addr=0.0.0.0:8080 /data/reasonseg; fi'
```

| 칸 | 넣을 값 |
|---|---|
| 환경 변수 | 추가하지 않음 |
| 포트 | 미리 있는 `vscode` / `8080` 줄의 서비스 포트 칸에 **30000–32767 중 하나** (예: 팀원1 `31001`, 팀원2 `31002`, 팀원3 `31003`). 다른 워크로드와 겹치면 안 된다 |

→ 오른쪽 아래 **워크로드 생성**.

워크로드가 뜰 때마다 [start.sh](start.sh)가 아래를 한다.
1. repo가 없으면 clone하고, 있으면 `git pull --ff-only`. 로컬 수정이 있거나 인터넷이 안 되면 pull을 건너뛰고 그대로 뜬다.
2. code-server 터미널과 웹터미널을 열면 `env.sh`가 자동으로 적용된다 (`~/.bashrc`에 추가).
3. code-server를 repo 폴더로 연다. clone이 실패하면 `/data/reasonseg`로 연다.

### 2-6. 접속하고 확인하기 (8쪽)

워크로드 목록에서 상태가 **실행중**이 되면 **접근기능** 아이콘을 쓴다.

| 아이콘 | 하는 일 |
|---|---|
| 가운데 (터미널 모양) | **웹터미널**. root 셸 |
| 오른쪽 (링크 모양) | 서비스 포트로 code-server 열기 |

워크로드 이름을 누르면 상세정보 / **로그** / 웹터미널 / 모니터링 / 이벤트 이력 / 파일 목록이 있다.

처음 뜬 직후 **로그**에서 아래 줄이 보이면 정상이다.

```
[start] WS=/data/reasonseg REPO=/data/reasonseg/Text-Segmented-Image auth=none
... HTTP server listening on http://0.0.0.0:8080/
```

웹터미널에서 확인한다.

```bash
echo $WS && pwd && nvidia-smi -L        # /data/reasonseg, .../Text-Segmented-Image, MIG 3g.40gb 1개
```

### 2-7. 잘 안 될 때

| 증상 | 확인할 것 |
|---|---|
| 상태가 계속 대기 / Pending | 워크스페이스 MIG 한도를 다른 워크로드가 쓰고 있음. 안 쓰는 워크로드를 **제어**의 전원 아이콘으로 끄기 |
| 이벤트에 `forbidden: exceeded quota: ws-... used: ... mig-3g.40gb=1` | 같은 워크스페이스에 **이미 켜진 워크로드**가 한도(CPU 16, MEM 125, MIG 1)를 다 쓰고 있음. 워크스페이스 워크로드 목록("내가 생성한 워크로드 보기" 체크 해제)에서 실행중인 것을 찾아 끄거나 지우고 다시 만든다. 그 워크로드가 쓸 만하면 새로 만들지 말고 그 웹터미널에서 이어서 한다 |
| 바로 Error / 재시작 반복 | **로그** 확인. `exec format error`면 이미지가 amd64가 아님 (1번 다시 빌드). `bash: -c: syntax error`면 실행 명령이 한 줄로 안 들어감 → 아래 대체 명령 |
| 로그에 `git clone` 실패 | 인터넷 확인 (`curl -sI https://github.com \| head -1`). code-server는 `/data/reasonseg`로 뜨므로 웹터미널에서 clone하고 워크로드 재시작 |
| `nvidia-smi` 없음 / `CUDA를 쓸 수 없습니다` | GPU 선택 토글과 MIG 슬라이더(1)를 확인하고 워크로드를 새로 만든다 |
| `/data/reasonseg`가 없음 | 데이터셋 경로의 Mount Path 오타. 워크로드를 새로 만든다 |

**대체 실행 명령**: 실행 명령어 칸이 `bash -c '...'`를 제대로 받지 못하면, PDF 예시처럼 아래만 넣는다.

```bash
code-server --cert=false --auth=none --bind-addr=0.0.0.0:8080 /data/reasonseg
```

그다음 웹터미널에서 한 번 실행한다.

```bash
cd /data/reasonseg && git clone https://github.com/STkangyh/Text-Segmented-Image.git
echo "source /data/reasonseg/Text-Segmented-Image/astrago/env.sh" >> ~/.bashrc
```

`~/.bashrc`는 워크로드를 새로 만들 때마다 사라지므로 두 번째 줄은 매번 다시 한다.

### 2-8. code-server 비밀번호 (선택)

비밀번호 파일이 없으면 `--auth=none`이라 서비스 포트를 아는 사람은 누구나 들어올 수 있다. 걸려면 웹터미널에서 한 번 실행하고 워크로드를 다시 시작한다.

```bash
openssl rand -base64 12 > /data/reasonseg/.code-server-password && cat /data/reasonseg/.code-server-password
```

이 파일은 공유 경로에 있으므로 팀원 셋이 같은 비밀번호를 쓴다.

### 2-9. 다 쓴 뒤

- GPU는 다른 사용자와 나눠 쓴다. 돌리는 작업이 없으면 **제어**의 전원 아이콘으로 워크로드를 끈다. `/data/reasonseg` 아래 파일은 그대로 남는다.
- tmux로 돌리는 작업은 웹터미널 창을 닫아도 계속 돈다. 하지만 워크로드를 끄면 멈춘다. 다시 켜서 같은 명령을 실행하면 이미지 단위로 이어서 진행한다.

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
