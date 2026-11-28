# Astrago 워크로드용 이미지: PyTorch 2.10 (CUDA 12.8, Python 3.12) + code-server + 팀원1·3 패키지 + SAM 3 공식 repo
# 팀원2(diffusion)는 이 이미지 안에서 astrago/setup_venv.sh 로 venv를 따로 만든다 (transformers 버전이 달라서).
#
# 빌드는 repo 루트에서 (Apple Silicon Mac에서도 반드시 amd64로):
#   docker buildx build --platform linux/amd64 -f astrago/Dockerfile -t <dockerhub-id>/tsi-gpu:0.1 --push .
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Seoul \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates git tmux htop unzip tzdata libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Astrago 가이드의 실행 명령이 code-server를 쓰므로 이미지에 포함
RUN curl -fsSL https://code-server.dev/install.sh | sh -s -- --method=standalone --prefix=/usr/local \
    && (code-server --install-extension ms-python.python || true) \
    && (code-server --install-extension ms-toolsai.jupyter || true)

# 베이스의 torch를 그대로 쓰도록 고정 (다른 패키지가 torch를 바꾸지 못하게).
# einops, pycocotools: sam3 pyproject에 빠져 있지만 import에 필요.
# 베이스 python은 Ubuntu 시스템 python(/usr/bin/python3)이라 PIP_BREAK_SYSTEM_PACKAGES=1 이 있어야 pip install이 된다.
COPY requirements.txt /opt/tsi/requirements.txt
COPY requirements/ /opt/tsi/requirements/
ARG SAM3_REF=31cb7e624e4fe95301b1be1d4e809111593d2e45
RUN pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /opt/tsi/constraints.txt \
    && pip install -c /opt/tsi/constraints.txt \
        -r /opt/tsi/requirements/member1-rewrite-sam3.txt \
        "git+https://github.com/facebookresearch/sam3.git@${SAM3_REF}" einops pycocotools \
        gdown==6.5.2 uv==0.13.10 ipykernel \
    && echo "${SAM3_REF}" > /opt/tsi/SAM3_REF

COPY astrago/gpu_check.py /opt/tools/gpu_check.py

WORKDIR /workspace
EXPOSE 8080

# Astrago에서 Command 칸을 비워 두면 이 명령이 실행됨 (가이드와 같은 옵션)
CMD ["code-server", "--cert=false", "--auth=none", "--bind-addr=0.0.0.0:8080", "/workspace"]
