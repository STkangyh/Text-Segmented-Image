#!/usr/bin/env bash
# Astrago 워크로드 "실행 명령"이 부르는 시작 스크립트 (astrago/README.md 2번).
#   repo 갱신(git pull) → 터미널을 열면 env.sh 자동 적용 → code-server (작업 폴더 = repo)
# code-server 비밀번호: $WS/.code-server-password 파일이 있으면 그 내용으로 --auth=password, 없으면 --auth=none.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="${WS:-$(dirname "$REPO")}"          # repo가 Mount Path 바로 아래에 있다고 본다

git config --global --add safe.directory "$REPO"     # /data 파일 소유자가 달라도 git이 거부하지 않게
git -C "$REPO" pull --ff-only -q || echo "[start] git pull 실패 (로컬 수정이 있거나 인터넷 없음). 지금 코드로 진행"

line="export WS=$WS; source $REPO/astrago/env.sh"
grep -qxF "$line" ~/.bashrc 2>/dev/null || echo "$line" >> ~/.bashrc
mkdir -p "$WS/logs"

if [ -s "$WS/.code-server-password" ]; then
  PASSWORD="$(cat "$WS/.code-server-password")"; export PASSWORD; AUTH=password
else
  AUTH=none
fi
echo "[start] WS=$WS REPO=$REPO auth=$AUTH"
exec code-server --cert=false --auth="$AUTH" --bind-addr=0.0.0.0:8080 "$REPO"
