"""Astrago 워크로드 점검 스크립트 (Text-Segmented-Image용).

wearable-research/code/astrago_image/gpu_check.py 를 이 프로젝트에 맞게 고친 것.
학습 벤치마크 대신, 우리가 올릴 모델(Qwen2.5-VL-7B, SAM 3, SD 1.5)이 들어갈지와
HF 캐시·데이터 경로·gated model 접근을 확인한다.

사용법 (워크로드 터미널에서):
    python /opt/tools/gpu_check.py                    # WS=/data/reasonseg 기준
    python /opt/tools/gpu_check.py --ws /data/reasonseg    # 데이터셋 마운트 경로 지정
    python /opt/tools/gpu_check.py --allow-cpu        # GPU 없이 스크립트 동작만 확인
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request

ok, warn, fail = "[OK]  ", "[WARN]", "[FAIL]"
results = []

# 대략적인 GPU 메모리 (weights + 여유). 실제 측정값이 아니라 판단 기준.
NEED_GIB = {
    "Qwen2.5-VL-7B bf16 (rewrite)": 18,
    "SAM 3 (A/B mask)": 6,
    "SD 1.5 fp16 (C heatmap)": 5,
}


def report(status, msg):
    results.append(status)
    print(f"{status} {msg}", flush=True)


def section(title):
    print(f"\n=== {title} ===", flush=True)


def bench_matmul(torch, dev, dtype, n, iters):
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(3):
        a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return 2 * n ** 3 / ((time.perf_counter() - t) / iters) / 1e12  # TFLOPS


def check_gpu(allow_cpu):
    import torch

    section("환경")
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CUDA build {torch.version.cuda} "
          f"| cuDNN {torch.backends.cudnn.version()}")
    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "n/a"
    print(f"CPU cores visible: {os.cpu_count()} | sched affinity: {aff} "
          f"| OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '(없음)')}")
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
        print("nvidia-smi -L:\n  " + out.replace("\n", "\n  "))
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip().splitlines()
        if drv:
            print(f"driver: {drv[0]}  (torch CUDA 12.8 wheel은 driver 525 이상이면 minor version 호환으로 동작)")
    else:
        print("nvidia-smi 없음 (컨테이너에 GPU가 붙지 않았거나 드라이버가 주입되지 않음)")

    section("GPU")
    if not torch.cuda.is_available():
        if not allow_cpu:
            report(fail, "CUDA를 쓸 수 없습니다. 워크로드 생성 시 GPU(MIG) 선택 토글을 켰는지 확인하세요.")
            return
        report(warn, "CUDA 없음: --allow-cpu 모드로 나머지만 점검합니다")
        dev = torch.device("cpu")
        free_gib = None
    else:
        report(ok, f"torch.cuda.is_available() = True, device_count = {torch.cuda.device_count()}")
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        free_gib = free / 2 ** 30
        print(f"  cuda:0 {p.name} | SM {p.major}.{p.minor} | mem free {free_gib:.1f} / {total / 2 ** 30:.1f} GiB")
        bf16 = torch.cuda.is_bf16_supported()
        report(ok if bf16 else warn, f"bf16 지원: {bf16}"
               + ("" if bf16 else " → rewrite.dtype=float16 (필요하면 rewrite.quantization=4bit)"))
        dev = torch.device("cuda:0")

    if free_gib is not None:
        section("모델이 들어가는지 (대략)")
        for name, need in NEED_GIB.items():
            report(ok if free_gib >= need else warn, f"{name}: 약 {need} GiB 필요")
        total_need = sum(NEED_GIB.values())
        if free_gib >= total_need:
            print(f"  세 모델을 동시에 올려도 됨 (합 약 {total_need} GiB) → tmux 창 여러 개로 병렬 실행 가능")
        else:
            print(f"  합 약 {total_need} GiB > 여유 {free_gib:.0f} GiB → 단계별로 하나씩 실행")

    section("행렬곱 속도 (TFLOPS)")
    n, iters = (2048, 5) if dev.type == "cpu" else (8192, 20)
    print(f"  fp32 : {bench_matmul(torch, dev, torch.float32, n, iters):7.2f}")
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        print(f"  bf16 : {bench_matmul(torch, dev, torch.bfloat16, n, iters):7.2f}")


def check_storage(ws):
    section("데이터셋 경로 (워크로드를 지워도 남는 곳)")
    if not os.path.isdir(ws):
        report(warn, f"{ws} 경로가 없습니다. 워크로드의 데이터셋 Mount Path와 --ws(또는 WS)를 맞추세요.")
        return
    print(f"  {ws} 내용 (최대 10개): {sorted(os.listdir(ws))[:10]}")
    probe = os.path.join(ws, ".astrago_write_test")
    try:
        with open(probe, "wb") as f:
            f.write(os.urandom(16 * 2 ** 20))
        os.remove(probe)
        report(ok, "읽기/쓰기 가능")
    except OSError as e:
        report(warn, f"쓰기 실패: {e} (읽기 전용 마운트일 수 있음)")
    free = shutil.disk_usage(ws).free / 2 ** 30
    # HF 모델 약 25 GB + venv 2개 약 10 GB + ReasonSeg zip/풀린 것 약 3 GB + 결과
    report(ok if free >= 50 else warn, f"여유 공간 {free:.0f} GiB (모델·venv·데이터에 약 40 GiB 필요)")

    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    on_ws = os.path.abspath(hf_home).startswith(os.path.abspath(ws))
    report(ok if on_ws else warn, f"HF_HOME = {hf_home}"
           + ("" if on_ws else "  → 워크로드를 지우면 받은 모델이 사라짐. `source astrago/env.sh` 먼저"))


def check_network():
    section("인터넷")
    for url in ["https://huggingface.co", "https://github.com", "https://drive.google.com"]:
        try:
            urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15)
            report(ok, url)
        except Exception as e:  # noqa: BLE001
            report(warn, f"{url}: {e}")


def check_hf():
    section("Hugging Face")
    try:
        from huggingface_hub import auth_check, get_token
    except ImportError:
        report(warn, "huggingface_hub 없음 (이미지에는 들어 있음)")
        return
    if not get_token():
        report(warn, "HF 토큰 없음 → `hf auth login` (facebook/sam3 는 gated)")
        return
    for repo in ["facebook/sam3", "Qwen/Qwen2.5-VL-7B-Instruct", "stable-diffusion-v1-5/stable-diffusion-v1-5"]:
        try:
            auth_check(repo)
            report(ok, f"{repo} 접근 가능")
        except Exception as e:  # noqa: BLE001
            report(warn, f"{repo}: {type(e).__name__} (gated면 HF 웹에서 접근 승인 먼저)")


def check_packages():
    section("패키지 (현재 python)")
    for mod in ["transformers", "sam3", "diffusers", "daam", "cv2", "pandas"]:
        try:
            m = __import__(mod)
            print(f"  {mod:13s} {getattr(m, '__version__', 'ok')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod:13s} 없음 ({type(e).__name__})")
    sam3_ref = "/opt/tsi/SAM3_REF"
    if os.path.exists(sam3_ref):
        print(f"  sam3 commit   {open(sam3_ref).read().strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=os.environ.get("WS", "/data/reasonseg"), help="데이터셋 Mount Path")
    ap.add_argument("--allow-cpu", action="store_true", help="GPU 없이 스크립트 동작만 확인")
    ap.add_argument("--offline", action="store_true", help="인터넷·HF 점검 건너뛰기")
    a = ap.parse_args()

    check_gpu(a.allow_cpu)
    check_storage(a.ws)
    if not a.offline:
        check_network()
        check_hf()
    check_packages()

    section("요약")
    print(f"OK {results.count(ok)} | WARN {results.count(warn)} | FAIL {results.count(fail)}")
    sys.exit(1 if fail in results else 0)


if __name__ == "__main__":
    main()
