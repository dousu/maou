"""Colab VM の GPU ソフトウェアスタックを読み取り専用で調べる．

NVIDIA ドライバ / CUDA toolkit / OS / Python と，torch・onnxruntime・
TensorRT まわりのパッケージ版を一覧にする．各パッケージが Colab イメージに
同梱されていたものか，VM 起動後に (maou の導入などで) 入ったものかを
dist-info の mtime と起動時刻の比較で見分ける．onnxruntime の provider
``.so`` については NEEDED と未解決ライブラリ (``ldd`` の ``not found``) を出す．

何も書き換えないので，学習ジョブが走っている VM に流してもよい
(GPU を使う処理はしない)．使い方 (開発マシン側)::

    colab exec -s <name> --timeout 180 -f scripts/colab_gpu_stack_probe.py

``colab exec`` は引数を渡せないので，``--pip-index`` などの選択肢は
環境変数 ``PROBE_PIP_INDEX=1`` でも有効にできる．最後に番兵行
``PROBE_OK`` を出す．
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import subprocess
import sys
import time
from pathlib import Path

# 版を見たいパッケージ (名前は正規化前の配布名)
WATCHED_PACKAGES: tuple[str, ...] = (
    "maou",
    "torch",
    "torchvision",
    "torchaudio",
    "triton",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxslim",
    "onnxscript",
    "numpy",
    "polars",
    "pyarrow",
    "cuda-toolkit",
    "nvidia-cuda-runtime",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cudnn-cu13",
    "jax",
    "tensorflow",
)

# 最新版を pip index で引くパッケージ
INDEX_PACKAGES: tuple[str, ...] = (
    "torch",
    "onnx",
    "onnxruntime-gpu",
    "tensorrt-cu13",
)

# provider の NEEDED から除く C/C++ ランタイム
_BASE_LIBS = frozenset(
    {
        "libc.so.6",
        "libm.so.6",
        "libdl.so.2",
        "librt.so.1",
        "libpthread.so.0",
        "libgcc_s.so.1",
        "libstdc++.so.6",
        "ld-linux-x86-64.so.2",
    }
)


def sh(cmd: str) -> str:
    """シェルコマンドを実行し，stdout と stderr をつないで返す．"""
    r = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )
    return (r.stdout + r.stderr).strip()


def boot_time() -> float:
    """VM の起動時刻 (epoch 秒) を返す．"""
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    return time.time() - uptime


def section(title: str) -> None:
    """区切り見出しを出す．"""
    print(f"\n=== {title}", flush=True)


def report_system() -> None:
    """ドライバ・CUDA・OS・Python を出す．"""
    section("system")
    print("python", sys.version.replace("\n", " "))
    print(
        sh(
            "nvidia-smi --query-gpu=name,driver_version,compute_cap,"
            "memory.total --format=csv,noheader"
        )
    )
    print(
        "driver CUDA:",
        sh("nvidia-smi | grep -oE 'CUDA Version: [0-9.]+'"),
    )
    print("nvcc:", sh("nvcc --version | tail -1"))
    print("os:", sh("grep PRETTY_NAME /etc/os-release"))
    print("glibc:", sh("ldd --version | head -1"))
    print(
        "cuda dirs:",
        sh("ls -d /usr/local/cuda* 2>&1 | tr '\\n' ' '"),
    )
    print(
        "system libcudnn/libnvinfer:",
        sh(
            "ldconfig -p | grep -oE '(libcudnn|libnvinfer)\\.so\\.[0-9]+' "
            "| sort -u | tr '\\n' ' '"
        ),
    )
    section("GPU processes (read-only)")
    print(
        sh(
            "nvidia-smi --query-compute-apps=pid,used_memory "
            "--format=csv,noheader"
        )
        or "(none)"
    )


def report_packages(boot: float) -> None:
    """パッケージ版と由来 (IMAGE / AFTER_BOOT) を出す．"""
    section(
        "packages (IMAGE = Colab 同梱, AFTER_BOOT = 起動後に導入)"
    )
    watched = {p.lower() for p in WATCHED_PACKAGES}
    rows: list[tuple[str, str, str, str]] = []
    for dist in md.distributions():
        name = str(dist.metadata["Name"]).lower()
        if name not in watched and not name.startswith(
            "tensorrt"
        ):
            continue
        path = getattr(dist, "_path", None)
        origin = "?"
        stamp = ""
        if path is not None:
            mtime = os.path.getmtime(str(path))
            origin = "AFTER_BOOT" if mtime > boot else "IMAGE"
            stamp = time.strftime("%F %T", time.gmtime(mtime))
        rows.append((origin, name, dist.version, stamp))
    for origin, name, version, stamp in sorted(rows):
        print(f"{origin:<10} {name:<28} {version:<20} {stamp}")


def report_torch() -> None:
    """torch の CUDA / cuDNN / 対応アーキテクチャを出す．"""
    section("torch")
    try:
        import torch
    except ImportError as e:
        print("torch not importable:", e)
        return
    print("torch.version.cuda", torch.version.cuda)
    print("cudnn", torch.backends.cudnn.version())
    # CUDA コンテキストを作る呼び出し (get_device_name 等) はしない:
    # 学習中の VM の GPU メモリを kernel が握り続けるため．
    # デバイス名は nvidia-smi の行で分かる
    print("cuda available", torch.cuda.is_available())
    print("arch_list", torch.cuda.get_arch_list())


def report_onnxruntime() -> None:
    """onnxruntime の provider と，provider .so の依存を出す．"""
    section("onnxruntime")
    try:
        import onnxruntime as ort
    except ImportError as e:
        print("onnxruntime not importable:", e)
        return
    print("version", ort.__version__)
    print("providers", ort.get_available_providers())
    try:
        from onnxruntime.capi import build_and_package_info as b

        print("built for CUDA", getattr(b, "cuda_version", "?"))
    except ImportError:
        pass
    capi = Path(ort.__file__).parent / "capi"
    for so in sorted(
        capi.glob("libonnxruntime_providers_*.so")
    ):
        needed = [
            line.split("[", 1)[1].rstrip("]")
            for line in sh(f"readelf -d {so}").splitlines()
            if "(NEEDED)" in line
        ]
        extra = [n for n in needed if n not in _BASE_LIBS]
        missing = [
            line.split("=>")[0].strip()
            for line in sh(f"ldd {so}").splitlines()
            if "not found" in line
        ]
        print(f"{so.name}: NEEDED {' '.join(extra) or '-'}")
        if missing:
            print(f"  unresolved: {' '.join(missing)}")


def report_pip_index() -> None:
    """Colab の pip index にある最新版を出す (ネットワークを使う)．"""
    section("pip index (latest)")
    for pkg in INDEX_PACKAGES:
        print(
            sh(
                f"{sys.executable} -m pip index versions {pkg} "
                "2>/dev/null | head -1"
            )
            or f"{pkg}: (not found)"
        )


def main() -> int:
    """調査を実行して番兵行を出す．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pip-index",
        action="store_true",
        help="pip index で最新版も引く (env PROBE_PIP_INDEX=1 でも可)",
    )
    # colab exec では sys.argv が kernel のものになるので未知の引数は無視する
    args, _ = parser.parse_known_args()
    boot = boot_time()
    print(
        "boot",
        time.strftime("%F %T UTC", time.gmtime(boot)),
        flush=True,
    )
    report_system()
    report_packages(boot)
    report_torch()
    report_onnxruntime()
    if (
        args.pip_index
        or os.environ.get("PROBE_PIP_INDEX") == "1"
    ):
        report_pip_index()
    print("\nPROBE_OK", flush=True)
    return 0


if __name__ == "__main__":
    # colab exec (Jupyter kernel) では sys.exit(0) も SystemExit の表示に
    # なるので，失敗時だけ終了コードを返す
    rc = main()
    if rc:
        sys.exit(rc)
