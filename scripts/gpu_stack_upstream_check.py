"""GPU スタックの上流 (torch / ort crate / onnxruntime-gpu / TensorRT) の対応状況を引く．

Colab の NVIDIA ドライバや CUDA の版が変わったときに，maou の依存を
どこまで上げられるかを判断するための材料を集める．開発マシン側で実行する
(ネットワークのみ使い，リポジトリも環境も変更しない)::

    uv run python scripts/gpu_stack_upstream_check.py \\
        --python 313 --cuda-index cu130 --cuda-index cu132

出力:

- torch: download.pytorch.org の各 CUDA index にある torch の版
- ort crate: 最新の版と，その ort-sys が静的リンク用に配る onnxruntime の版・
  linux x86_64 の GPU バリアント (cuda12 / cuda13 など)
- onnxruntime-gpu: 指定版 (既定は ort-sys と同じ minor) が要求する CUDA major
- tensorrt-cuXX: 10 系 / 全体の最新版
- TensorRT の ONNX パーサが受け付ける opset 範囲 (onnx-tensorrt の README)

最後に番兵行 ``CHECK_OK`` を出す．
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from typing import Any

_UA = {"User-Agent": "maou-gpu-stack-check"}


def fetch(url: str) -> str:
    """URL の本文を文字列で返す．"""
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def fetch_json(url: str) -> Any:
    """URL の JSON を返す．"""
    return json.loads(fetch(url))


def version_key(v: str) -> list[int]:
    """版文字列を比較用の整数列にする (数字以外は無視)．"""
    return [int(x) for x in re.findall(r"\d+", v)]


def torch_versions(cuda_index: str, py: str) -> list[str]:
    """指定 CUDA index にある torch (linux x86_64, cpXY) の版を返す．"""
    html = fetch(
        f"https://download.pytorch.org/whl/{cuda_index}/torch/"
    )
    pat = re.compile(
        rf"torch-(\d+\.\d+\.\d+)(?:%2B|\+){cuda_index}-cp{py}-cp{py}-"
        r"manylinux[^\"#<]*x86_64\.whl"
    )
    return sorted(set(pat.findall(html)), key=version_key)


def ort_crate_versions() -> list[str]:
    """ort crate の版を新しい順に返す (pre-release を含む)．"""
    data = fetch_json(
        "https://crates.io/api/v1/crates/ort/versions"
    )
    return [
        v["num"] for v in data["versions"] if not v["yanked"]
    ]


def ort_sys_dist(ort_version: str) -> tuple[str, list[str]]:
    """ort-sys が配る onnxruntime の版と，linux x86_64 のバリアントを返す．

    rc.12 以降は ``build/download/dist.tsv``，それ以前は ``dist.txt`` に
    ``<target>\\t<features>\\t<url>\\t<hash>`` (旧形式は features と target が
    逆順) の形で載っている．
    """
    base = f"https://raw.githubusercontent.com/pykeio/ort/v{ort_version}/ort-sys"
    text = ""
    for path in ("build/download/dist.tsv", "dist.txt"):
        try:
            text = fetch(f"{base}/{path}")
            break
        except OSError:
            continue
    ort_ver = "?"
    variants: list[str] = []
    linux = "x86_64-unknown-linux-gnu"
    for line in text.splitlines():
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        # dist.tsv は target, features の順，旧 dist.txt は features, target の順
        if cols[0] == linux:
            features = cols[1]
        elif cols[1] == linux:
            features = cols[0]
        else:
            continue
        m = re.search(r"ms@(\d+\.\d+\.\d+)", cols[2])
        if m:
            ort_ver = m.group(1)
        variants.append(features)
    return ort_ver, variants


def onnxruntime_gpu_cuda(version: str) -> tuple[str, list[str]]:
    """onnxruntime-gpu の指定版 (minor 指定可) の確定版と CUDA 関連依存を返す．"""
    data = fetch_json(
        "https://pypi.org/pypi/onnxruntime-gpu/json"
    )
    candidates = [
        v
        for v in data["releases"]
        if v == version or v.startswith(version + ".")
    ]
    if not candidates:
        return "(not found)", []
    best = max(candidates, key=version_key)
    info = fetch_json(
        f"https://pypi.org/pypi/onnxruntime-gpu/{best}/json"
    )
    reqs = info["info"].get("requires_dist") or []
    return best, [
        r for r in reqs if "nvidia" in r or "cuda" in r
    ]


def tensorrt_versions(cuda_major: str) -> tuple[str, str]:
    """tensorrt-cuXX の 10 系最新と全体最新を返す．"""
    data = fetch_json(
        f"https://pypi.org/pypi/tensorrt-cu{cuda_major}/json"
    )
    vers = sorted(data["releases"], key=version_key)
    ten = [v for v in vers if v.startswith("10.")]
    return (ten[-1] if ten else "-"), vers[-1]


def trt_parser_opset(trt_version: str) -> str:
    """onnx-tensorrt の docs/operators.md から opset 範囲の 1 文を返す．"""
    mm = ".".join(trt_version.split(".")[:2])
    url = (
        "https://raw.githubusercontent.com/onnx/onnx-tensorrt/"
        f"{mm}-GA/docs/operators.md"
    )
    try:
        text = fetch(url)
    except OSError as e:
        return f"(operators.md not found for {mm}-GA: {e})"
    for line in text.splitlines():
        if "opset" in line.lower() and "range" in line.lower():
            return line.strip()
    return "(opset line not found)"


def main() -> int:
    """上流の対応状況を出力する．"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        default="313",
        help="CPython タグ (例: 312, 313)",
    )
    parser.add_argument(
        "--cuda-index",
        action="append",
        default=None,
        help="調べる PyTorch index (例: cu130)．複数可",
    )
    parser.add_argument(
        "--ort-version",
        default=None,
        help="調べる ort crate の版 (既定: 最新)",
    )
    parser.add_argument(
        "--trt-cuda", default="13", help="tensorrt-cuXX の XX"
    )
    args = parser.parse_args()
    indexes = args.cuda_index or ["cu130", "cu132"]

    print("=== torch (download.pytorch.org)", flush=True)
    for idx in indexes:
        vers = torch_versions(idx, args.python)
        print(f"{idx}: {' '.join(vers[-4:]) or '(none)'}")

    print("\n=== ort crate", flush=True)
    ort_vers = ort_crate_versions()
    print("recent:", " ".join(ort_vers[:5]))
    target = args.ort_version or ort_vers[0]
    ort_core, variants = ort_sys_dist(target)
    print(f"ort {target}: static onnxruntime {ort_core}")
    print(
        "  linux x86_64 variants:",
        ", ".join(v or "none" for v in variants),
    )

    print(
        "\n=== onnxruntime-gpu (ort と同じ minor)", flush=True
    )
    minor = (
        ".".join(ort_core.split(".")[:2])
        if ort_core != "?"
        else ""
    )
    if minor:
        best, cuda_reqs = onnxruntime_gpu_cuda(minor)
        print(f"{minor}.* -> {best}")
        for r in cuda_reqs:
            print("  ", r)

    print(f"\n=== tensorrt-cu{args.trt_cuda}", flush=True)
    latest10, latest = tensorrt_versions(args.trt_cuda)
    print(f"10.x latest: {latest10}   overall latest: {latest}")
    if latest10 != "-":
        print("parser:", trt_parser_opset(latest10))

    print("\nCHECK_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
