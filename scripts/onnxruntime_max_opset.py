"""インストール済み onnxruntime が読める ONNX opset / IR version の上限を実測する．

``model_io._ONNX_RUNTIME_MAX_OPSET`` を見直すときに使う．Relu 1 ノードの
モデルを opset × IR の組み合わせで作り，CPU EP で session を作れるかを試す．
調べたい版を ``uv run --with`` で入れて実行する (プロジェクト環境は変えない)::

    uv run --no-project --with onnxruntime==1.31.0 --with onnx \\
        python -I scripts/onnxruntime_max_opset.py

最後に ``MAX_OPSET=<n> MAX_IR=<n>`` と番兵行 ``PROBE_OK`` を出す．
"""

from __future__ import annotations

import sys

import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def loads(opset: int, ir_version: int) -> bool:
    """指定 opset / IR の最小モデルを onnxruntime が読めるかを返す．"""
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "g",
        [
            helper.make_tensor_value_info(
                "x", TensorProto.FLOAT, [1]
            )
        ],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT, [1]
            )
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", opset)],
        ir_version=ir_version,
    )
    try:
        ort.InferenceSession(
            model.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
    except Exception:  # 拒否の種類は問わない
        return False
    return True


def main() -> int:
    """opset と IR の上限を探索して出力する．"""
    print(
        "onnxruntime", ort.__version__, "onnx", onnx.__version__
    )
    max_opset = max(
        (op for op in range(7, 40) if loads(op, 10)), default=0
    )
    max_ir = max(
        (
            ir
            for ir in range(3, 20)
            if loads(min(max_opset, 20), ir)
        ),
        default=0,
    )
    print(f"MAX_OPSET={max_opset} MAX_IR={max_ir}")
    print("PROBE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
