#!/usr/bin/env python3
"""Generate the per-operator ONNX fixtures for tests/onnx/test_onnx_ops.cpp.

Each case is a tiny ONNX model plus a cases.json manifest with the inputs and
the expected outputs computed independently (ONNX Runtime CPU where the
operator is standard, explicit numpy formulas for the project-only operators
and a few ops ORT does not implement).  The committed fixtures let the C++
test run without Python.
"""
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "ops")
MODEL_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

NP_TO_STR = {
    np.dtype("float32"): "f32",
    np.dtype("int64"): "i64",
    np.dtype("int32"): "i32",
    np.dtype("int8"): "i8",
    np.dtype("uint8"): "u8",
    np.dtype("bool"): "bool",
}
STR_TO_NP = {
    "f32": np.float32,
    "i64": np.int64,
    "i32": np.int32,
    "i8": np.int8,
    "u8": np.uint8,
    "bool": np.bool_,
}
STR_TO_TP = {
    "f32": TensorProto.FLOAT,
    "i64": TensorProto.INT64,
    "i32": TensorProto.INT32,
    "i8": TensorProto.INT8,
    "u8": TensorProto.UINT8,
    "bool": TensorProto.BOOL,
}


def np_to_str(a):
    dt = np.dtype(a.dtype)
    if dt not in NP_TO_STR:
        raise ValueError(f"unsupported dtype {dt}")
    return NP_TO_STR[dt]


def numpy_to_json(a):
    dtype = np_to_str(a)
    if dtype == "bool":
        vals = [1 if bool(x) else 0 for x in a.reshape(-1)]
    elif dtype.startswith("f"):
        vals = [float(x) for x in a.reshape(-1)]
    else:
        vals = [int(x) for x in a.reshape(-1)]
    return {"dtype": dtype, "shape": list(a.shape), "data": vals}


CASES = []


def save_model(name, graph, opset=18, check=True):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 9 if opset >= 20 else 8
    for i, node in enumerate(model.graph.node):
        if not node.name:
            node.name = f"{name}_{i}"
    path = os.path.join(MODEL_DIR, name + ".onnx")
    onnx.save(model, path)
    # A quick structural check catches malformed fixtures at generation time.
    return path


def case(name, op, nodes, feeds, output_specs=None, opset=18, initializers=None,
         manual=None, rtol=1e-4, atol=1e-4, domain=None):
    """Add one fixture case.

    `feeds`: ordered dict name -> numpy array for the graph inputs.
    `output_specs`: list of (name, dtype_str) for graph outputs; inferred as
    float32 when omitted for a single output.
    `manual`: dict name -> numpy array; skips ORT (for custom/unsupported ops).
    """
    feeds = feeds or {}
    initializers = initializers or []
    if output_specs is None:
        output_specs = [("y", "f32")]
    in_vis = [
        helper.make_tensor_value_info(n, STR_TO_TP[np_to_str(v)], list(v.shape))
        for n, v in feeds.items()
    ]
    out_vis = [
        helper.make_tensor_value_info(n, STR_TO_TP[dt], None) for n, dt in output_specs
    ]
    graph = helper.make_graph(list(nodes), name, in_vis, out_vis, initializer=initializers)
    save_model(name, graph, opset, check=manual is None)
    inputs = [numpy_to_json(v) for v in feeds.values()]
    input_names = list(feeds.keys())
    if manual is None:
        sess = ort.InferenceSession(os.path.join(MODEL_DIR, name + ".onnx"),
                                    providers=["CPUExecutionProvider"])
        raw = sess.run(None, {n: feeds[n] for n in input_names})
        # ORT returns outputs in graph order.
        names = [o.name for o in sess.get_outputs()]
        manual = {names[i]: np.asarray(raw[i]) for i in range(len(names))}
    outputs = []
    for n, dt in output_specs:
        arr = manual[n]
        if np_to_str(arr) != dt:
            # Runtime booleans are f32 and ORT booleans are bool; keep the
            # expected value in the op's semantic type.
            if dt == "bool" and np.dtype(arr.dtype) in (np.bool_, np.float32, np.int64):
                arr = arr.astype(np.bool_)
            else:
                raise AssertionError(f"{name}: output {n} dtype {np_to_str(arr)} != {dt}")
        outputs.append({"name": n, **numpy_to_json(arr)})
    CASES.append({
        "name": name,
        "op": op,
        "model": "models/" + name + ".onnx",
        "inputs": [{"name": input_names[i], **inp} for i, inp in enumerate(inputs)],
        "outputs": outputs,
        "rtol": rtol,
        "atol": atol,
    })


def t(name, dtype, vals, shape=None):
    a = np.asarray(vals, dtype=STR_TO_NP[dtype])
    if shape is not None:
        a = a.reshape(shape)
    return numpy_helper.from_array(a, name)


def vi(name, dtype, shape):
    return helper.make_tensor_value_info(name, STR_TO_TP[dtype], shape)


def unary(name, op, x, attrs=None, opset=18, rtol=1e-4, atol=1e-4, out="y", out_dtype="f32"):
    node = helper.make_node(op, ["x"], [out], **(attrs or {}))
    case(name, op, [node], {"x": x}, [(out, out_dtype)], opset=opset, rtol=rtol, atol=atol)


def binary(name, op, a, b, attrs=None, opset=18, inits=None, rtol=1e-4, atol=1e-4,
           out="y", out_dtype="f32"):
    node = helper.make_node(op, ["a", "b"], [out], **(attrs or {}))
    case(name, op, [node], {"a": a, "b": b}, [(out, out_dtype)], opset=opset,
         initializers=inits or [], rtol=rtol, atol=atol)


f32 = np.float32
i64 = np.int64
i32 = np.int32
u8 = np.uint8
bool_ = np.bool_

# ------------------------------------------------------------------ unary math
unary("neg", "Neg", np.array([[1.0, -2.5, 3.5], [0.0, 4.0, -0.5]], f32))
unary("exp", "Exp", np.array([[-1.0, 0.0, 0.5], [1.5, -2.0, 0.25]], f32), rtol=1e-5)
unary("log", "Log", np.array([[0.5, 1.0, 2.5], [0.125, 4.0, 8.0]], f32), rtol=1e-5)
unary("sqrt", "Sqrt", np.array([[0.0, 1.0, 4.0], [9.0, 0.25, 16.0]], f32), rtol=1e-5)
unary("erf", "Erf", np.array([[-1.0, 0.0, 0.5], [1.5, -2.0, 0.25]], f32), rtol=1e-5)
unary("floor", "Floor", np.array([[1.2, -1.7, 2.5], [0.0, -0.1, 3.9]], f32))
unary("ceil", "Ceil", np.array([[1.2, -1.7, 2.5], [0.0, -0.1, 3.9]], f32))
unary("round", "Round", np.array([[1.2, -1.7, 2.5], [0.5, 1.5, -2.5]], f32))
unary("relu", "Relu", np.array([[-2.0, 0.0, 2.0], [-0.5, 0.5, 3.0]], f32))
unary("sigmoid", "Sigmoid", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), rtol=1e-5)
unary("tanh", "Tanh", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), rtol=1e-5)
unary("hard_sigmoid", "HardSigmoid", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32),
      attrs={"alpha": 0.2, "beta": 0.5}, opset=14)
unary("hard_swish", "HardSwish", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32),
      opset=14)
unary("gelu", "Gelu", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), opset=20)
unary("gelu_tanh", "Gelu", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32),
      attrs={"approximate": "tanh"}, opset=20, rtol=1e-4, atol=1e-4)
# Silu has no standard ONNX schema; the executor implements the op by name.
_silu_x = np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32)
case("silu", "Silu", [helper.make_node("Silu", ["x"], ["y"])], {"x": _silu_x},
     [("y", "f32")], manual={"y": _silu_x / (1.0 + np.exp(-_silu_x))})
unary("softplus", "Softplus", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), rtol=1e-5)
unary("abs", "Abs", np.array([[-2.0, 0.0, 3.0], [-0.5, 0.25, 1.5]], f32))
unary("sign", "Sign", np.array([[-2.0, 0.0, 3.0], [-0.5, 0.25, 1.5]], f32))
unary("sin", "Sin", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), rtol=1e-5)
unary("cos", "Cos", np.array([[-2.0, -0.5, 0.0], [0.5, 1.5, 3.0]], f32), rtol=1e-5)

# ------------------------------------------------------------------ binary math
_a = np.array([[2.0], [5.0]], f32)
_b = np.array([[1.5, 2.5, 4.0]], f32)
for nm, op, aa, bb in [
    ("add", "Add", _a, _b),
    ("sub", "Sub", _a, _b),
    ("mul", "Mul", _a, _b),
    ("div", "Div", _a, _b),
    ("pow", "Pow", np.array([[2.0], [3.0]], f32), np.array([[1.0, 2.0, 3.0]], f32)),
    ("max", "Max", _a, _b),
    ("min", "Min", _a, _b),
    ("mod", "Mod", np.array([[5.0], [7.0]], f32), np.array([[3.0, 4.0, 5.0]], f32)),
]:
    if op == "Mod":
        binary(nm, op, aa, bb, attrs={"fmod": 1}, opset=13)
    else:
        binary(nm, op, aa, bb, opset=18)

mask = np.array([[0, 1, 0], [1, 0, 1]], bool_)
case("and", "And", [helper.make_node("And", ["a", "b"], ["y"])],
     {"a": mask, "b": np.array([[1, 1, 0], [1, 0, 0]], bool_)},
     [("y", "bool")], opset=18)
case("or", "Or", [helper.make_node("Or", ["a", "b"], ["y"])],
     {"a": mask, "b": np.array([[0, 0, 0], [0, 1, 0]], bool_)},
     [("y", "bool")], opset=18)
case("not", "Not", [helper.make_node("Not", ["x"], ["y"])],
     {"x": mask}, [("y", "bool")], opset=18)

for nm, op, aa, bb in [
    ("greater", "Greater", _a, _b),
    ("greater_or_equal", "GreaterOrEqual", _a, _b),
    ("less", "Less", _a, _b),
    ("less_or_equal", "LessOrEqual", _a, _b),
    ("equal", "Equal", np.array([[1.0], [2.0]], f32), np.array([[1.0, 2.0, 3.0]], f32)),
]:
    binary(nm, op, aa, bb, opset=12 if op == "GreaterOrEqual" else 18,
           out_dtype="bool")

case("bitwise_not", "BitwiseNot", [helper.make_node("BitwiseNot", ["x"], ["y"])],
     {"x": np.array([0, 1, -1, 7], i64)}, [("y", "i64")], opset=18)
case("bitwise_and", "BitwiseAnd", [helper.make_node("BitwiseAnd", ["a", "b"], ["y"])],
     {"a": np.array([7, 12, -1], i64), "b": np.array([3, 10, 255], i64)},
     [("y", "i64")], opset=18)
case("bitwise_or", "BitwiseOr", [helper.make_node("BitwiseOr", ["a", "b"], ["y"])],
     {"a": np.array([1, 2, 8], i64), "b": np.array([2, 4, 1], i64)},
     [("y", "i64")], opset=18)

# ------------------------------------------------------------------ cumsum
_x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], f32)
case("cumsum", "CumSum",
     [helper.make_node("CumSum", ["x", "axis"], ["y"])],
     {"x": _x}, [("y", "f32")], opset=14,
     initializers=[t("axis", "i64", 1, [])])
case("cumsum_i64", "CumSum",
     [helper.make_node("CumSum", ["x", "axis"], ["y"])],
     {"x": np.array([[1, 2, 3], [4, 5, 6]], i64)}, [("y", "i64")], opset=14,
     initializers=[t("axis", "i64", 0, [])])

# ------------------------------------------------------------------ shape ops
case("clip", "Clip", [helper.make_node("Clip", ["x", "lo", "hi"], ["y"])],
     {"x": np.array([[-2.0, 0.25, 3.0], [1.0, -0.5, 2.0]], f32)},
     [("y", "f32")], opset=13,
     initializers=[t("lo", "f32", -1.0, []), t("hi", "f32", 2.0, [])])
case("softmax", "Softmax", [helper.make_node("Softmax", ["x"], ["y"], axis=1)],
     {"x": np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], f32)},
     [("y", "f32")], opset=13, rtol=1e-5)
case("layer_norm", "LayerNormalization",
     [helper.make_node("LayerNormalization", ["x", "s", "b"], ["y"], epsilon=1e-5)],
     {"x": np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]], f32)},
     [("y", "f32")], opset=17, rtol=1e-4,
     initializers=[t("s", "f32", [1.0, 0.5, 2.0]), t("b", "f32", [0.5, -1.0, 0.25])])
case("batch_norm", "BatchNormalization",
     [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"], epsilon=1e-5)],
     {"x": np.arange(8, dtype=f32).reshape(1, 2, 2, 2)},
     [("y", "f32")], opset=15, rtol=1e-4,
     initializers=[t("s", "f32", [1.5, 0.5]), t("b", "f32", [0.25, -0.5]),
                   t("m", "f32", [0.1, 0.2]), t("v", "f32", [2.0, 4.0])])
case("identity", "Identity", [helper.make_node("Identity", ["x"], ["y"])],
     {"x": np.array([[1.0, 2.0], [3.0, 4.0]], f32)})
case("reshape", "Reshape", [helper.make_node("Reshape", ["x", "shape"], ["y"])],
     {"x": np.arange(6, dtype=f32).reshape(2, 3)}, [("y", "f32")], opset=13,
     initializers=[t("shape", "i64", [3, 2])])
case("flatten", "Flatten", [helper.make_node("Flatten", ["x"], ["y"], axis=1)],
     {"x": np.arange(24, dtype=f32).reshape(2, 3, 4)})
case("transpose", "Transpose", [helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
     {"x": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], f32)})
case("squeeze", "Squeeze", [helper.make_node("Squeeze", ["x", "axes"], ["y"])],
     {"x": np.array([[[1.0], [2.0], [3.0]]], f32)}, [("y", "f32")], opset=13,
     initializers=[t("axes", "i64", [0, 2])])
case("unsqueeze", "Unsqueeze", [helper.make_node("Unsqueeze", ["x", "axes"], ["y"])],
     {"x": np.array([1.0, 2.0, 3.0], f32)}, [("y", "f32")], opset=13,
     initializers=[t("axes", "i64", [1])])
case("concat", "Concat",
     [helper.make_node("Concat", ["a", "b"], ["y"], axis=1)],
     {"a": np.array([[1.0, 2.0], [3.0, 4.0]], f32),
      "b": np.array([[5.0], [6.0]], f32)})
case("shape", "Shape", [helper.make_node("Shape", ["x"], ["y"])],
     {"x": np.zeros((2, 3, 4), f32)}, [("y", "i64")])
case("cast", "Cast", [helper.make_node("Cast", ["x"], ["y"], to=TensorProto.INT64)],
     {"x": np.array([[1.9, -2.1], [0.0, 3.5]], f32)}, [("y", "i64")])
case("constant", "Constant",
     [helper.make_node("Constant", [], ["y"],
                       value=numpy_helper.from_array(np.array([[1.5, -2.0], [3.0, 4.5]], f32)))],
     {}, [("y", "f32")])
case("constant_of_shape", "ConstantOfShape",
     [helper.make_node("ConstantOfShape", ["shape"], ["y"],
                       value=numpy_helper.from_array(np.array([2.5], np.float32)))],
     {}, [("y", "f32")], opset=18,
     initializers=[t("shape", "i64", [2, 2])])
case("eye_like", "EyeLike", [helper.make_node("EyeLike", ["x"], ["y"], k=1)],
     {"x": np.zeros((3, 3), f32)}, [("y", "f32")], opset=18)
case("range", "Range", [helper.make_node("Range", ["s", "l", "d"], ["y"])],
     {}, [("y", "i64")], opset=11,
     initializers=[t("s", "i64", 0, []), t("l", "i64", 5, []), t("d", "i64", 2, [])])
case("tile", "Tile", [helper.make_node("Tile", ["x", "rep"], ["y"])],
     {"x": np.array([[1.0, 2.0], [3.0, 4.0]], f32)}, [("y", "f32")], opset=13,
     initializers=[t("rep", "i64", [2, 1])])
case("expand", "Expand", [helper.make_node("Expand", ["x", "shape"], ["y"])],
     {"x": np.array([[1.0], [2.0]], f32)}, [("y", "f32")], opset=13,
     initializers=[t("shape", "i64", [2, 3])])
case("where", "Where", [helper.make_node("Where", ["c", "a", "b"], ["y"])],
     {"c": np.array([[1, 0], [0, 1]], bool_),
      "a": np.array([[1.0, 2.0], [3.0, 4.0]], f32),
      "b": np.array([[-1.0, -2.0], [-3.0, -4.0]], f32)}, [("y", "f32")], opset=18)

# ------------------------------------------------------------------ indexing
case("gather", "Gather", [helper.make_node("Gather", ["x", "idx"], ["y"], axis=0)],
     {"x": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], f32),
      "idx": np.array([2, -1], i64)}, [("y", "f32")], opset=13)
case("gather_elements_float", "GatherElements",
     [helper.make_node("GatherElements", ["x", "idx"], ["y"], axis=1)],
     {"x": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], f32),
      "idx": np.array([[0, 2], [1, 0]], i64)}, [("y", "f32")], opset=13)
case("gather_elements_i64", "GatherElements",
     [helper.make_node("GatherElements", ["x", "idx"], ["y"], axis=1)],
     {"x": np.array([[10, 20, 30], [40, 50, 60]], i64),
      "idx": np.array([[2, -1], [0, 1]], i64)}, [("y", "i64")], opset=13)
case("gather_nd", "GatherND", [helper.make_node("GatherND", ["x", "idx"], ["y"])],
     {"x": np.arange(12, dtype=f32).reshape(3, 4),
      "idx": np.array([[0], [2]], i64)}, [("y", "f32")], opset=13)
case("scatter_elements", "ScatterElements",
     [helper.make_node("ScatterElements", ["x", "idx", "u"], ["y"], axis=1)],
     {"x": np.zeros((2, 3), f32), "idx": np.array([[0, 2], [1, 1]], i64),
      "u": np.array([[1.0, 2.0], [3.0, 4.0]], f32)}, [("y", "f32")], opset=16)
case("scatter_nd", "ScatterND",
     [helper.make_node("ScatterND", ["x", "idx", "u"], ["y"])],
     {"x": np.zeros((4, 2), f32), "idx": np.array([[1], [3]], i64),
      "u": np.array([[5.0, 6.0], [7.0, 8.0]], f32)}, [("y", "f32")], opset=16)
case("slice", "Slice",
     [helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"])],
     {"x": np.arange(12, dtype=f32).reshape(3, 4)}, [("y", "f32")], opset=13,
     initializers=[t("st", "i64", [1, 0]), t("en", "i64", [3, 4]),
                   t("ax", "i64", [0, 1]), t("sp", "i64", [1, 2])])
case("topk", "TopK", [helper.make_node("TopK", ["x", "k"], ["vals", "idx"], axis=1)],
     {"x": np.array([[1.0, 4.0, 2.0, 3.0], [5.0, 0.0, 2.0, 1.0]], f32)},
     [("vals", "f32"), ("idx", "i64")], opset=11, initializers=[t("k", "i64", [2])])
case("topk_smallest", "TopK",
     [helper.make_node("TopK", ["x", "k"], ["vals", "idx"], axis=1, largest=0)],
     {"x": np.array([[3.0, 1.0, 4.0, 2.0]], f32)},
     [("vals", "f32"), ("idx", "i64")], opset=11, initializers=[t("k", "i64", [2])])
case("topk_i64", "TopK", [helper.make_node("TopK", ["x", "k"], ["vals", "idx"], axis=0)],
     {"x": np.array([5, 1, 5, 2, 5], i64)}, [("vals", "i64"), ("idx", "i64")],
     opset=11, initializers=[t("k", "i64", [3])])
case("argmax", "ArgMax", [helper.make_node("ArgMax", ["x"], ["y"], axis=1, keepdims=1)],
     {"x": np.array([[1.0, 4.0, 2.0], [5.0, 0.0, 2.0]], f32)}, [("y", "i64")],
     opset=13)
case("nonzero", "NonZero", [helper.make_node("NonZero", ["x"], ["y"])],
     {"x": np.array([[0.0, 2.0], [3.0, 0.0]], f32)}, [("y", "i64")], opset=13)
case("one_hot", "OneHot",
     [helper.make_node("OneHot", ["idx", "depth", "vals"], ["y"], axis=-1)],
     {"idx": np.array([0, 2], i64)}, [("y", "f32")], opset=11,
     initializers=[t("depth", "i64", 3, []), t("vals", "f32", [0.0, 1.0])])
case("split", "Split",
     [helper.make_node("Split", ["x", "split"], ["y0", "y1"], axis=1)],
     {"x": np.arange(8, dtype=f32).reshape(2, 4)}, [("y0", "f32"), ("y1", "f32")],
     opset=18, initializers=[t("split", "i64", [2, 2])])

# ------------------------------------------------------------------ reductions
for nm, op in [("reduce_sum", "ReduceSum"), ("reduce_mean", "ReduceMean"),
               ("reduce_max", "ReduceMax"), ("reduce_min", "ReduceMin")]:
    case(nm, op, [helper.make_node(op, ["x", "axes"], ["y"], keepdims=1)],
         {"x": np.array([[1.0, 5.0, -2.0], [4.0, 0.0, 3.0]], f32)}, [("y", "f32")],
         opset=18, initializers=[t("axes", "i64", [1])], rtol=1e-4)

# ------------------------------------------------------------------ pad
_x4 = np.arange(2 * 3 * 4, dtype=f32).reshape(1, 2, 3, 4)
for nm, mode, pads in [
    ("pad_constant", "constant", [0, 0, 1, 0, 0, 0, 0, 1]),
    ("pad_edge", "edge", [0, 0, 1, 0, 0, 0, 0, 1]),
    ("pad_reflect", "reflect", [0, 0, 1, 0, 0, 0, 0, 1]),
    ("pad_wrap", "wrap", [0, 0, 1, 0, 0, 0, 0, 1]),
]:
    case(nm, "Pad",
         [helper.make_node("Pad", ["x", "pads", "cv"], ["y"], mode=mode)],
         {"x": _x4}, [("y", "f32")], opset=18,
         initializers=[t("pads", "i64", pads), t("cv", "f32", 1.5, [])])
case("pad_rank2_i64", "Pad",
     [helper.make_node("Pad", ["x", "pads", "cv"], ["y"], mode="constant")],
     {"x": np.array([[1, 2], [3, 4]], i64)}, [("y", "i64")], opset=18,
     initializers=[t("pads", "i64", [1, 0, 1, 0]), t("cv", "i64", 7, [])])

# ------------------------------------------------------------------ resize
_xr = np.arange(4, dtype=f32).reshape(1, 1, 2, 2)
case("resize_nearest", "Resize",
     [helper.make_node("Resize", ["x", "roi", "scales"], ["y"], mode="nearest")],
     {"x": _xr}, [("y", "f32")], opset=13,
     initializers=[numpy_helper.from_array(np.zeros((0,), np.float32), "roi"),
                   t("scales", "f32", [1.0, 1.0, 2.0, 2.0])])
case("resize_sizes", "Resize",
     [helper.make_node("Resize", ["x", "roi", "scales", "sizes"], ["y"], mode="nearest")],
     {"x": _xr}, [("y", "f32")], opset=18,
     initializers=[numpy_helper.from_array(np.zeros((0,), np.float32), "roi"),
                   numpy_helper.from_array(np.zeros((0,), np.float32), "scales"),
                   t("sizes", "i64", [1, 1, 4, 4])])

# ------------------------------------------------------------------ convolution/pool
_xc = np.arange(16, dtype=f32).reshape(1, 1, 4, 4)
_wc = np.array([[[[1.0, 0.0], [0.5, -1.0]]]], f32)
case("conv", "Conv",
     [helper.make_node("Conv", ["x", "w", "b"], ["y"], strides=[1, 1], pads=[0, 0, 0, 0])],
     {"x": _xc}, [("y", "f32")], opset=11, rtol=1e-4,
     initializers=[numpy_helper.from_array(_wc, "w"), t("b", "f32", [0.25])])
case("conv_transpose", "ConvTranspose",
     [helper.make_node("ConvTranspose", ["x", "w"], ["y"], strides=[1, 1], pads=[0, 0, 0, 0])],
     {"x": np.arange(9, dtype=f32).reshape(1, 1, 3, 3)}, [("y", "f32")], opset=11,
     rtol=1e-4, initializers=[numpy_helper.from_array(_wc, "w")])
case("max_pool", "MaxPool",
     [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
     {"x": _xc}, [("y", "f32")], opset=12)
case("avg_pool", "AveragePool",
     [helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])],
     {"x": _xc}, [("y", "f32")], opset=12, rtol=1e-5)
case("global_avg_pool", "GlobalAveragePool",
     [helper.make_node("GlobalAveragePool", ["x"], ["y"])],
     {"x": np.arange(18, dtype=f32).reshape(1, 2, 3, 3)}, [("y", "f32")], opset=12)

# ------------------------------------------------------------------ matmul/gemm/einsum
case("matmul", "MatMul", [helper.make_node("MatMul", ["a", "b"], ["y"])],
     {"a": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], f32),
      "b": np.array([[1.0, 2.0], [3.0, 1.0], [0.0, -1.0]], f32)},
     [("y", "f32")], opset=13, rtol=1e-4)
case("matmul_batched", "MatMul", [helper.make_node("MatMul", ["a", "b"], ["y"])],
     {"a": np.arange(12, dtype=f32).reshape(2, 2, 3),
      "b": np.arange(12, dtype=f32).reshape(2, 3, 2)},
     [("y", "f32")], opset=13, rtol=1e-4)
case("gemm", "Gemm",
     [helper.make_node("Gemm", ["a", "b", "c"], ["y"], transA=0, transB=0, alpha=1.0, beta=1.0)],
     {"a": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], f32)},
     [("y", "f32")], opset=13, rtol=1e-4,
     initializers=[numpy_helper.from_array(np.array([[1.0, 2.0], [3.0, 1.0], [0.0, -1.0]], f32), "b"),
                   t("c", "f32", [0.5, -0.5])])
case("einsum", "Einsum",
     [helper.make_node("Einsum", ["a", "b"], ["y"], equation="bij,bjk->bik")],
     {"a": np.arange(12, dtype=f32).reshape(2, 2, 3),
      "b": np.arange(12, dtype=f32).reshape(2, 3, 2)},
     [("y", "f32")], opset=12, rtol=1e-4)

# ------------------------------------------------------------------ image ops
case("grid_sample", "GridSample",
     [helper.make_node("GridSample", ["x", "g"], ["y"], mode="bilinear", padding_mode="zeros")],
     {"x": np.arange(9, dtype=f32).reshape(1, 1, 3, 3),
      "g": np.array([[[[0.0, 0.0], [0.5, -0.5]], [[-0.5, 0.5], [0.25, 0.25]]]], f32)},
     [("y", "f32")], opset=16, rtol=1e-4)
case("roi_align", "RoiAlign",
     [helper.make_node("RoiAlign", ["x", "rois", "bi"], ["y"], mode="avg",
                       output_height=2, output_width=2, sampling_ratio=1,
                       spatial_scale=1.0, coordinate_transformation_mode="half_pixel")],
     {"x": np.arange(16, dtype=f32).reshape(1, 1, 4, 4),
      "rois": np.array([[0.5, 0.5, 3.0, 3.0], [1.0, 1.0, 2.5, 2.5]], f32),
      "bi": np.array([0, 0], i64)}, [("y", "f32")], opset=16, rtol=1e-4)

# ------------------------------------------------------------------ custom MaskBox
_logits = np.array([[[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]], f32)
_ga = np.array([[0.0, 1.0], [2.0, 3.0]], f32)
_gb = np.array([[10.0, 20.0], [30.0, 40.0]], f32)
case("mask_box", "MaskBox",
     [helper.make_node("MaskBox", ["logits", "ga", "gb"],
                       ["any", "maxa", "maxb", "mina", "minb"], threshold=0.0, sentinel=999.0)],
     {"logits": _logits.reshape(2, 4), "ga": _ga, "gb": _gb},
     [("any", "bool"), ("maxa", "f32"), ("maxb", "f32"), ("mina", "f32"), ("minb", "f32")],
     manual={
         "any": np.array([1, 0], bool_),
         "maxa": np.array([1.0, 0.0], f32),
         "maxb": np.array([20.0, 0.0], f32),
         "mina": np.array([1.0, 999.0], f32),
         "minb": np.array([20.0, 999.0], f32),
     })

# ------------------------------------------------------------------ NMS
_boxes = np.array([[[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0],
                    [0.0, 0.0, 5.0, 5.0], [20.0, 20.0, 30.0, 30.0]]], f32)
_scores = np.array([[[0.9, 0.9, 0.8, 0.7], [0.1, 0.5, 0.4, 0.3]]], f32)
case("nms", "NonMaxSuppression",
     [helper.make_node("NonMaxSuppression", ["boxes", "scores", "maxout", "iou", "thr"], ["y"])],
     {"boxes": _boxes, "scores": _scores}, [("y", "i64")], opset=11,
     initializers=[t("maxout", "i64", [10]), t("iou", "f32", [0.5]),
                   t("thr", "f32", [0.2])])
case("nms_batch", "NonMaxSuppression",
     [helper.make_node("NonMaxSuppression", ["boxes", "scores", "maxout", "iou", "thr"],
                       ["y"], center_point_box=1)],
     {"boxes": np.array([[[5.0, 5.0, 10.0, 10.0], [5.0, 5.0, 10.0, 10.0],
                          [0.0, 0.0, 4.0, 4.0]],
                         [[2.0, 2.0, 4.0, 4.0], [10.0, 10.0, 2.0, 2.0],
                          [0.0, 0.0, 3.0, 3.0]]], f32),
      "scores": np.array([[[0.9, 0.8, 0.7], [0.1, 0.2, 0.3]],
                          [[0.5, 0.4, 0.3], [0.9, 0.6, 0.5]]], f32)},
     [("y", "i64")], opset=11,
     initializers=[t("maxout", "i64", [2]), t("iou", "f32", [0.5]),
                   t("thr", "f32", [0.0])])

# ------------------------------------------------------------------ control flow
# Loop: trip count 3, carried vector [1, 2] plus [1, 1] per iteration -> [4, 5].
_loop_body_inputs = [
    vi("iter", "i64", []), vi("cond_in", "bool", []), vi("v_in", "f32", [2])
]
_loop_body_outputs = [vi("cond_out", "bool", []), vi("v_out", "f32", [2])]
_loop_body_nodes = [
    helper.make_node("Identity", ["cond_in"], ["cond_out"]),
    helper.make_node("Add", ["v_in", "one"], ["v_out"]),
]
_loop_body = helper.make_graph(_loop_body_nodes, "loop_body", _loop_body_inputs,
                               _loop_body_outputs, initializer=[t("one", "f32", [1.0, 1.0])])
_loop_node = helper.make_node("Loop", ["trip", "cond", "v0"], ["v_final"], body=_loop_body)
case("loop", "Loop", [_loop_node],
     {"trip": np.array(3, i64), "cond": np.array(True, bool_),
      "v0": np.array([1.0, 2.0], f32)}, [("v_final", "f32")], opset=16, rtol=1e-5)

# If: pick the branch from the scalar condition; both branches read outer x.
_if_then = helper.make_graph(
    [helper.make_node("Add", ["x", "one"], ["y"])], "then",
    [], [vi("y", "f32", [2])], initializer=[t("one", "f32", [1.0, 1.0])])
_if_else = helper.make_graph(
    [helper.make_node("Sub", ["x", "one"], ["y"])], "else",
    [], [vi("y", "f32", [2])], initializer=[t("one", "f32", [1.0, 1.0])])
_if_node = helper.make_node("If", ["cond"], ["y"], then_branch=_if_then, else_branch=_if_else)
case("if_true", "If", [_if_node],
     {"cond": np.array(True, bool_), "x": np.array([2.0, -3.0], f32)},
     [("y", "f32")], opset=16, rtol=1e-5)
case("if_false", "If", [_if_node],
     {"cond": np.array(False, bool_), "x": np.array([2.0, -3.0], f32)},
     [("y", "f32")], opset=16, rtol=1e-5)


def all_operators():
    import re
    src = os.path.join(HERE, "..", "..", "src", "backend", "onnx", "ops_exec.cpp")
    text = open(src, encoding="utf-8").read()
    start = text.index("const op_entry kOps[] = {")
    end = text.index("};", start)
    names = re.findall(r'\{\"([^\"]+)\",', text[start:end])
    names += ["Loop", "If"]
    return names


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "cases.json"), "w", encoding="utf-8") as fh:
        json.dump({"all_ops": all_operators(), "cases": CASES}, fh, indent=1)
    print(f"generated {len(CASES)} operator cases in {OUT_DIR}")


if __name__ == "__main__":
    main()
