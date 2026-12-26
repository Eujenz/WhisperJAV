"""Shrink an ONNX speech model without the ``onnx`` package: a small protobuf reader/writer and a weight quantiser.

``shrink`` does two things to a float32 model:

  1. every pointwise (kernel 1, group 1) convolution becomes a matrix multiplication. ONNX Runtime's own dynamic int8
     quantisation leaves convolutions in float32, which in a FastConformer is about half of the file;
  2. every matrix multiplication with a constant weight becomes ``com.microsoft.MatMulNBits``: 4-bit weights in blocks,
     each block with the scale that gives the smallest squared error (searched, not just the largest value).

``widen`` turns the result into 8 bits in memory, for speed.

Only the parts of the ONNX format those two steps touch are decoded; every other field is copied byte for byte.
Standard library and numpy only.
"""

from typing import Dict, Iterator, List, Tuple

import numpy as np

FLOAT, UINT8, INT64 = 1, 2, 7  # TensorProto.DataType
_ATTR_INT, _ATTR_INTS = 2, 7   # AttributeProto.AttributeType


# ---------------------------------------------------------------- protobuf
def _varint(buf, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def fields(buf) -> Iterator[Tuple[int, int, object]]:
    """(field number, wire type, value) of a message; length-delimited values are memoryviews."""
    buf = memoryview(buf)
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 2:
            size, pos = _varint(buf, pos)
            if pos + size > end:
                raise ValueError("truncated protobuf message")
            value = buf[pos:pos + size]
            pos += size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = buf[pos:pos + size]
            pos += size
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield number, wire, value


def _enc_varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def put(number: int, value) -> bytes:
    """One encoded field: an int as a varint, bytes or str length-delimited."""
    if isinstance(value, int):
        return _enc_varint(number << 3) + _enc_varint(value)
    if isinstance(value, str):
        value = value.encode("utf-8")
    return _enc_varint(number << 3 | 2) + _enc_varint(len(value)) + bytes(value)


def _signed(value: int) -> int:
    return value - (1 << 64) if value >> 63 else value


# ---------------------------------------------------------------- ONNX messages
def _tensor(raw) -> Tuple[str, List[int], int, object]:
    name, dims, dtype, data = "", [], 0, b""
    for number, wire, value in fields(raw):
        if number == 1:
            if wire == 0:
                dims.append(value)
            else:
                pos = 0
                while pos < len(value):
                    dim, pos = _varint(value, pos)
                    dims.append(dim)
        elif number == 2:
            dtype = value
        elif number == 8:
            name = bytes(value).decode("utf-8")
        elif number in (4, 9):
            data = value
    return name, dims, dtype, data


def make_tensor(name: str, array: np.ndarray) -> bytes:
    dtype = {"float32": FLOAT, "uint8": UINT8, "int64": INT64}[array.dtype.name]
    return b"".join(put(1, int(d)) for d in array.shape) + put(2, dtype) + put(8, name) + put(9, array.tobytes())


def make_node(op: str, inputs, outputs, name: str, attrs: Dict[str, object] = None, domain: str = "") -> bytes:
    out = b"".join(put(1, i) for i in inputs) + b"".join(put(2, o) for o in outputs) + put(3, name) + put(4, op)
    for key, value in (attrs or {}).items():
        if isinstance(value, int):
            out += put(5, put(1, key) + put(3, value) + put(20, _ATTR_INT))
        else:
            out += put(5, put(1, key) + b"".join(put(8, v) for v in value) + put(20, _ATTR_INTS))
    return out + (put(7, domain) if domain else b"")


def make_input(name: str, rank: int) -> bytes:
    """ValueInfoProto of a float32 input or output with ``rank`` free dimensions."""
    dims = b"".join(put(1, put(2, f"{name}_{i}")) for i in range(rank))
    return put(1, name) + put(2, put(1, put(1, FLOAT) + put(2, dims)))


def make_model(nodes, tensors, inputs, outputs) -> bytes:
    graph = b"".join([*(put(1, n) for n in nodes), put(2, "graph"), *(put(5, t) for t in tensors),
                      *(put(11, i) for i in inputs), *(put(12, o) for o in outputs)])
    opsets = put(8, put(1, "") + put(2, 17)) + put(8, put(1, "com.microsoft") + put(2, 1))
    return put(1, 8) + opsets + put(7, graph)


def matmul_nbits(source: str, weight: str, target: str, rows: int, columns: int, bits: int, block: int,
                 accuracy_level: int = 4) -> bytes:
    """A product with the constant ``weight`` [rows, columns], stored as ``weight``_q and ``weight``_s."""
    return make_node("MatMulNBits", [source, f"{weight}_q", f"{weight}_s"], [target], target,
                     {"K": rows, "N": columns, "bits": bits, "block_size": block, "accuracy_level": accuracy_level},
                     "com.microsoft")


def _read_node(raw) -> Tuple[List[str], List[str], str, str, Dict[str, int]]:
    inputs, outputs, name, op, ints = [], [], "", "", {}
    for number, _wire, value in fields(raw):
        if number == 1:
            inputs.append(bytes(value).decode())
        elif number == 2:
            outputs.append(bytes(value).decode())
        elif number == 3:
            name = bytes(value).decode()
        elif number == 4:
            op = bytes(value).decode()
        elif number == 5:
            key, integer = "", None
            for n, _w, v in fields(value):
                if n == 1:
                    key = bytes(v).decode()
                elif n == 3:
                    integer = _signed(v)
            if integer is not None:
                ints[key] = integer
    return inputs, outputs, name, op, ints


# ---------------------------------------------------------------- quantiser
def quantize_blocks(weight: np.ndarray, block: int) -> Tuple[np.ndarray, np.ndarray]:
    """``weight`` [K, N] as 4-bit MatMulNBits stores it: uint8 [N, blocks, block / 2] and float32 scales [N * blocks].

    Symmetric around code 8. Each block tries a range of scales of both signs (there is one more step below the middle
    than above it) and keeps the one with the smallest squared error.
    """
    k, n = weight.shape
    blocks = -(-k // block)
    padded = np.zeros((n, blocks * block), np.float32)
    padded[:, :k] = weight.T
    w = padded.reshape(n * blocks, block)
    peak = w[np.arange(len(w)), np.abs(w).argmax(1)]
    base = np.where(peak == 0, 1.0, peak) / -8
    best_scale, best_error = base.copy(), np.full(len(w), np.inf, np.float32)
    for factor in np.outer([1.0, -1.0], np.linspace(1.0, 0.55, 19)).ravel():
        scale = (base * factor).astype(np.float32)
        error = ((np.clip(np.rint(w / scale[:, None]), -8, 7) * scale[:, None] - w) ** 2).sum(1)
        better = error < best_error
        best_scale[better], best_error[better] = scale[better], error[better]
    codes = (np.clip(np.rint(w / best_scale[:, None]), -8, 7) + 8).astype(np.uint8)
    return (codes[:, 0::2] | codes[:, 1::2] << 4).reshape(n, blocks, -1), best_scale.astype(np.float32)


# ---------------------------------------------------------------- the conversion
def shrink(model: bytes, block: int = 64) -> bytes:
    """The model with pointwise convolutions as matrix multiplications and all constant weights in 4 bits."""
    top = list(fields(model))
    graph = next(v for n, _w, v in top if n == 7)
    tensors, nodes, rest = {}, [], []
    for number, _wire, value in fields(graph):
        if number == 5:
            name, dims, dtype, data = _tensor(value)
            tensors[name] = (dims, dtype, data, value)
        elif number == 1:
            nodes.append(value)
        elif number != 13:  # value_info: shapes of the old graph's inner tensors, not needed
            rest.append(put(number, value))

    def weight(name) -> np.ndarray:
        dims, dtype, data, _raw = tensors[name]
        if dtype != FLOAT:
            raise ValueError(f"{name}: a float32 weight is needed")
        return np.frombuffer(data, np.float32).reshape(dims)

    new_nodes, new_tensors, used, done = [], [], set(), set()

    def matmul(source: str, target: str, matrix: np.ndarray, key: str) -> None:
        if key not in done:
            packed, scales = quantize_blocks(matrix, block)
            new_tensors.extend([make_tensor(f"{key}_q", packed), make_tensor(f"{key}_s", scales)])
            done.add(key)
        new_nodes.append(matmul_nbits(source, key, target, *matrix.shape, 4, block))

    for raw in nodes:
        inputs, outputs, _name, op, ints = _read_node(raw)
        constant = tensors.get(inputs[1]) if len(inputs) > 1 else None
        if op == "Conv" and constant and constant[0][2:] == [1] and ints.get("group", 1) == 1:
            stem = f"{outputs[0]}_pw"
            new_nodes.append(make_node("Transpose", [inputs[0]], [f"{stem}_in"], f"{stem}_t1", {"perm": [0, 2, 1]}))
            product = f"{stem}_mm"
            matmul(f"{stem}_in", product, weight(inputs[1])[:, :, 0].T, inputs[1])
            if len(inputs) > 2 and inputs[2]:
                new_nodes.append(make_node("Add", [product, inputs[2]], [f"{stem}_add"], f"{stem}_add"))
                used.add(inputs[2])
                product = f"{stem}_add"
            new_nodes.append(make_node("Transpose", [product], [outputs[0]], f"{stem}_t2", {"perm": [0, 2, 1]}))
        elif op == "MatMul" and constant and constant[1] == FLOAT and len(constant[0]) == 2:
            matmul(inputs[0], outputs[0], weight(inputs[1]), inputs[1])
        else:
            new_nodes.append(raw)
            used.update(inputs)
    if not done:
        raise ValueError("no weight to quantise: not the expected float32 model")
    kept = [raw for name, (_d, _t, _data, raw) in tensors.items() if name in used]
    new_graph = b"".join([*(put(1, n) for n in new_nodes), *(put(5, t) for t in kept),
                          *(put(5, t) for t in new_tensors), *rest])
    out = [put(n, v) for n, _w, v in top if n != 7]
    return b"".join([*out, put(8, put(1, "com.microsoft") + put(2, 1)), put(7, new_graph)])


def widen(model: bytes) -> bytes:
    """A model from ``shrink`` with its 4-bit weights written as 8-bit codes of the same values: twice the memory, the
    same results, and about a third less time, since the processor need not unpack them for every product."""
    top = list(fields(model))
    byte = np.arange(256, dtype=np.uint8)
    pairs = np.stack([byte & 15, byte >> 4], 1) + np.uint8(128 - 8)  # a stored byte -> its two codes
    pairs, out = pairs.copy().view(np.uint16)[:, 0], []
    for number, _wire, value in fields(next(v for n, _w, v in top if n == 7)):
        if number == 1:
            inputs, outputs, _name, op, ints = _read_node(value)
            if op == "MatMulNBits" and ints["bits"] == 4:
                value = matmul_nbits(inputs[0], inputs[1][:-2], outputs[0], ints["K"], ints["N"], 8, ints["block_size"],
                                     ints["accuracy_level"])
        elif number == 5:
            name, dims, dtype, data = _tensor(value)
            if name.endswith("_q") and dtype == UINT8:
                codes = pairs[np.frombuffer(data, np.uint8)].view(np.uint8)
                value = make_tensor(name, codes.reshape(dims[0], dims[1], -1))
        out.append(put(number, value))
    return b"".join([*(put(n, v) for n, _w, v in top if n != 7), put(7, b"".join(out))])
