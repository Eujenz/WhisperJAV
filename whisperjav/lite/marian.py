"""Mozilla's Firefox Translations models (Marian "base-memory", about 43 M parameters, int8), run on ONNX Runtime.

Marian itself has no build for current Python versions, and CTranslate2 does not run these models: their decoder is
recurrent (SSRU) instead of self-attentive. So the Marian file is turned into two small ONNX graphs in memory, one for
the sentence and one for a step of the translation, with Mozilla's 8-bit weights taken over unchanged. The decoder
keeps one vector per layer as its whole memory, which makes a step cheap.
"""

import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from whisperjav.lite.onnx_wire import make_input, make_model, make_node, make_tensor, matmul_nbits

_FLOAT32, _INTGEMM8 = 0x404, 0x4101  # Marian's type numbers
_NEVER = np.float32(-1e9)
_LONGEST = 256  # tokens of one sentence


class Int8Matrix:
    """``weight`` [N, K] in int8 and the factor that gives its real values: a matrix of K rows and N columns."""

    def __init__(self, codes: np.ndarray, scale: float):
        self.codes, self.scale = codes, np.float32(scale)

    def tensors(self, name: str, block: int) -> List[bytes]:
        columns, rows = self.codes.shape
        blocks = -(-rows // block)
        packed = np.full((columns, blocks * block), 128, np.uint8)
        packed[:, :rows] = (self.codes.astype(np.int16) + 128).astype(np.uint8)
        return [make_tensor(f"{name}_q", packed.reshape(columns, blocks, block)),
                make_tensor(f"{name}_s", np.full(columns * blocks, self.scale, np.float32))]


def read_marian(path: Path) -> Dict[str, object]:
    """The tensors of a Marian .bin file, and its settings under "settings"."""
    data = Path(path).read_bytes()
    version, count = struct.unpack_from("<QQ", data, 0)
    if version != 1:
        raise ValueError(f"{path}: not a Marian model file")
    heads = [struct.unpack_from("<QQQQ", data, 16 + 32 * i) for i in range(count)]
    at, names, shapes, out = 16 + 32 * count, [], [], {}
    for name_size, _t, _r, _s in heads:
        names.append(data[at:at + name_size - 1].decode())
        at += name_size
    for _n, _t, rank, _s in heads:
        shapes.append(struct.unpack_from(f"<{rank}i", data, at))
        at += 4 * rank
    at += 8 + struct.unpack_from("<Q", data, at)[0]
    for name, shape, (_n, kind, _r, size) in zip(names, shapes, heads):
        items = int(np.prod(shape))
        if name == "special:model.yml":
            out["settings"] = data[at:at + size].decode("utf-8", "ignore")
        elif kind == _FLOAT32:
            out[name] = np.frombuffer(data, np.float32, items, at).reshape(shape)
        elif kind == _INTGEMM8 and not name.endswith("_QuantMultA"):
            # The bytes, then the multiplier they were quantised with. Matrices are stored transposed; an embedding
            # has one row for each word, which is the same layout for its use as the output matrix.
            codes = np.frombuffer(data, np.int8, items, at)
            multiplier = struct.unpack_from("<f", data, at + items)[0]
            out[name] = Int8Matrix(codes.reshape(shape if "Wemb" in name else shape[::-1]), 1 / multiplier)
        at += size
    return out


class Vocabulary:
    """A SentencePiece unigram model, run by the ``tokenizers`` package."""

    def __init__(self, path: Path):
        from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

        from whisperjav.lite.onnx_wire import fields

        pieces, charsmap, self.unknown, self.end = [], b"", 0, 0
        for number, _wire, value in fields(Path(path).read_bytes()):
            if number == 1:
                text, score, kind = "", 0.0, 1
                for n, _w, v in fields(value):
                    if n == 1:
                        text = bytes(v).decode("utf-8")
                    elif n == 2:
                        score = struct.unpack("<f", bytes(v))[0]
                    elif n == 3:
                        kind = v
                if kind == 2:
                    self.unknown = len(pieces)
                elif text == "</s>":
                    self.end = len(pieces)
                pieces.append((text, score))
            elif number == 3:
                charsmap = next((bytes(v) for n, _w, v in fields(value) if n == 2), b"")
        steps = [normalizers.Precompiled(charsmap)] if charsmap else []
        self._tokenizer = Tokenizer(models.Unigram(pieces, self.unknown, False))
        self._tokenizer.normalizer = normalizers.Sequence(
            [*steps, normalizers.Strip(), normalizers.Replace(Regex(" {2,}"), " ")])
        self._tokenizer.pre_tokenizer = pre_tokenizers.Metaspace("▁", prepend_scheme="always", split=False)
        self._tokenizer.decoder = decoders.Metaspace("▁", prepend_scheme="always", split=False)

    def encode(self, text: str) -> List[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids + [self.end]

    def decode(self, ids: Sequence[int]) -> str:
        return self._tokenizer.decode(list(ids), skip_special_tokens=False)


class _Graph:
    """The layers of the model as ONNX nodes; every method returns the name of its result."""

    def __init__(self, weights: Dict[str, object], heads: int, dim: int, block: int = 32):
        self.weights, self.dim, self.block = weights, dim, block
        self.nodes: List[bytes] = []
        self._tensors = {"split": make_tensor("split", np.array([0, 0, heads, dim // heads], np.int64)),
                         "join": make_tensor("join", np.array([0, 0, dim], np.int64)),
                         "one": make_tensor("one", np.ones(1, np.float32)),
                         "root": make_tensor("root", np.full(1, (dim // heads) ** -0.5, np.float32))}

    def op(self, kind: str, *inputs: str, **attrs) -> str:
        name = f"t{len(self.nodes)}"
        self.nodes.append(make_node(kind, inputs, [name], name, attrs))
        return name

    def constant(self, name: str) -> str:
        if name not in self._tensors:
            self._tensors[name] = make_tensor(name, self.weights[name].reshape(-1))
        return name

    def product(self, x: str, name: str) -> str:
        matrix, out = self.weights[name], f"t{len(self.nodes)}"
        if f"{name}_q" not in self._tensors:
            self._tensors[f"{name}_q"], self._tensors[f"{name}_s"] = matrix.tensors(name, self.block)
        columns, rows = matrix.codes.shape
        self.nodes.append(matmul_nbits(x, name, out, rows, columns, 8, self.block))
        return out

    def dense(self, x: str, name: str, part: str) -> str:
        return self.op("Add", self.product(x, f"{name}_W{part}"), self.constant(f"{name}_b{part}"))

    def add_and_norm(self, x: str, change: str, name: str) -> str:
        return self.op("LayerNormalization", self.op("Add", x, change), self.constant(f"{name}_ln_scale"),
                       self.constant(f"{name}_ln_bias"), axis=-1)

    def heads(self, x: str, order: Sequence[int]) -> str:
        return self.op("Transpose", self.op("Reshape", x, "split"), perm=order)

    def memory(self, name: str, x: str) -> List[str]:
        keys = self.op("Mul", self.heads(self.dense(x, name, "k"), [0, 2, 3, 1]), "root")
        return [keys, self.heads(self.dense(x, name, "v"), [0, 2, 1, 3])]

    def attend(self, name: str, x: str, keys: str, values: str, mask: str) -> str:
        scores = self.op("Add", self.op("MatMul", self.heads(self.dense(x, name, "q"), [0, 2, 1, 3]), keys), mask)
        mixed = self.op("MatMul", self.op("Softmax", scores, axis=-1), values)
        joined = self.op("Reshape", self.op("Transpose", mixed, perm=[0, 2, 1, 3]), "join")
        return self.add_and_norm(x, self.dense(joined, name, "o"), f"{name}_Wo")

    def feed_forward(self, name: str, x: str) -> str:
        return self.add_and_norm(x, self.dense(self.op("Relu", self.dense(x, name, "1")), name, "2"), f"{name}_ffn")

    def session(self, inputs: Dict[str, int], outputs: Dict[str, int]):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 1  # each batch keeps to one core; the batches run side by side
        model = make_model(self.nodes, self._tensors.values(),
                           [make_input(*i) for i in inputs.items()], [make_input(*o) for o in outputs.items()])
        return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


class MarianTranslator:
    def __init__(self, files: Dict[str, Path], batch: int = 4, workers: int = 0):
        self.source = Vocabulary(files["source"])
        self.target = Vocabulary(files["target"]) if "target" in files else self.source
        p = read_marian(files["model"])
        settings = dict(line.split(": ", 1) for line in p["settings"].splitlines() if ": " in line)
        if settings.get("transformer-decoder-autoreg") != "rnn" or settings.get("dec-cell") != "ssru":
            raise ValueError(f"{files['model']}: not a Marian transformer with an SSRU decoder")
        dim, heads = int(settings["dim-emb"]), int(settings["transformer-heads"])
        self.dim, self.batch, self.workers = dim, batch, workers or os.cpu_count() or 4
        self.layers = range(1, int(settings["dec-depth"]) + 1)
        self.embed_source = p.get("Wemb", p.get("encoder_Wemb"))
        self.embed_target = p.get("Wemb", p.get("decoder_Wemb"))
        half = dim // 2
        angles = np.arange(2 * _LONGEST + 10)[:, None] * np.exp(np.arange(half) * -(np.log(10000.0) / (half - 1)))
        self.positions = np.concatenate([np.sin(angles), np.cos(angles)], 1).astype(np.float32)

        g = _Graph(p, heads, dim)
        x = "x"
        for n in range(1, int(settings["enc-depth"]) + 1):
            x = g.attend(f"encoder_l{n}_self", x, *g.memory(f"encoder_l{n}_self", x), "mask")
            x = g.feed_forward(f"encoder_l{n}_ffn", x)
        memory = [name for n in self.layers for name in g.memory(f"decoder_l{n}_context", x)]
        self._encoder = g.session({"x": 3, "mask": 4}, dict.fromkeys(memory, 4))

        g = _Graph(p, heads, dim)
        y, cells, memory = "y", [], [f"m{i}" for i in range(2 * len(self.layers))]
        for i, n in enumerate(self.layers):
            name = f"decoder_l{n}_rnn"
            forget = g.op("Sigmoid", g.dense(y, name, "f"))
            fresh = g.op("Mul", g.op("Sub", "one", forget), g.product(y, f"{name}_W"))
            cells.append(g.op("Add", g.op("Mul", forget, f"c{i}"), fresh))
            y = g.add_and_norm(y, g.op("Relu", cells[-1]), f"{name}_ffn")
            y = g.attend(f"decoder_l{n}_context", y, *memory[2 * i:2 * i + 2], "mask")
            y = g.feed_forward(f"decoder_l{n}_ffn", y)
        p["output"] = p.get("decoder_ff_logit_out_Wt", self.embed_target)
        scores = g.op("Add", g.product(y, "output"), g.constant("decoder_ff_logit_out_b"))
        self._decoder = g.session({"y": 3, "mask": 4, **{f"c{i}": 3 for i in range(len(self.layers))},
                                   **dict.fromkeys(memory, 4)}, {scores: 3, **dict.fromkeys(cells, 3)})

    def _embed(self, matrix: Int8Matrix, ids: np.ndarray) -> np.ndarray:
        return matrix.codes[ids] * np.float32(matrix.scale * np.sqrt(self.dim))

    def _greedy(self, rows: Sequence[Sequence[int]]) -> List[List[int]]:
        """The most probable next word again and again, as Firefox does."""
        longest = max(map(len, rows))
        ids = np.zeros((len(rows), longest), np.int64)
        mask = np.full((len(rows), 1, 1, longest), _NEVER, np.float32)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
            mask[i, ..., :len(row)] = 0
        memory = self._encoder.run(None, {"x": self._embed(self.embed_source, ids) + self.positions[:longest],
                                          "mask": mask})
        state = [mask, *(np.zeros((len(rows), 1, self.dim), np.float32) for _ in self.layers), *memory]
        names = ["mask", *(f"c{i}" for i in range(len(self.layers))), *(f"m{i}" for i in range(len(memory)))]
        word = np.zeros((len(rows), 1, self.dim), np.float32)
        out: List[List[int]] = [[] for _ in rows]
        active = np.arange(len(rows))
        for step in range(2 * longest + 10):
            scores, *cells = self._decoder.run(None, {"y": word + self.positions[step], **dict(zip(names, state))})
            state[1:1 + len(cells)] = cells
            scores[..., self.target.unknown] = _NEVER
            best = scores[:, 0].argmax(1)
            going = best != self.target.end
            for row, token in zip(active[going], best[going]):
                out[row].append(int(token))
            if not going.any():
                break
            if not going.all():
                active, best, state = active[going], best[going], [s[going] for s in state]
            word = self._embed(self.embed_target, best[:, None])
        return out

    def __call__(self, texts: Sequence[str]) -> List[str]:
        """The translations, in order; equal texts are translated once and an empty text stays empty."""
        rows = {text: self.source.encode(text)[-_LONGEST:] for text in dict.fromkeys(texts) if text.strip()}
        order = sorted(rows, key=lambda text: -len(rows[text]))
        batches = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
        done: Dict[str, str] = {}
        with ThreadPoolExecutor(self.workers) as pool:
            for batch, answers in zip(batches, pool.map(lambda b: self._greedy([rows[t] for t in b]), batches)):
                done.update((text, self.target.decode(ids).strip()) for text, ids in zip(batch, answers))
        return [done.get(text, "") for text in texts]
