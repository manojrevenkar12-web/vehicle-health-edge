"""int8 forms of the on-device models, their bit-exact NumPy references, the `.vhm` blob the C++ runtime loads, and ONNX.

Autoencoder: W8A8. Weights per output channel, symmetric; activations per tensor, symmetric, scales from calibration
trips; int32 accumulation; requantisation in float32. The NumPy reference does the same float32 operations in the same
order as `cpp/src/runtime.cpp` (compiled with -ffp-contract=off), so the two agree bit for bit.

Log GRU: W8 with float32 activations (gates are too sensitive for int8 activations at this size); parity to 1e-4.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from vhe.core.features import GROUP_INDEX, GROUPS
from vhe.core.models import CLIP, Scaler

F32 = np.float32
MAGIC = b"VHM1"
KIND_AE, KIND_GRU = 1, 2


def _qrow(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = (np.abs(W).max(axis=1) / 127.0).astype(F32)
    s = np.where(s == 0, F32(1.0), s).astype(F32)
    q = np.clip(np.rint(W / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def _qact(x: np.ndarray, s: np.float32) -> np.ndarray:
    return np.clip(np.rint(x.astype(F32) / F32(s)), -127, 127).astype(np.int8)


@dataclass
class QDense:
    w: np.ndarray        # int8[out, in]
    sw: np.ndarray       # float32[out]
    b: np.ndarray        # float32[out]
    s_in: np.float32     # input activation scale
    relu: bool


@dataclass
class QAutoencoder:
    scaler: Scaler
    layers: list[QDense]

    @property
    def n_in(self) -> int:
        return self.layers[0].w.shape[1]

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Raw features -> (standardised input, reconstruction), both float32. Bit-exact with the C++ runtime."""
        Z = self.scaler(X)
        x = Z
        for L in self.layers:
            xq = _qact(x, L.s_in).astype(np.int32)
            acc = xq @ L.w.astype(np.int32).T                                    # int32 accumulation
            m = (L.sw * F32(L.s_in)).astype(F32)
            y = (acc.astype(F32) * m + L.b).astype(F32)
            x = np.maximum(y, F32(0)) if L.relu else y
        return Z, x

    def group_errors(self, X: np.ndarray) -> np.ndarray:
        Z, R = self.forward(X)
        d = (Z - R).astype(F32)
        se = (d * d).astype(F32)
        out = np.zeros((len(X), len(GROUPS)), F32)
        for j, g in enumerate(GROUPS):
            idx = GROUP_INDEX[g]
            acc = np.zeros(len(X), F32)
            for i in idx:                      # same summation order as C++
                acc = (acc + se[:, i]).astype(F32)
            out[:, j] = (acc / F32(len(idx))).astype(F32)
        return out

    def macs(self) -> int:
        return int(sum(L.w.size for L in self.layers))

    def arena_bytes(self) -> int:
        """Same accounting as TripAutoencoder::arena_bytes in C++: two float ping-pong buffers, input and
        reconstruction, and one int8 buffer."""
        widest = max(max(L.w.shape) for L in self.layers)
        return (2 * widest + 2 * self.n_in) * 4 + widest


def quantize_autoencoder(layers_fp32, scaler: Scaler, Zcal: np.ndarray) -> QAutoencoder:
    """layers_fp32: [(W, b, relu)]. Activation scales from the 99.99th percentile of |activation| on calibration data."""
    out = []
    x = np.clip(Zcal.astype(F32), -8, 8)
    for W, b, relu in layers_fp32:
        s_in = F32(max(np.percentile(np.abs(x), 99.99), 1e-6) / 127.0)
        q, sw = _qrow(W)
        out.append(QDense(q, sw, b.astype(F32), s_in, relu))
        x = x @ W.T + b
        if relu:
            x = np.maximum(x, 0)
    return QAutoencoder(scaler, out)


# ---------------------------------------------------------------------------------------------------------------- GRU
@dataclass
class QGRU:
    emb: np.ndarray; s_emb: np.ndarray          # noqa: E702
    w_ih: np.ndarray; s_ih: np.ndarray; b_ih: np.ndarray   # noqa: E702
    w_hh: np.ndarray; s_hh: np.ndarray; b_hh: np.ndarray   # noqa: E702
    w_o: np.ndarray; s_o: np.ndarray; b_o: np.ndarray      # noqa: E702

    @property
    def vocab(self) -> int:
        return self.emb.shape[0]

    @property
    def hidden(self) -> int:
        return self.w_hh.shape[1]

    def dequantized(self) -> dict[str, np.ndarray]:
        d = lambda q, s: (q.astype(F32) * s[:, None]).astype(F32)   # noqa: E731
        return {"emb": d(self.emb, self.s_emb), "w_ih": d(self.w_ih, self.s_ih), "w_hh": d(self.w_hh, self.s_hh), "b_ih": self.b_ih,
                "b_hh": self.b_hh, "w_o": d(self.w_o, self.s_o), "b_o": self.b_o}

    def macs_per_line(self) -> int:
        return int(self.w_ih.size + self.w_hh.size + self.w_o.size)

    def arena_bytes(self) -> int:
        """Same accounting as LogGRU::arena_bytes in C++."""
        H, V = self.hidden, self.vocab
        return 4 * (self.emb.shape[1] + 3 * H + 3 * H + H + V)


def quantize_gru(p: dict[str, np.ndarray]) -> QGRU:
    e, se = _qrow(p["emb"])
    a, sa = _qrow(p["w_ih"])
    h, sh = _qrow(p["w_hh"])
    o, so = _qrow(p["w_o"])
    return QGRU(e, se, a, sa, p["b_ih"].astype(F32), h, sh, p["b_hh"].astype(F32), o, so, p["b_o"].astype(F32))


# ---------------------------------------------------------------------------------------------------------------- blob
def _u32(*xs) -> bytes:
    return struct.pack(f"<{len(xs)}I", *xs)


def _f32(a) -> bytes:
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def _i8(a) -> bytes:
    return np.ascontiguousarray(a, dtype=np.int8).tobytes()


def ae_blob(m: QAutoencoder) -> bytes:
    b = bytearray(MAGIC) + _u32(1, KIND_AE, m.n_in, len(m.layers))
    b += _f32(m.scaler.mean) + _f32(m.scaler.std) + _f32([CLIP])
    b += _u32(len(GROUPS))
    for g in GROUPS:
        idx = GROUP_INDEX[g]
        b += _u32(len(idx), *idx.tolist())
    for L in m.layers:
        o, i = L.w.shape
        b += _u32(i, o, int(L.relu)) + _f32([L.s_in]) + _f32(L.sw) + _i8(L.w) + _f32(L.b)
    b += _u32(zlib.crc32(bytes(b)))
    return bytes(b)


def gru_blob(m: QGRU) -> bytes:
    V, E = m.emb.shape
    H = m.hidden
    b = bytearray(MAGIC) + _u32(1, KIND_GRU, V, E, H)
    b += _f32(m.s_emb) + _i8(m.emb)
    b += _f32(m.s_ih) + _i8(m.w_ih) + _f32(m.b_ih)
    b += _f32(m.s_hh) + _i8(m.w_hh) + _f32(m.b_hh)
    b += _f32(m.s_o) + _i8(m.w_o) + _f32(m.b_o)
    b += _u32(zlib.crc32(bytes(b)))
    return bytes(b)


class _Reader:
    def __init__(self, data: bytes):
        if len(data) < 12 or data[:4] != MAGIC:
            raise ValueError("not a .vhm blob")
        if struct.unpack("<I", data[-4:])[0] != zlib.crc32(data[:-4]):
            raise ValueError("checksum mismatch")
        self.d, self.o = data[:-4], 4

    def u32(self, n=1):
        v = struct.unpack_from(f"<{n}I", self.d, self.o)
        self.o += 4 * n
        return v if n > 1 else v[0]

    def f32(self, n):
        v = np.frombuffer(self.d, "<f4", n, self.o).astype(F32)
        self.o += 4 * n
        return v

    def i8(self, n):
        v = np.frombuffer(self.d, np.int8, n, self.o).copy()
        self.o += n
        return v


def load_ae(data: bytes) -> QAutoencoder:
    r = _Reader(data)
    _ver, kind, n_in, n_layers = r.u32(4)
    if kind != KIND_AE:
        raise ValueError("not an autoencoder blob")
    sc = Scaler(r.f32(n_in), r.f32(n_in))
    if float(r.f32(1)[0]) != CLIP:
        raise ValueError("blob was exported with a different feature clip")
    for _ in range(r.u32()):
        r.u32(r.u32())                      # group indices; the runtime uses them, the reference takes them from features.py
    layers = []
    for _ in range(n_layers):
        i, o, relu = r.u32(3)
        s_in = F32(r.f32(1)[0])
        sw = r.f32(o)
        w = r.i8(o * i).reshape(o, i)
        layers.append(QDense(w, sw, r.f32(o), s_in, bool(relu)))
    return QAutoencoder(sc, layers)


def load_gru(data: bytes) -> QGRU:
    r = _Reader(data)
    _ver, kind, V, E, H = r.u32(5)
    if kind != KIND_GRU:
        raise ValueError("not a GRU blob")
    se = r.f32(V); e = r.i8(V * E).reshape(V, E)                                  # noqa: E702
    sa = r.f32(3 * H); a = r.i8(3 * H * E).reshape(3 * H, E); ba = r.f32(3 * H)   # noqa: E702
    sh = r.f32(3 * H); h = r.i8(3 * H * H).reshape(3 * H, H); bh = r.f32(3 * H)   # noqa: E702
    so = r.f32(V); o = r.i8(V * H).reshape(V, H); bo = r.f32(V)                   # noqa: E702
    return QGRU(e, se, a, sa, ba, h, sh, bh, o, so, bo)


# ---------------------------------------------------------------------------------------------------------------- ONNX
def ae_onnx(m: QAutoencoder):
    """QDQ ONNX graph of the int8 autoencoder: features -> (reconstruction, group errors). Opset 17."""
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    const("mean", m.scaler.mean)
    const("std", m.scaler.std)
    const("zero_f", np.zeros(m.n_in, F32))
    const("lo", np.array(-CLIP, F32))
    const("hi", np.array(CLIP, F32))
    nodes += [helper.make_node("Sub", ["x", "mean"], ["xc"]), helper.make_node("Div", ["xc", "std"], ["z_raw"]),
              helper.make_node("IsNaN", ["z_raw"], ["nan"]), helper.make_node("Where", ["nan", "zero_f", "z_raw"], ["z_w"]),
              helper.make_node("Clip", ["z_w", "lo", "hi"], ["z"])]
    cur = "z"
    for k, L in enumerate(m.layers):
        const(f"s{k}", np.array(L.s_in, F32))
        const(f"zp{k}", np.array(0, np.int8))
        const(f"w{k}", L.w.T.copy())                       # [in, out]
        const(f"sw{k}", L.sw)
        const(f"wzp{k}", np.zeros(L.w.shape[0], np.int8))
        const(f"b{k}", L.b)
        nodes += [helper.make_node("QuantizeLinear", [cur, f"s{k}", f"zp{k}"], [f"q{k}"]),
                  helper.make_node("DequantizeLinear", [f"q{k}", f"s{k}", f"zp{k}"], [f"dq{k}"]),
                  helper.make_node("DequantizeLinear", [f"w{k}", f"sw{k}", f"wzp{k}"], [f"wd{k}"], axis=1),
                  helper.make_node("MatMul", [f"dq{k}", f"wd{k}"], [f"mm{k}"]),
                  helper.make_node("Add", [f"mm{k}", f"b{k}"], [f"y{k}"])]
        cur = f"y{k}"
        if L.relu:
            nodes.append(helper.make_node("Relu", [cur], [f"a{k}"]))
            cur = f"a{k}"
    nodes += [helper.make_node("Identity", [cur], ["recon"]), helper.make_node("Sub", ["z", "recon"], ["d"]),
              helper.make_node("Mul", ["d", "d"], ["se"])]
    outs = []
    for j, g in enumerate(GROUPS):
        const(f"g{j}", GROUP_INDEX[g].astype(np.int64))
        nodes += [helper.make_node("Gather", ["se", f"g{j}"], [f"ge{j}"], axis=1),
                  helper.make_node("ReduceMean", [f"ge{j}"], [f"gm{j}"], axes=[1], keepdims=1)]
        outs.append(f"gm{j}")
    nodes.append(helper.make_node("Concat", outs, ["group_errors"], axis=1))
    n = m.n_in
    graph = helper.make_graph(nodes, "trip_autoencoder_int8", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", n])],
                              [helper.make_tensor_value_info("recon", TensorProto.FLOAT, ["N", n]),
                               helper.make_tensor_value_info("group_errors", TensorProto.FLOAT, ["N", len(GROUPS)])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="vehicle-health-edge")
    model.ir_version = 8
    return model
