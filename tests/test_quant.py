import subprocess

import numpy as np
import onnxruntime as ort
import pytest

from vhe.core.models import Scaler, TripAutoencoder, ae_forward_fp32, group_errors
from vhe.core.quant import ae_blob, gru_blob, load_ae, load_gru, quantize_autoencoder, quantize_gru
from vhe.paths import MODELS, ROOT


@pytest.fixture(scope="module")
def shipped():
    return load_ae((MODELS / "ae_int8.vhm").read_bytes()), load_gru((MODELS / "log_gru_int8.vhm").read_bytes())


@pytest.fixture(scope="module")
def parity_x(shipped):
    return np.fromfile(MODELS / "parity" / "ae_input.f32", "<f4").reshape(-1, shipped[0].n_in)


def test_int8_tracks_fp32_on_a_random_model(rng):
    X = rng.normal(size=(400, 34)).astype(np.float32)
    sc = Scaler.fit(X)
    ae = TripAutoencoder(34, [24, 8])
    layers = ae.numpy_layers()
    q = quantize_autoencoder(layers, sc, sc(X))
    Z = sc(X)
    ref = group_errors(Z, ae_forward_fp32(layers, Z))
    got = q.group_errors(X)
    assert np.corrcoef(ref.ravel(), got.ravel())[0, 1] > 0.99


def test_blob_round_trip_and_integrity(shipped):
    ae, gru = shipped
    b = ae_blob(ae)
    assert b == (MODELS / "ae_int8.vhm").read_bytes()
    again = load_ae(b)
    assert all(np.array_equal(a.w, c.w) for a, c in zip(ae.layers, again.layers, strict=True))
    bad = bytearray(b)
    bad[100] ^= 1
    with pytest.raises(ValueError, match="checksum"):
        load_ae(bytes(bad))
    with pytest.raises(ValueError, match="not a GRU"):
        load_gru(b)
    assert gru_blob(gru) == (MODELS / "log_gru_int8.vhm").read_bytes()
    assert quantize_gru(gru.dequantized()).w_hh.dtype == np.int8


def test_reference_reproduces_committed_vectors(shipped, parity_x):
    ae, _ = shipped
    ref = np.fromfile(MODELS / "parity" / "ae_group_errors.f32", "<f4").reshape(len(parity_x), -1)
    assert np.array_equal(ae.group_errors(parity_x), ref)


def test_onnx_matches_the_reference(shipped, parity_x):
    ae, _ = shipped
    ref = ae.group_errors(parity_x)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    _, ge = ort.InferenceSession(str(MODELS / "ae_int8.onnx"), so, providers=["CPUExecutionProvider"]).run(None, {"x": parity_x})
    assert np.abs(ge - ref).max() < 1e-4
    # with graph optimisation ORT fuses int8 kernels and requantises its own way: close, not identical
    _, ge2 = ort.InferenceSession(str(MODELS / "ae_int8.onnx"), providers=["CPUExecutionProvider"]).run(None, {"x": parity_x})
    assert np.abs(ge2 - ref).max() / np.abs(ref).max() < 0.02


def test_fits_the_device_budget(shipped):
    from vhe.paths import load

    b = load("edge")["budgets"]
    ae, gru = shipped
    size = (MODELS / "ae_int8.vhm").stat().st_size + (MODELS / "log_gru_int8.vhm").stat().st_size
    assert size <= b["model_flash_kb"] * 1024
    assert ae.arena_bytes() + gru.arena_bytes() <= b["arena_kb"] * 1024
    lines_per_30min = 80
    assert ae.macs() + gru.macs_per_line() * lines_per_30min <= b["macs_per_trip"]


@pytest.mark.skipif(not (ROOT / "cpp" / "build" / "vhe_score").exists(), reason="C++ runtime not built (cmake -S cpp -B cpp/build)")
def test_cpp_runtime_is_bit_exact(tmp_path, shipped, parity_x):
    exe = ROOT / "cpp" / "build" / "vhe_score"
    ge, rec = tmp_path / "ge", tmp_path / "rec"
    subprocess.run([exe, "ae", MODELS / "ae_int8.vhm", MODELS / "parity" / "ae_input.f32", str(len(parity_x)), ge, rec], check=True)
    assert np.array_equal(np.fromfile(ge, "<f4"), np.fromfile(MODELS / "parity" / "ae_group_errors.f32", "<f4"))
