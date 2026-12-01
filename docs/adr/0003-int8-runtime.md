# 3. int8 models in a C++17 runtime that matches the reference bit for bit

## Context
The device budget is tens of kilobytes of flash for models and a few kilobytes of activation memory, on a core shared
with other workloads. A runtime that is only "close" to the trained model makes every field discrepancy a debate.

## Decision
- Autoencoder: W8A8. Per-output-channel symmetric weights, per-tensor symmetric activations from calibration trips,
  int32 accumulation, float32 requantisation (`acc * (sw * s_in) + b`). Inputs are standardised and clipped at 8.
- GRU: int8 weights per row, float32 activations; its gates are too sensitive for int8 activations at this size.
- `.vhm` blob, little-endian: `VHM1`, version, kind, shapes, scaler and clip, group indices, layers; CRC-32 at the end.
  The runtime bounds-checks every read and refuses a bad checksum, a wrong kind, inconsistent shapes or trailing bytes.
- The NumPy reference (`QAutoencoder.forward`) performs the same float32 operations in the same order; C++ is compiled
  with `-ffp-contract=off` so no multiply-add is fused. NEON dot products on Arm produce the same integers as the scalar
  loop.
- All buffers are allocated in `load()`; a test counts `operator new` during scoring.

## Consequences
Parity tests compare exact bytes for the autoencoder on x86-64 and on aarch64 under QEMU, so any change to the
arithmetic on either side fails CI. ONNX export exists for interoperability; ONNX Runtime with its own int8 kernels
agrees closely but not exactly, which is why the shipped runtime is ours.
