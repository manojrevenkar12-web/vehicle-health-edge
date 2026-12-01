# vehicle-health-edge

In-vehicle health monitoring that runs on the car, inside a budget an ECU team would sign off: decode the CAN bus with a DBC,
mine kernel and application logs into templates, score every trip with an int8 autoencoder and an int8-weight log
sequence model, name the failing subsystem, and decide on the vehicle which raw data is worth the cellular bill. A C++17
runtime runs both models with no allocation after load, and matches the Python reference on x86-64 and on aarch64.

Everything is measured on a simulated fleet with a hidden truth (which vehicle has which fault, since when, failing
when), against the status quo (the OEM's on-board threshold monitors), standard baselines and ablations, on held-out
fleets that were run once and locked.

<!-- headline:start -->
On 5 dev fleets (750 simulated vehicles, 177 failures), the on-device monitor caught **94%** of failures at least two days ahead (median **16.8 days**), named the failing subsystem **92%** of the time, and raised **0.57** false alerts per 1,000 healthy vehicle-days. The OEM's threshold monitors caught 32%; a fleet-baseline fp32 autoencoder without logs caught 88% with 83% root cause right. Both models ship in **11 KB** as int8. The C++17 runtime reproduces the int8 autoencoder bit for bit on x86-64 and on aarch64 (NEON, under QEMU).

**The held-out fleets broke it.** In a warmer region, on firmware v2, with one failure mode training never had (run once, locked), it still caught 67% and named the subsystem 91% of the time, but raised **8.72** false alerts per 1,000 vehicle-days, 17× its budget: the new firmware logs lines the shipped vocabulary never saw, and the false alerts' refractory period then hid real faults. Without the log model (A1) it stayed near budget (0.84) and caught 72%; the fleet-baseline autoencoder, normalised on winter data, raised 14.98. A fleet vocabulary refresh (R), added afterwards and run once on fresh fleets, caught 76% against 70% without it; its false alerts (7.45) now come almost entirely from the first week, before the fleet has reported enough to mute the new lines (`vhe falsealerts`).
<!-- headline:end -->

![Dashboard: one held-out vehicle, trip by trip. False alerts in the first week and on day 37 block the alert the OTA regression deserved.](docs/screens/heldout.png)

The dashboard (`ui/`) shows one vehicle per failure mode trip by trip, every design on the same fleets, catches by
failure mode, and the on-device budget. Screens for [dev](docs/screens/dev.png) and the [fresh held-out fleets](docs/screens/heldout2.png).

## What runs where

```
on the vehicle, at ignition-off                                                                    in the cloud
────────────────────────────────────────────────────────────────────────────────────────────────    ─────────────────────────
CAN frames ─► DBC decode ─► 34 trip features ─► int8 autoencoder ─► error per subsystem group ─┐
kernel / app logs ─► template miner (frozen vocabulary) ─► int8-weight GRU ─► log surprise ─────┤    vocabulary refresh (R):
                                                                                                 │    novel log shapes most of the
              per-vehicle baseline (own level, fleet spread) ─► trip score ─► 3 of 5 trips ─► alert   fleet reports get muted
              root cause: softmax over channel z, signed features, log families ─► "coolant pump" | … | "unknown"
              upload policy: token bucket, score + novelty − repeats ─► raw snippet ────────────────►  engineers
OEM threshold monitors (DTCs) keep running alongside
```

| Piece | Where | What it does |
|---|---|---|
| DBC decoder | `src/vhe/core/dbc.py` | Parses the DBC (Intel and Motorola, signed, overlap checks) and decodes a whole trip with two integer views of the payload. |
| Trip features | `core/features.py` | 34 features in seven groups: context, coolant, pump, power, tyres, software, bus (frame arrival). |
| Log templates | `core/drain.py` | Drain-style mining with masking; the device ships a frozen vocabulary and reports lines that fit no template as novel shapes. |
| Models | `core/models.py`, `core/quant.py` | PyTorch training; W8A8 autoencoder and W8 GRU; `.vhm` blobs with a CRC; ONNX QDQ export. |
| Alerting | `core/detect.py` | Log-scaled channel z-scores against the vehicle's own level, a fused score, k-of-n persistence, a refractory period, calibration to a false-alert budget. |
| Root cause | `core/rootcause.py` | A softmax over a five-trip window; below a confidence floor it answers "unknown". |
| Upload policy | `core/uplink.py` | Per-vehicle token bucket; freeze-frame, random, threshold and value policies. |
| Vocabulary refresh | `core/vocab.py` | Cloud side: mutes a novel log shape once most active vehicles report it in a week. |
| C++ runtime | `cpp/` | Blob loader with bounds and checksum checks, int8 dot products (NEON on Arm), static arena, parity tools, benchmark. |

## Results

<!-- results:start -->
*Generated by `vhe report` from `reports/dev.json` and `reports/heldout.json`. Every design runs on the same 5 simulated fleets of 150 vehicles over 150 days. Thresholds are calibrated on a separate training fleet to the same false-alert budget; root cause is learned from that fleet's workshop records. A catch is an alert while the fault is active, at least two days before the failure.*

### Dev fleets

| Design | Failures caught ≥2 days ahead | Median lead | Root cause right | False alerts per 1,000 healthy vehicle-days | Failures with raw evidence uploaded first | Raw upload, MB per vehicle-month |
|---|---|---|---|---|---|---|
| **DTC** OEM threshold monitors (status quo) | 56 of 177 (32%) | 5.5 d | 100% | 0.00 | 37% | 0.00 |
| **IF** Isolation Forest, fleet baseline | 30 of 177 (17%) | 7.5 d | 97% | 0.66 | 96% | 2.38 |
| **AE** Autoencoder fp32, fleet baseline | 155 of 177 (88%) | 15.0 d | 83% | 0.53 | 100% | 3.29 |
| **EDGE** This repo: int8 AE + log GRU, per-vehicle baseline, fused root cause, value upload | 166 of 177 (94%) | 16.8 d | 92% | 0.57 | 100% | 2.32 |
| **R** EDGE + fleet vocabulary refresh (added after the held-out run) | 166 of 177 (94%) | 16.8 d | 92% | 0.57 | 100% | 2.32 |
| **A1** EDGE without logs | 146 of 177 (82%) | 14.7 d | 91% | 0.49 | 100% | 1.91 |
| **A2** EDGE with fleet baseline only | 164 of 177 (93%) | 17.6 d | 85% | 0.51 | 100% | 3.00 |
| **A3** EDGE in fp32 (no quantisation) | 162 of 177 (92%) | 16.7 d | 91% | 0.49 | 99% | 2.23 |
| **A4** EDGE, root cause from signals only | 166 of 177 (94%) | 16.8 d | 75% | 0.57 | 100% | 2.36 |
| **A5** EDGE, threshold upload | 166 of 177 (94%) | 16.8 d | 92% | 0.57 | 100% | 2.61 |
| **A6** EDGE, random upload | 166 of 177 (94%) | 16.8 d | 92% | 0.57 | 77% | 2.71 |
| **A7** EDGE with the distilled student AE | 164 of 177 (93%) | 16.8 d | 89% | 0.51 | 99% | 2.46 |
| **ORACLE** Oracle: alerts on the first trip after a fault starts, names it, uploads the first trip that shows it | 177 of 177 (100%) | 25.3 d | 100% | 0.00 | 100% | 0.05 |

### Held-out fleets (run once, locked)

A warmer region in summer, firmware v2 with three log templates training never saw, and a failure mode training never had (an OTA regression). For that one, the right root-cause answer is "unknown".

| Design | Failures caught ≥2 days ahead | Median lead | Root cause right | False alerts per 1,000 healthy vehicle-days | Failures with raw evidence uploaded first | Raw upload, MB per vehicle-month |
|---|---|---|---|---|---|---|
| **DTC** OEM threshold monitors (status quo) | 44 of 208 (21%) | 4.6 d | 98% | 0.00 | 28% | 0.00 |
| **IF** Isolation Forest, fleet baseline | 131 of 208 (63%) | 12.2 d | 76% | 8.30 | 98% | 4.08 |
| **AE** Autoencoder fp32, fleet baseline | 152 of 208 (73%) | 16.5 d | 59% | 14.98 | 100% | 4.75 |
| **EDGE** This repo: int8 AE + log GRU, per-vehicle baseline, fused root cause, value upload | 139 of 208 (67%) | 13.9 d | 91% | 8.72 | 98% | 3.85 |
| **A1** EDGE without logs | 150 of 208 (72%) | 14.7 d | 73% | 0.84 | 95% | 2.60 |
| **A2** EDGE with fleet baseline only | 148 of 208 (71%) | 15.4 d | 64% | 33.43 | 100% | 6.42 |
| **A3** EDGE in fp32 (no quantisation) | 132 of 208 (63%) | 12.8 d | 94% | 8.64 | 97% | 3.80 |
| **A4** EDGE, root cause from signals only | 139 of 208 (67%) | 13.9 d | 75% | 8.72 | 98% | 3.85 |
| **A5** EDGE, threshold upload | 139 of 208 (67%) | 13.9 d | 91% | 8.72 | 99% | 3.89 |
| **A6** EDGE, random upload | 139 of 208 (67%) | 13.9 d | 91% | 8.72 | 72% | 2.91 |
| **A7** EDGE with the distilled student AE | 142 of 208 (68%) | 12.6 d | 93% | 8.51 | 99% | 3.87 |
| **ORACLE** Oracle: alerts on the first trip after a fault starts, names it, uploads the first trip that shows it | 208 of 208 (100%) | 24.3 d | 100% | 0.00 | 100% | 0.06 |

### Fresh held-out fleets, after one fix (run once, locked)

The held-out run showed firmware v2's new log lines driving most false alerts (`vhe falsealerts --split heldout`). **R** adds a fleet vocabulary refresh: the cloud mutes a novel log shape once most of the active fleet reports it. These are new fleets from the same shifted distribution, so the fix is tested on data it was not tuned on, but it was chosen after seeing the first held-out run: weaker evidence than that run.

| Design | Failures caught ≥2 days ahead | Median lead | Root cause right | False alerts per 1,000 healthy vehicle-days | Failures with raw evidence uploaded first | Raw upload, MB per vehicle-month |
|---|---|---|---|---|---|---|
| **DTC** OEM threshold monitors (status quo) | 37 of 207 (18%) | 4.9 d | 100% | 0.00 | 27% | 0.00 |
| **IF** Isolation Forest, fleet baseline | 115 of 207 (56%) | 12.5 d | 70% | 7.09 | 98% | 3.92 |
| **AE** Autoencoder fp32, fleet baseline | 156 of 207 (75%) | 15.2 d | 65% | 12.18 | 99% | 4.48 |
| **EDGE** This repo: int8 AE + log GRU, per-vehicle baseline, fused root cause, value upload | 144 of 207 (70%) | 12.6 d | 94% | 8.52 | 97% | 3.81 |
| **R** EDGE + fleet vocabulary refresh (added after the held-out run) | 157 of 207 (76%) | 13.2 d | 90% | 7.45 | 98% | 2.75 |
| **A1** EDGE without logs | 150 of 207 (72%) | 14.1 d | 77% | 0.70 | 95% | 2.46 |
| **A2** EDGE with fleet baseline only | 156 of 207 (75%) | 13.4 d | 60% | 33.36 | 100% | 6.43 |
| **A3** EDGE in fp32 (no quantisation) | 134 of 207 (65%) | 12.1 d | 94% | 8.42 | 97% | 3.76 |
| **A4** EDGE, root cause from signals only | 144 of 207 (70%) | 12.6 d | 84% | 8.52 | 97% | 3.81 |
| **A5** EDGE, threshold upload | 144 of 207 (70%) | 12.6 d | 94% | 8.52 | 97% | 3.86 |
| **A6** EDGE, random upload | 144 of 207 (70%) | 12.6 d | 94% | 8.52 | 74% | 2.92 |
| **A7** EDGE with the distilled student AE | 144 of 207 (70%) | 10.9 d | 97% | 8.21 | 99% | 3.82 |
| **ORACLE** Oracle: alerts on the first trip after a fault starts, names it, uploads the first trip that shows it | 207 of 207 (100%) | 23.0 d | 100% | 0.00 | 100% | 0.06 |

### Catches by failure mode, with median lead

Dev fleets:

| Failure | Failures | DTC | AE | EDGE | ORACLE |
|---|---|---|---|---|---|
| 12 V battery | 31 | 30 (11.0 d) | 31 (34.8 d) | 31 (31.8 d) | 31 (38.9 d) |
| CAN harness | 31 | 22 (3.8 d) | 31 (15.3 d) | 31 (16.6 d) | 31 (24.7 d) |
| coolant pump | 21 | 0 (– d) | 21 (18.9 d) | 21 (16.4 d) | 21 (33.5 d) |
| coolant sensor | 43 | 0 (– d) | 32 (6.4 d) | 43 (17.3 d) | 43 (25.3 d) |
| memory leak | 28 | 3 (4.9 d) | 27 (13.9 d) | 28 (11.4 d) | 28 (18.1 d) |
| tyre leak | 23 | 1 (2.9 d) | 13 (8.4 d) | 12 (8.4 d) | 23 (18.0 d) |

Held-out fleets:

| Failure | Failures | DTC | AE | EDGE | ORACLE |
|---|---|---|---|---|---|
| 12 V battery | 25 | 21 (5.1 d) | 25 (32.4 d) | 25 (33.7 d) | 25 (41.5 d) |
| CAN harness | 20 | 12 (3.9 d) | 17 (19.4 d) | 16 (6.7 d) | 20 (26.3 d) |
| coolant pump | 37 | 2 (4.6 d) | 36 (21.5 d) | 34 (16.1 d) | 37 (30.7 d) |
| coolant sensor | 27 | 1 (6.7 d) | 23 (10.5 d) | 18 (6.8 d) | 27 (28.7 d) |
| memory leak | 34 | 8 (4.9 d) | 29 (15.1 d) | 33 (13.4 d) | 34 (21.8 d) |
| OTA regression (never in training) | 28 | 0 (– d) | 7 (11.6 d) | 0 (– d) | 28 (16.4 d) |
| tyre leak | 37 | 0 (– d) | 15 (4.1 d) | 13 (3.8 d) | 37 (17.2 d) |

Fresh held-out fleets:

| Failure | Failures | DTC | AE | EDGE | R | A1 | ORACLE |
|---|---|---|---|---|---|---|---|
| 12 V battery | 23 | 20 (5.3 d) | 23 (31.0 d) | 23 (29.3 d) | 23 (29.3 d) | 23 (35.2 d) | 23 (44.9 d) |
| CAN harness | 27 | 14 (4.1 d) | 25 (16.1 d) | 22 (11.4 d) | 24 (13.7 d) | 27 (12.0 d) | 27 (26.0 d) |
| coolant pump | 32 | 0 (– d) | 30 (21.7 d) | 29 (16.5 d) | 31 (17.5 d) | 30 (19.4 d) | 32 (35.2 d) |
| coolant sensor | 28 | 0 (– d) | 22 (11.6 d) | 19 (7.8 d) | 21 (8.8 d) | 18 (9.0 d) | 28 (25.3 d) |
| memory leak | 33 | 3 (6.0 d) | 28 (11.7 d) | 31 (12.5 d) | 31 (12.5 d) | 32 (12.8 d) | 33 (20.1 d) |
| OTA regression (never in training) | 30 | 0 (– d) | 7 (8.8 d) | 1 (3.5 d) | 8 (12.4 d) | 0 (– d) | 30 (18.2 d) |
| tyre leak | 34 | 0 (– d) | 21 (6.6 d) | 19 (6.7 d) | 19 (6.7 d) | 20 (7.6 d) | 34 (18.8 d) |

### Upload policies at the same budget (dev)

| Upload policy | Failures with raw evidence before failure | MB per vehicle-month | Share of uploaded bytes from vehicles with an active fault |
|---|---|---|---|
| freeze frame on a DTC (status quo) | 37% | 0.00 | 100% |
| random, at the budget | 77% | 2.71 | 5% |
| score above a floor | 100% | 2.61 | 17% |
| value: score + novelty − repeats | 100% | 2.32 | 20% |

### On-device cost

Budget: 64 KB of flash for both models, 16 KB of activation memory, 2 M multiply-accumulates per 30-minute trip.

| Model | Shipped size | Activation memory | MACs | x86-64, µs per call (C++ runtime) | aarch64 parity under QEMU |
|---|---|---|---|---|---|
| Trip autoencoder, int8 (W8A8) | 3.2 KB | 578 B | 2,016 per trip | 0.70 | bit-exact |
| Distilled student AE, int8 | 1.9 KB | 578 B | 960 per trip | 0.47 | – |
| Log GRU, int8 weights | 7.8 KB | 1100 B | 5,472 per log line | 3.28 per line | max |Δ| 2.9e-06 nats |
<!-- results:end -->

## Reading the results

- **The status quo misses most failures, and the ones it catches it catches late.** Fixed thresholds fire when a pump is
  already overheating or a battery already cranks below 8 V. They are also clean: no false alerts. Everything learned in
  this repo has to earn its false alerts.
- **Logs carry the hard cases on the dev fleets.** Removing the log model (A1) costs most on coolant-sensor drift, where
  the plausibility and signal-jump lines separate a lying sensor from a weak pump, and it costs root-cause accuracy when
  only signals are used to name the part (A4).
- **Logs are also the most fragile input.** On the held-out fleets new firmware added benign lines the shipped vocabulary
  had never seen; the log channel then drove most false alerts, and a vehicle that had just alerted falsely could not
  alert again inside its refractory window when a real fault started. The log-free variant (A1) was the configuration I
  would have shipped on that evidence.
- **The per-vehicle baseline is what survives a change of climate.** Designs that compare a trip with the fleet's winter
  data (AE, A2, IF) raise false alerts by the dozen in a summer fleet; designs that compare a vehicle with its own first
  trips (A1, EDGE) do not, on the signal side.
- **int8 costs nothing measurable here.** The int8 design catches at least as many failures as its fp32 twin (A3) on
  every split; the distilled student (A7) is half the size and gives up some lead time on the held-out fleets.
- **Tyre leaks remain the weak spot.** Owners top up slow leaks, which resets the evidence, and the leak only becomes a
  failure when it turns into a flat. No design catches much more than half of them ahead of time; a pressure-decay model
  per wheel that carries across top-ups is the next thing to build.
- **Value-based uploading gets the same evidence for fewer bytes.** Random sampling at the same budget misses about a
  quarter of the failures' evidence; uploading on score alone spends more on repeats of what was already sent.

## The simulated fleet

`src/vhe/world/` is the ground truth, and nothing in `src/vhe/core/` may import it (`tests/test_boundaries.py`).

- **Vehicles**: two variants (radiator size, memory, tyre placard), driver aggressiveness, towing, garages with Wi-Fi scan
  storms, trip schedules, a shared day-to-day weather anomaly on top of season and time of day.
- **Physics, coarse on purpose**: a first-order coolant loop where the ECU drives fan and pump from the *measured*
  temperature, a 12 V battery with internal resistance that rises in the cold, ideal-gas tyres with seepage and owner
  top-ups, a memory pool that a leak drains and a crash refills, frame loss on the bus.
- **CAN**: five messages packed into 8-byte payloads per `config/vehicle.dbc` (one Motorola message) by an encoder written
  separately from the device's decoder, at 0.1 Hz.
- **Logs**: boot, periodic status, navigation, media, Bluetooth, GNSS loss in tunnels, OTA downloads, benign CAN error
  counters; firmware v2 adds three templates.
- **Faults** (each grows from onset to failure; the vehicle is repaired three days later):

| Fault | What changes |
|---|---|
| Coolant pump | Less flow: hotter under load, more fan; noisier, higher pump current; occasional speed-deviation lines. |
| Coolant sensor | The reading drifts up and spikes: fan and pump react to a temperature that is not there; plausibility lines. |
| 12 V battery | Rest voltage falls, internal resistance rises: deeper crank dips, longer charge acceptance; PMIC lines. |
| Tyre leak | One wheel loses pressure daily; top-ups reset it; the failure is a flat. |
| Memory leak | Free memory falls during a trip; allocation retries, then the low-memory killer. |
| CAN harness | One message loses frames in bursts; error-warning and bus-off lines. |
| OTA regression (held-out only) | After a firmware install, more CPU load and IPC timeout lines. Training never saw it. |

Splits: a training fleet (240 vehicles) for models, thresholds and workshop-labelled root causes; five dev fleets; five
held-out fleets in a warmer region on new firmware with the unseen fault (run once, locked); five fresh fleets from the
same distribution for the fix made afterwards (run once, locked).

## On the device

- **Budgets** live in `config/edge.yaml` and are tested (`tests/test_quant.py::test_fits_the_device_budget`).
- **Quantisation**: autoencoder weights per output channel, activations per tensor, scales from 2,000 calibration trips,
  int32 accumulation, float32 requantisation. The NumPy reference does the same float32 operations in the same order, and
  the C++ build disables FMA contraction (`-ffp-contract=off`), so the C++ output is identical, not merely close. The GRU
  keeps float32 activations; parity is to a few millionths of a nat.
- **Runtime** (`cpp/`): C++17, no allocation after `load()` (a test counts `operator new`), every blob read bounds-checked
  and CRC-verified, malformed blobs refused, NEON int8 dot products on Arm with identical integer results to the scalar
  path. CI builds it with `-Werror`, runs it under AddressSanitizer and UndefinedBehaviorSanitizer, and cross-compiles for
  aarch64 (`-mcpu=cortex-a53`) to run the parity tests under QEMU.
- **ONNX**: `models/ae_int8.onnx` is the same model as a QDQ graph. ONNX Runtime matches the reference with graph
  optimisation off; with it on, ORT fuses its own int8 kernels and agrees to within 2% of the group error.

## Limits

- The fleet is simulated. The physics is first-order, the fault effects are what I would expect a field engineer to
  recognise, not measured data, and fault prevalence is inflated (30% of vehicles) so each fleet has enough failures.
  False alerts are counted per healthy vehicle-day, so that rate is not inflated.
- Signals arrive at 0.1 Hz. A real bus at 10 to 100 Hz needs the same decoder plus on-board downsampling; transient
  events shorter than ten seconds (a crank dip) appear only through latched signals.
- Latency is measured on an x86-64 server core. The aarch64 build is checked for correctness under QEMU, not timed;
  on a Cortex-A53 expect several times the x86 figure, still far inside the budget.
- Feature extraction, template matching and the alert state machine run in Python here; only the models are ported to
  C++. Porting the rest is mechanical but not done.
- Thresholds are calibrated on training vehicles with no workshop record and root cause is learned from workshop labels:
  both assume warranty data the OEM has.
- The fix after the held-out run (R) was chosen after seeing that run. Its evaluation on fresh fleets is real, but weaker
  evidence than the first held-out run.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e . pytest ruff
pytest -q                                   # about 15 s
vhe train                                   # training fleet -> models/, thresholds, root cause (about 2 min)
vhe edge                                    # build cpp/, parity on x86-64 and (if installed) aarch64/QEMU, benchmark
vhe dev                                     # every design on the dev fleets; writes reports/dev.json and this README (about 3 min)
vhe falsealerts --split heldout2            # where one fleet's false alerts come from
vhe lock check

cmake -S cpp -B cpp/build && cmake --build cpp/build && (cd cpp/build && ctest)
cmake -S cpp -B cpp/build-arm -DCMAKE_TOOLCHAIN_FILE=toolchains/aarch64-linux-gnu.cmake   # needs g++-aarch64-linux-gnu, qemu-user
cd ui && npm ci && npm run dev              # dashboard over reports/*.json
```

## Layout

```
config/vehicle.dbc   the bus           config/edge.yaml   device settings and budgets    config/world.yaml   the fleet's hidden truth
src/vhe/core/        the product (device and cloud logic)      src/vhe/world/   the simulated fleet
src/vhe/lab/         designs, training, experiments, reports   cpp/             C++17 runtime, tools, tests, aarch64 toolchain
models/              shipped blobs, ONNX, templates, parity vectors          reports/   generated results and locks
ui/                  React dashboard                           docs/adr/        decisions
```
