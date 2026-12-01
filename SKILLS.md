# SKILLS.md

## Add a signal
1. Add the `SG_` line to `config/vehicle.dbc` (the parser refuses overlaps) and produce it in `src/vhe/world/fleet.py`.
2. Add the feature to `FEATURES` in `src/vhe/core/features.py` with its group, and compute it in `trip_features`.
3. `vhe train && vhe edge && vhe dev`. The blob format carries the feature count, so the C++ runtime needs no change.

## Add a failure mode
1. Add it under `faults.kinds` in `config/world.yaml` and to the splits that should have it.
2. Give it physics in `simulate_vehicle` and, if it would log, lines in `src/vhe/world/logs.py`.
3. If the OEM has a monitor for it, add the DTC to `src/vhe/core/dtc.py`.
4. `pytest tests/test_world.py`, then `vhe train && vhe dev`.

## Ship a new firmware's log lines
Run `vhe falsealerts` on a fleet with the new firmware. Lines the fleet reports widely are muted by `FleetVocabulary`
after a week; to avoid that week, add the release's templates to the training logs and run `vhe train`.

## Port a model change to the device
1. Change the model in `src/vhe/core/models.py` and its int8 form and blob in `src/vhe/core/quant.py`.
2. Mirror the arithmetic in `cpp/src/runtime.cpp` in the same float32 operation order.
3. `vhe train && vhe edge`; `ctest` must report the autoencoder bit-exact and the GRU within 1e-3 nats, on x86-64 and aarch64.

## Add a design to the comparison
Add it to `DESIGNS` in `src/vhe/lab/designs.py` (it must decide on observations only), then `vhe train && vhe dev`.
Never rerun a locked held-out split; add a new split instead and say why in an ADR.
