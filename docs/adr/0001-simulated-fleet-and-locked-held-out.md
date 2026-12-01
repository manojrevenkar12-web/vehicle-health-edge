# 1. A simulated fleet with a hidden truth, and held-out fleets that run once

## Context
Field data with labelled failure onsets does not exist outside an OEM. Without onsets there is no lead time, and without
healthy-vehicle exposure there is no false-alert rate. Both are what an OEM pays for.

## Decision
Simulate the fleet (`src/vhe/world/`) with the fault onset, failure time and severity per trip held as truth, and keep
the device code unable to see it (`tests/test_boundaries.py`). Compare every design on the same trip records. Calibrate
every learned design to the same false-alert budget on a separate training fleet, using only what warranty data gives an
OEM: which training vehicles had no workshop visit, and what the workshop found for those that did.

Dev fleets are for development. Held-out fleets differ the way a real rollout would (another climate, new firmware, a
failure mode training never had), run once, and are locked by a hash of their report.

## Consequences
The numbers are only as good as the simulator; the README's limits section says what is coarse. A design that is tuned
until it wins on dev still has to face fleets it never saw.
