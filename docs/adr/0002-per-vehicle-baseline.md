# 2. Compare a vehicle with itself: its own level, the fleet's spread

## Context
Vehicles differ more from each other than a slow fault changes one of them: an aggressive driver runs hotter, an older
battery cranks lower, one tyre sits a few kPa off. Fleet-normalised scores flag those vehicles forever, and the fleet
distribution learned in winter does not hold in summer.

## Decision
For each score channel, after twenty trips the vehicle's level is the median of those trips; it then follows the
vehicle slowly and only on unremarkable trips, so a fault that develops over weeks is not absorbed. The spread is not
estimated per vehicle (twenty trips cannot estimate a tail); it is the fleet's pooled within-vehicle spread. A workshop
visit resets the level.

## Consequences
On the held-out fleets in a warmer climate the signal-only per-vehicle design stays near its false-alert budget while
fleet-normalised designs exceed it many times over. The baseline costs a few days of lead time on some faults, and a
vehicle that is already faulty in its first twenty trips is judged against the fleet until then.
