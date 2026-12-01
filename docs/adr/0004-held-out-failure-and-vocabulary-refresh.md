# 4. What the held-out run broke, and the fix tested on fresh fleets

## Context
The held-out fleets ran on firmware v2, which logs three benign templates the shipped vocabulary never saw. The log
model scored every such line as surprising. The full design exceeded its false-alert budget many times over, and because
an alert starts a refractory period, vehicles that had just alerted falsely could not alert when a real fault (including
the unseen OTA regression) began. `vhe falsealerts --split heldout` shows the log channel behind almost all of them.

## Decision
Keep the locked result as it is in the README. Add a cloud-side fleet vocabulary refresh (`vhe.core.vocab`): trip
summaries carry the masked shapes of novel lines; a shape reported by at least 30% of the vehicles active in the last
seven days is muted fleet-wide from the next day. A shape only a subset reports stays novel, which is where faults and
partial regressions show up. Evaluate it as design R on a second set of held-out fleets (`heldout2`, new seeds, same
distribution), run once and locked.

## Consequences
R recovers recall and catches some of the OTA regressions, and in the fleet `vhe falsealerts` examines its false
alerts after the first week are close to budget. Its remaining false alerts fall in the first week, before a week of summaries exists. Shipping each release's
log templates with the release would close that gap. Because R was chosen after seeing the first held-out run, its
evidence is weaker than that run's; the README says so.
