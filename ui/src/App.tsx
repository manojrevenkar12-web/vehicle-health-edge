import { useState } from "react";
import { pct } from "./data/useReport";
import { useReport } from "./data/useReport";
import type { Report, Split } from "./data/types";
import { Budget } from "./features/budget/Budget";
import { Modes } from "./features/modes/Modes";
import { Scoreboard } from "./features/scoreboard/Scoreboard";
import { VehicleTrace } from "./features/trace/VehicleTrace";
import { Empty, ErrorState, Loading } from "./shared/States";

const BUDGET = 0.5;
const SPLITS: { id: Split; label: string; about: string }[] = [
  { id: "dev", label: "Dev fleets", about: "Five fleets like the training fleet: temperate region, firmware v1." },
  { id: "heldout", label: "Held-out", about: "Run once and locked: a warmer region in summer, firmware v2, and an OTA regression training never had." },
  { id: "heldout2", label: "Fresh held-out, after the fix", about: "New fleets from the held-out distribution, for the vocabulary refresh added after the held-out run. Run once and locked." },
];

function Body({ report, split }: { report: Report; split: Split }) {
  const e = report.table.EDGE;
  const fixed = split === "heldout2" && report.table.R ? report.table.R : null;
  const shown = fixed ?? e;
  const broke = (shown.false_per_1000 ?? 0) > BUDGET * 3;
  return (
    <>
      {broke && (
        <div className="banner" role="note">
          <strong>Over budget.</strong>{" "}
          {fixed
            ? `With the vocabulary refresh the monitor still raised ${shown.false_per_1000?.toFixed(2)} false alerts per 1,000 healthy vehicle-days here, against a budget of ${BUDGET}. Almost all of them fall in the first week, before a week of trip summaries exists to mute firmware v2's new log lines (vhe falsealerts).`
            : `The on-device monitor raised ${shown.false_per_1000?.toFixed(2)} false alerts per 1,000 healthy vehicle-days here, against a budget of ${BUDGET}. Firmware v2 logs lines the shipped vocabulary never saw, and the log model scores each one as surprising; a vehicle that has just alerted falsely cannot alert again for 30 days.`}
        </div>
      )}
      <section>
        <h2>One failure, trip by trip</h2>
        <p className="lede">
          Each dot is one trip, scored on the vehicle at ignition-off. Amber lamps are alerts, labelled with the subsystem the monitor named.
          One vehicle per failure mode from the first {split === "dev" ? "dev" : "held-out"} fleet.
        </p>
        <VehicleTrace traces={report.traces} preferRefresh={split === "heldout2"} />
      </section>
      <section>
        <h2>Every design on the same {report.vehicles.toLocaleString("en-GB")} vehicles</h2>
        <p className="lede">
          Learned designs are calibrated on a separate training fleet to {BUDGET} false alerts per 1,000 healthy vehicle-days. The on-device monitor caught{" "}
          {pct(e.recall)} of failures here; the oracle shows what alerting on the first faulty trip would give.
        </p>
        <Scoreboard report={report} budget={BUDGET} />
      </section>
      <section>
        <h2>By failure mode</h2>
        <p className="lede">Caught at least two days ahead, of failures, with median lead in days.</p>
        <Modes report={report} />
      </section>
      <section>
        <h2>What it costs the vehicle</h2>
        <p className="lede">Both models as shipped, against the budgets in <code>config/edge.yaml</code>.</p>
        <Budget edge={report.edge} />
      </section>
    </>
  );
}

export function App() {
  const [split, setSplit] = useState<Split>("dev");
  const load = useReport(split);
  const meta = SPLITS.find((s) => s.id === split)!;
  return (
    <main className="page">
      <header className="masthead">
        <div>
          <h1>vehicle-health-edge</h1>
          <p>Health monitoring that runs on the vehicle: CAN decoded by DBC, logs mined into templates, int8 models, a named subsystem, and a decision about what to upload.</p>
        </div>
        <div className="tabs" role="tablist" aria-label="Fleets">
          {SPLITS.map((s) => (
            <button key={s.id} role="tab" aria-selected={s.id === split} onClick={() => setSplit(s.id)}>{s.label}</button>
          ))}
        </div>
      </header>
      <p className="note" style={{ marginTop: 12 }}>{meta.about}</p>
      {load.status === "loading" && <Loading what={`the ${meta.label.toLowerCase()} report`} />}
      {load.status === "error" && <ErrorState message={load.message} />}
      {load.status === "missing" && <Empty title={`${meta.label} have not been run.`} hint=" Held-out fleets run once; see vhe heldout and vhe heldout2." />}
      {load.status === "ready" && <Body report={load.report} split={split} />}
    </main>
  );
}
