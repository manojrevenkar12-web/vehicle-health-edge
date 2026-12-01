import { useState } from "react";
import { num, pct } from "../../data/useReport";
import type { Report } from "../../data/types";
import { color } from "../../theme/tokens";

const MAIN = ["DTC", "IF", "AE", "EDGE", "R", "ORACLE"];
const ABLATIONS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"];
const SHORT: Record<string, string> = {
  DTC: "Threshold monitors", IF: "Isolation Forest", AE: "Fleet autoencoder", EDGE: "On-device monitor", R: "With vocabulary refresh", ORACLE: "Oracle",
  A1: "Without logs", A2: "Fleet baseline only", A3: "fp32, not int8", A4: "Root cause from signals", A5: "Upload on score", A6: "Upload at random", A7: "Distilled student",
};

export function Scoreboard({ report, budget }: { report: Report; budget: number }) {
  const [all, setAll] = useState(false);
  const names = [...MAIN, ...(all ? ABLATIONS : [])].filter((d) => report.table[d]);
  const cap = budget * 10;
  return (
    <div>
      <table className="board">
        <thead>
          <tr>
            <th>Design</th>
            <th>Failures caught at least two days ahead</th>
            <th>Median lead</th>
            <th>Root cause right</th>
            <th>False alerts per 1,000 healthy vehicle-days (line: budget)</th>
            <th>Evidence uploaded before failure</th>
          </tr>
        </thead>
        <tbody>
          {names.map((d) => {
            const r = report.table[d];
            const fa = r.false_per_1000 ?? 0;
            const over = fa > budget * 1.5;
            return (
              <tr key={d} className={d === "EDGE" || d === "R" ? "ours" : undefined}>
                <td>
                  <span className="name">{SHORT[d] ?? d}</span>
                  <span className="sub">{report.designs[d]}</span>
                </td>
                <td>
                  <div className="cell-num">{r.caught} of {r.failures} · {pct(r.recall)}</div>
                  <div className="bar" aria-hidden="true"><span style={{ width: pct(r.recall), background: d === "ORACLE" ? color.compare : color.signal }} /></div>
                </td>
                <td>{num(r.median_lead_days)} days</td>
                <td>{pct(r.rc_accuracy)}</td>
                <td>
                  <div className={over ? "over" : "cell-num"}>{num(fa, 2)}{over ? ` · ${Math.round(fa / budget)}× budget` : ""}</div>
                  <div className="bar" aria-hidden="true">
                    <span style={{ width: `${Math.min(100, (fa / cap) * 100)}%`, background: over ? color.red : color.green }} />
                    <i className="tick" style={{ left: `${(budget / cap) * 100}%` }} />
                  </div>
                </td>
                <td>{pct(r.evidence)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <button className="more" onClick={() => setAll((v) => !v)} aria-expanded={all}>
        {all ? "Hide the ablations" : "Show the ablations: without logs, fleet baseline, fp32, upload policies, student model"}
      </button>
    </div>
  );
}
