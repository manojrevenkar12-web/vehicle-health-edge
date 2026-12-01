import { KIND, num } from "../../data/useReport";
import type { Report } from "../../data/types";
import { color } from "../../theme/tokens";

const SHOW: [string, string][] = [["DTC", "Monitors"], ["AE", "Fleet AE"], ["EDGE", "On-device"], ["R", "+ refresh"]];

export function Modes({ report }: { report: Report }) {
  const designs = SHOW.filter(([d]) => report.by_kind[d]);
  return (
    <div className="modes">
      {report.kinds.map((k) => (
        <div className="mode" key={k}>
          <h3>{KIND[k] ?? k}</h3>
          {designs.map(([d, label]) => {
            const s = report.by_kind[d][k];
            const share = s && s.failures ? s.caught / s.failures : 0;
            return (
              <div className="row" key={d}>
                <span>{label}</span>
                <div className="bar" aria-hidden="true"><span style={{ width: `${share * 100}%`, background: d === "DTC" ? color.compare : color.signal }} /></div>
                <span>{s ? `${s.caught}/${s.failures}` : "–"}{s?.median_lead_days != null ? ` · ${num(s.median_lead_days, 0)}d` : ""}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
