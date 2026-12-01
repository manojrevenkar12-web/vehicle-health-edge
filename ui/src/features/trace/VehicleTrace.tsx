import { motion, useReducedMotion } from "framer-motion";
import { useId, useMemo, useState } from "react";
import { CALL, KIND, num } from "../../data/useReport";
import type { Trace } from "../../data/types";
import { Empty } from "../../shared/States";
import { color, dur, ease } from "../../theme/tokens";

const W = 960, H = 300, L = 48, R = 18, T = 34, B = 34;
const YMAX = 3;

function storyFor(t: Trace, design: string, label: string): string {
  const d = t.designs[design];
  if (!d) return "";
  const alertDays = d.alerts.map((i) => t.days[i]);
  if (t.kind == null || t.onset == null || t.fail == null) {
    return alertDays.length ? `${label} raised ${alertDays.length} false alert${alertDays.length > 1 ? "s" : ""} on this healthy vehicle.` : `${label} stayed quiet on this healthy vehicle.`;
  }
  const hits = d.alerts.filter((i) => t.days[i] >= t.onset! && t.days[i] < t.fail!);
  const early = alertDays.filter((x) => x < t.onset!).length;
  const pre = early ? ` It had already raised ${early} false alert${early > 1 ? "s" : ""} before the fault began.` : "";
  if (!hits.length) return `${label} did not alert before the failure.${pre}`;
  const i = hits[0];
  const lead = t.fail - t.days[i];
  const call = CALL[d.calls[String(i)]] ?? d.calls[String(i)] ?? "–";
  return `${label} alerted on day ${Math.floor(t.days[i])}, ${num(lead, 0)} days before the failure, and named it ${call}.${pre}`;
}

export function VehicleTrace({ traces, preferRefresh = false }: { traces: Trace[]; preferRefresh?: boolean }) {
  const ordered = useMemo(() => [...traces].sort((a, b) => (a.kind == null ? 1 : 0) - (b.kind == null ? 1 : 0) || String(a.kind).localeCompare(String(b.kind))), [traces]);
  const [vid, setVid] = useState<number | null>(null);
  const [compare, setCompare] = useState(true);
  const reduce = useReducedMotion();
  const clip = useId().replace(/:/g, "");
  const t = ordered.find((x) => x.vid === vid) ?? ordered[0];
  if (!t) return <Empty title="No vehicle traces in this report." hint="Run vhe dev to record one vehicle per failure mode." />;

  const primary = preferRefresh && t.designs.R ? "R" : "EDGE";
  const pLabel = primary === "R" ? "The monitor with vocabulary refresh" : "The on-device monitor";
  const horizon = Math.max(150, Math.ceil(t.days[t.days.length - 1] ?? 150));
  const x = (d: number) => L + (d / horizon) * (W - L - R);
  const y = (s: number) => T + (1 - Math.min(s, YMAX) / YMAX) * (H - T - B);
  const series = (name: string) => {
    const d = t.designs[name];
    return d ? d.score.map((s, i) => ({ i, day: t.days[i], v: s / d.theta })) : [];
  };
  const P = series(primary), C = series("AE");
  const pd = t.designs[primary];

  return (
    <div>
      <div className="picker" role="group" aria-label="Vehicle">
        {ordered.map((v) => (
          <button key={v.vid} aria-pressed={v.vid === t.vid} onClick={() => setVid(v.vid)}>
            {v.kind ? KIND[v.kind] ?? v.kind : "Healthy vehicle"}
          </button>
        ))}
      </div>
      <div className="trace">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Trip scores for vehicle ${t.vid} over ${horizon} days`}>
          <defs>
            <clipPath id={clip}>
              <motion.rect key={t.vid} x={L} y={0} height={H} initial={{ width: reduce ? W : 0 }} animate={{ width: W - L - R + 4 }}
                transition={{ duration: reduce ? 0 : 0.6, ease: ease.out }} />
            </clipPath>
          </defs>
          {t.onset != null && t.fail != null && (
            <g>
              <rect x={x(t.onset)} y={T} width={Math.max(2, x(Math.min(t.fail, horizon)) - x(t.onset))} height={H - T - B} fill={color.amberBand} />
              <text className="label" x={x(t.onset) + 6} y={H - B - 8} fill={color.amber}>fault developing</text>
              <line x1={x(t.fail)} x2={x(t.fail)} y1={T - 6} y2={H - B} stroke={color.red} strokeWidth={2} />
              <text className="label" x={x(t.fail) + 6} y={T - 10} fill={color.red}>failure, day {Math.floor(t.fail)}</text>
            </g>
          )}
          <g className="axis">
            {[0, 1, 2, 3].map((v) => (
              <g key={v}>
                <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={v === 1 ? color.ink : color.rule} strokeDasharray={v === 1 ? "5 4" : undefined} strokeWidth={1} />
                <text x={L - 8} y={y(v) + 4} textAnchor="end">{v === 3 ? "≥3" : v}</text>
              </g>
            ))}
            <text x={W - R} y={y(1) - 6} textAnchor="end" fill={color.ink}>alert threshold</text>
            {Array.from({ length: Math.floor(horizon / 30) + 1 }, (_, k) => k * 30).map((d) => (
              <text key={d} x={x(d)} y={H - B + 18} textAnchor="middle">day {d}</text>
            ))}
            <text x={12} y={T + (H - T - B) / 2} transform={`rotate(-90 12 ${T + (H - T - B) / 2})`} textAnchor="middle">trip score ÷ threshold</text>
          </g>
          <g clipPath={`url(#${clip})`}>
            {compare && C.map((p) => <circle key={`c${p.i}`} cx={x(p.day)} cy={y(p.v)} r={2.2} fill="none" stroke={color.compare} strokeWidth={1} />)}
            {P.map((p) => <circle key={`p${p.i}`} cx={x(p.day)} cy={y(p.v)} r={2.4} fill={color.signal} />)}
            {compare && t.designs.AE?.alerts.map((i) => (
              <path key={`ca${i}`} d={`M${x(t.days[i]) - 5},${H - B - 2} l5,-8 l5,8 z`} fill={color.compare} />
            ))}
          </g>
          {pd?.alerts.map((i, k) => (
            <motion.g key={`${t.vid}-a${i}`} initial={{ opacity: reduce ? 1 : 0, scale: reduce ? 1 : 0.4 }} animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: reduce ? 0 : 0.6 * (t.days[i] / horizon) + 0.05 * k, duration: dur.quick, ease: ease.out }}
              style={{ transformOrigin: `${x(t.days[i])}px ${y(P[i].v)}px` }}>
              <line x1={x(t.days[i])} x2={x(t.days[i])} y1={y(P[i].v)} y2={T + 22 + 16 * (k % 2)} stroke={color.amber} strokeWidth={1.5} />
              <circle cx={x(t.days[i])} cy={y(P[i].v)} r={6.5} fill={color.amber} stroke={color.panel} strokeWidth={2} />
              <text className="label" x={x(t.days[i]) + (x(t.days[i]) > W - 180 ? -6 : 6)} y={T + 26 + 16 * (k % 2)} fill={color.ink}
                textAnchor={x(t.days[i]) > W - 180 ? "end" : "start"}>{CALL[pd.calls[String(i)]] ?? pd.calls[String(i)]}</text>
            </motion.g>
          ))}
        </svg>
        <label className="toggle">
          <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
          Show the fleet-baseline autoencoder (hollow dots; triangles are its alerts)
        </label>
        <p className="story">
          {storyFor(t, primary, pLabel)} {compare && storyFor(t, "AE", "The fleet-baseline autoencoder")}
        </p>
      </div>
    </div>
  );
}
