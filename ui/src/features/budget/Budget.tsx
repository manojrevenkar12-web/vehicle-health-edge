import { num } from "../../data/useReport";
import type { Edge } from "../../data/types";
import { Empty } from "../../shared/States";
import { color } from "../../theme/tokens";

const kb = (b: number) => `${(b / 1024).toFixed(1)} KB`;

export function Budget({ edge }: { edge: Edge }) {
  const m = edge.manifest, b = edge.bench, bud = edge.budgets;
  if (!m) return <Empty title="No model manifest in this report." hint="Run vhe train, then vhe dev." />;
  const ae = m.sizes["ae_int8.vhm"], gru = m.sizes["log_gru_int8.vhm"];
  const flash = bud.model_flash_kb * 1024, arena = bud.arena_kb * 1024;
  const macs = m.ae_macs + m.gru_macs_per_line * 80;
  const ok = (v?: string) => v === "bit-exact" || (v ?? "").startsWith("max");
  return (
    <div className="budget">
      <div className="meter">
        <h3>Flash for models</h3>
        <div className="track" role="img" aria-label={`${kb(ae + gru)} of ${bud.model_flash_kb} KB`}>
          <span style={{ width: `${(ae / flash) * 100}%`, background: color.signal }} />
          <span style={{ width: `${(gru / flash) * 100}%`, background: color.amber }} />
        </div>
        <dl>
          <dt>Autoencoder, int8</dt><dd>{kb(ae)}</dd>
          <dt>Log GRU, int8 weights</dt><dd>{kb(gru)}</dd>
          <dt>Budget</dt><dd>{bud.model_flash_kb} KB</dd>
        </dl>
      </div>
      <div className="meter">
        <h3>Activation memory</h3>
        <div className="track" role="img" aria-label={`${m.arena_bytes.ae + m.arena_bytes.gru} bytes of ${bud.arena_kb} KB`}>
          <span style={{ width: `${(m.arena_bytes.ae / arena) * 100}%`, background: color.signal }} />
          <span style={{ width: `${(m.arena_bytes.gru / arena) * 100}%`, background: color.amber }} />
        </div>
        <dl>
          <dt>Allocated once at load</dt><dd>{m.arena_bytes.ae + m.arena_bytes.gru} bytes</dd>
          <dt>Allocations while scoring</dt><dd>none (tested)</dd>
          <dt>Budget</dt><dd>{bud.arena_kb} KB</dd>
        </dl>
      </div>
      <div className="meter">
        <h3>Compute per 30-minute trip</h3>
        <div className="track" role="img" aria-label={`${macs} of ${bud.macs_per_trip} multiply-accumulates`}>
          <span style={{ width: `${Math.max(0.5, (macs / bud.macs_per_trip) * 100)}%`, background: color.signal }} />
        </div>
        <dl>
          <dt>Multiply-accumulates</dt><dd>{(macs / 1000).toFixed(0)} k of {(bud.macs_per_trip / 1e6).toFixed(0)} M (80 log lines)</dd>
          <dt>x86-64, autoencoder</dt><dd>{num(b?.models.ae?.us, 2)} µs per trip</dd>
          <dt>x86-64, log GRU</dt><dd>{num(b?.models.gru?.us_per_line, 2)} µs per line</dd>
        </dl>
      </div>
      <div className="meter">
        <h3>C++ runtime against the Python reference</h3>
        <p className="note" style={{ margin: "6px 0 10px" }}>Same blobs, same parity vectors; aarch64 is cross-compiled for Cortex-A53 with NEON and run under QEMU.</p>
        <dl>
          <dt>x86-64</dt>
          <dd><span className={`badge ${ok(b?.host?.ae) ? "" : "bad"}`}>AE {b?.host?.ae ?? "not run"}</span><span className={`badge ${ok(b?.host?.gru) ? "" : "bad"}`}>GRU {b?.host?.gru ?? "not run"}</span></dd>
          <dt>aarch64</dt>
          <dd><span className={`badge ${ok(b?.aarch64?.ae) ? "" : "bad"}`}>AE {b?.aarch64?.ae ?? "not run"}</span><span className={`badge ${ok(b?.aarch64?.gru) ? "" : "bad"}`}>GRU {b?.aarch64?.gru ?? "not run"}</span></dd>
        </dl>
      </div>
    </div>
  );
}
