import { useEffect, useState } from "react";
import type { Report, Split } from "./types";

export type Load = { status: "loading" } | { status: "error"; message: string } | { status: "missing" } | { status: "ready"; report: Report };

export function useReport(split: Split): Load {
  const [state, setState] = useState<Load>({ status: "loading" });
  useEffect(() => {
    let alive = true;
    setState({ status: "loading" });
    fetch(`./data/${split}.json`)
      .then(async (r) => {
        if (r.status === 404) return { status: "missing" } as Load;
        if (!r.ok) throw new Error(`The ${split} report could not be read (HTTP ${r.status}).`);
        return { status: "ready", report: (await r.json()) as Report } as Load;
      })
      .catch((e: Error) => ({ status: "error", message: e.message }) as Load)
      .then((s) => alive && setState(s));
    return () => {
      alive = false;
    };
  }, [split]);
  return state;
}

export const pct = (x: number | null | undefined, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const num = (x: number | null | undefined, d = 1) => (x == null ? "–" : x.toFixed(d));

export const KIND: Record<string, string> = {
  battery_12v: "12 V battery",
  can_harness: "CAN harness",
  coolant_pump: "Coolant pump",
  coolant_sensor: "Coolant sensor drift",
  memory_leak: "Memory leak",
  tire_leak: "Tyre leak",
  ota_regression: "OTA regression",
};
export const CALL: Record<string, string> = { ...Object.fromEntries(Object.entries(KIND).map(([k, v]) => [k, v.toLowerCase()])), unknown: "unknown" };
