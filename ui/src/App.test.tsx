import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { App } from "./App";
import type { Report, Stats } from "./data/types";

const s = (caught: number, failures: number, fa: number): Stats => ({
  vehicles: 150, failures, caught, recall: caught / failures, median_lead_days: 12, rc_accuracy: 0.9, false_per_1000: fa, evidence: 1,
  mb_per_vehicle_month: 2.3, active_byte_share: 0.2,
});
const fixture = (fa: number): Report => ({
  split: "dev", seeds: [1], generated: "2026-12-01", vehicles: 150, months: 5,
  designs: { DTC: "threshold monitors", AE: "fleet autoencoder", EDGE: "on-device monitor", ORACLE: "oracle" },
  table: { DTC: s(10, 40, 0), AE: s(30, 40, 0.5), EDGE: s(38, 40, fa), ORACLE: s(40, 40, 0) },
  by_kind: { DTC: { coolant_pump: s(0, 5, 0) }, AE: { coolant_pump: s(4, 5, 0) }, EDGE: { coolant_pump: s(5, 5, 0) } },
  kinds: ["coolant_pump"],
  traces: [{
    vid: 7, kind: "coolant_pump", onset: 40, fail: 80, days: [10, 50, 60, 70],
    designs: { EDGE: { theta: 3, score: [1, 4, 5, 6], alerts: [2], calls: { "2": "coolant_pump" } }, AE: { theta: 2, score: [1, 1, 3, 3], alerts: [], calls: {} } },
  }],
  edge: {
    manifest: { sizes: { "ae_int8.vhm": 3244, "log_gru_int8.vhm": 7972 }, ae_macs: 2016, student_macs: 960, gru_macs_per_line: 5472, arena_bytes: { ae: 578, gru: 1100 } },
    bench: { models: { ae: { us: 0.7 }, gru: { us_per_line: 3.1 } }, host: { ae: "bit-exact", gru: "max |Δ| 2.9e-06 nats" }, aarch64: { ae: "bit-exact", gru: "max |Δ| 2.9e-06 nats" } },
    budgets: { model_flash_kb: 64, arena_kb: 16, macs_per_trip: 2000000 },
  },
});

function mockFetch(map: Record<string, Report | number>) {
  globalThis.fetch = vi.fn(async (url: string) => {
    const k = Object.keys(map).find((x) => String(url).includes(`/${x}`));
    const v = k ? map[k] : 404;
    if (typeof v === "number") return { ok: false, status: v, json: async () => ({}) } as Response;
    return { ok: true, status: 200, json: async () => v } as Response;
  }) as never;
}

test("loading, then the vehicle story and the scoreboard", async () => {
  mockFetch({ "dev.json": fixture(0.5) });
  render(<App />);
  expect(screen.getByRole("status").textContent).toMatch(/Reading/);
  expect(await screen.findByText(/One failure, trip by trip/)).toBeTruthy();
  expect(screen.getByText(/alerted on day 60, 20 days before the failure, and named it coolant pump/)).toBeTruthy();
  expect(screen.getByText(/38 of 40/)).toBeTruthy();
  expect(screen.getAllByText(/AE bit-exact/)).toHaveLength(2);
});

test("a fleet over its false-alert budget is called out", async () => {
  mockFetch({ "dev.json": fixture(0.5), "heldout.json": { ...fixture(8.7), split: "heldout" } });
  render(<App />);
  await screen.findByText(/One failure/);
  fireEvent.click(screen.getByRole("tab", { name: "Held-out" }));
  expect(await screen.findByText(/Over budget/)).toBeTruthy();
  expect(screen.getAllByText(/17× budget/).length).toBeGreaterThan(0);
});

test("a fleet that has not been run explains why", async () => {
  mockFetch({ "dev.json": fixture(0.5) });
  render(<App />);
  await screen.findByText(/One failure/);
  fireEvent.click(screen.getByRole("tab", { name: "Fresh held-out, after the fix" }));
  expect(await screen.findByText(/have not been run/)).toBeTruthy();
});

test("a broken report shows an error", async () => {
  mockFetch({ "dev.json": 500 });
  render(<App />);
  await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/HTTP 500/));
});
