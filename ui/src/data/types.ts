export type Stats = {
  label?: string;
  vehicles: number;
  failures: number;
  caught: number;
  recall: number | null;
  median_lead_days: number | null;
  rc_accuracy: number | null;
  false_per_1000: number | null;
  evidence: number | null;
  mb_per_vehicle_month: number;
  active_byte_share: number | null;
};

export type DesignTrace = { theta: number; score: number[]; alerts: number[]; calls: Record<string, string> };
export type Trace = { vid: number; kind: string | null; onset: number | null; fail: number | null; days: number[]; designs: Record<string, DesignTrace> };

export type Edge = {
  manifest?: { sizes: Record<string, number>; ae_macs: number; student_macs: number; gru_macs_per_line: number; arena_bytes: Record<string, number> };
  bench?: {
    models: { ae?: { us: number }; student?: { us: number }; gru?: { us_per_line: number } };
    host?: Record<string, string>;
    aarch64?: Record<string, string>;
    cpu?: string;
  };
  budgets: { model_flash_kb: number; arena_kb: number; macs_per_trip: number };
};

export type Report = {
  split: string;
  seeds: number[];
  generated: string;
  vehicles: number;
  months: number;
  designs: Record<string, string>;
  table: Record<string, Stats>;
  by_kind: Record<string, Record<string, Stats>>;
  kinds: string[];
  traces: Trace[];
  edge: Edge;
};

export type Split = "dev" | "heldout" | "heldout2";
