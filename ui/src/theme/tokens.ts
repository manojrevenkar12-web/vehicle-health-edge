// Colours follow the instrument cluster: amber for a warning lamp, red for a failure, blue for the measured signal.
export const color = {
  paper: "#F3F5F4",
  panel: "#FFFFFF",
  ink: "#17212B",
  muted: "#5B6872",
  rule: "#C9D1D6",
  signal: "#1F5FA8",
  signalSoft: "#A9C1DE",
  compare: "#8A96A0",
  amber: "#C98200",
  amberBand: "#F7EBD0",
  red: "#B3261E",
  green: "#2F7D4F",
} as const;

export const ease = { out: [0.2, 0, 0, 1] as const, standard: [0.4, 0, 0.2, 1] as const };
export const dur = { quick: 0.18, standard: 0.28, emphasised: 0.45 };
