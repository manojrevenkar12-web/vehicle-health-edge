"""Kernel and application log lines one trip produces, from the trip's hidden state."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WHEELS = ("FL", "FR", "RL", "RR")


@dataclass
class TripLogContext:
    duration_s: float
    variant: str
    firmware: str
    nav: bool
    media: bool
    garage: bool
    ota_install: bool
    kind: str | None
    severity: float
    max_coolant_meas: float
    pump_deviation: float
    ect_jumps: int
    crank_min_v: float
    low_wheel: str | None
    low_wheel_kpa: float
    alloc_retry_t: list[float] = field(default_factory=list)
    crash_t: list[float] = field(default_factory=list)
    drop_ratio: float = 0.0
    benign_can_errors: bool = False
    tunnel: bool = False


def _mac(rng) -> str:
    return ":".join(f"{x:02x}" for x in rng.integers(0, 256, 6))


def trip_logs(rng: np.random.Generator, c: TripLogContext) -> list[str]:
    ev: list[tuple[float, str]] = []
    add = ev.append
    pid = int(rng.integers(300, 4000))
    # boot
    add((0.0, "kernel: Booting Linux on physical CPU 0x0000000000 [0x410fd034]"))
    add((0.02, f"kernel: Machine model: Vehicle HPC rev {'B1' if c.variant == 'A' else 'B2'}"))
    add((0.9, "systemd[1]: Started Vehicle HAL service."))
    add((1.0, "systemd[1]: Started CAN gateway daemon."))
    add((1.1, "can0: bitrate 500000 sample-point 0.875"))
    add((1.12, "can1: bitrate 500000 sample-point 0.875"))
    add((1.6, f"gnss: receiver started fw={rng.choice(['3.21', '3.22'])}"))
    add((2.1, f"vhal: ready after {int(rng.normal(1800, 150))} ms"))
    if c.firmware == "v2":
        add((2.2, f"vhal: property 0x{int(rng.integers(0x11400000, 0x11500000)):08x} subscribers={int(rng.integers(1, 6))}"))
        add((2.3, f"dlt: log level changed to {rng.choice(['info', 'warn'])}"))
    if c.garage and rng.random() < 0.6:
        for _ in range(int(rng.integers(8, 26))):
            add((rng.uniform(2.5, 60), f"wpa_supplicant[{pid + 7}]: wlan0: CTRL-EVENT-SCAN-STARTED"))
    if rng.random() < 0.7:
        add((rng.uniform(3, 15), f"bluetooth: hci0: connected {_mac(rng)}"))
    if c.nav:
        add((rng.uniform(15, 40), f"nav: route calculated in {int(rng.lognormal(5.5, 0.4))} ms"))
        for _ in range(int(rng.poisson(c.duration_s / 1500))):
            add((rng.uniform(60, c.duration_s), f"nav: route recalculated in {int(rng.lognormal(5.2, 0.4))} ms"))
    if c.media:
        add((rng.uniform(5, 30), f"media: playback started codec={rng.choice(['aac', 'mp3', 'opus'])}"))
    # periodic status
    t = rng.uniform(60, 140)
    while t < c.duration_s - 5:
        add((t, f"gnss: fix sats={int(rng.integers(6, 18))} hdop={rng.uniform(0.6, 2.4):.1f}"))
        add((t + 0.3, f"vhal: published {int(rng.integers(180, 260))} properties in {int(rng.integers(3, 14))} ms"))
        add((t + 0.5, f"thermal: soc zone0 temp={int(rng.normal(52000, 4000))} mC"))
        t += rng.uniform(100, 160)
    if c.firmware == "v2":
        t, seq = rng.uniform(200, 320), 1
        while t < c.duration_s - 5:
            add((t, f"diag: heartbeat seq={seq} ok"))
            t, seq = t + rng.uniform(270, 330), seq + 1
    if c.tunnel:
        t0 = rng.uniform(120, max(130, c.duration_s - 60))
        add((t0, "gnss: fix lost"))
        add((t0 + rng.uniform(20, 90), f"gnss: fix sats={int(rng.integers(4, 9))} hdop={rng.uniform(1.5, 4.0):.1f}"))
    if c.ota_install:
        n = 30
        for i in range(1, n + 1):
            add((30 + i * 8.0, f"ota: download chunk {i}/{n} verified"))
        add((30 + n * 8.0 + 4, f"ota: install complete version={'2.4.1' if c.firmware == 'v1' else '3.0.2'}"))
        add((30 + n * 8.0 + 5, "systemd[1]: Reached target Update Finished."))
    if c.benign_can_errors:
        add((rng.uniform(10, c.duration_s), f"can1: rx error count={int(rng.integers(1, 9))} state=error-active"))

    # what faults leave in the logs
    s = c.severity
    if c.max_coolant_meas > 105:
        add((rng.uniform(c.duration_s * 0.4, c.duration_s), f"thermal: coolant high warning temp={c.max_coolant_meas:.0f} C"))
    if c.kind == "coolant_pump" and rng.random() < 0.6 * s:
        add((rng.uniform(120, c.duration_s), f"pump: speed deviation {c.pump_deviation:.0f}% at duty {int(rng.integers(50, 100))}%"))
    if c.kind == "coolant_sensor" and s > 0.25 and rng.random() < s:
        add((rng.uniform(60, c.duration_s), f"ecm: ect plausibility check failed delta={rng.uniform(6, 20) * s:.1f} C"))
    for _ in range(c.ect_jumps):
        add((rng.uniform(30, c.duration_s), f"ecm: ect signal jump {rng.uniform(15, 40):.1f} C/s"))
    if c.crank_min_v < 10.2:
        add((0.4, f"pmic: low voltage during crank vmin={int(c.crank_min_v * 1000)} mV"))
    if c.crank_min_v < 9.0:
        add((0.45, "pmic: brownout detected, rail vbat"))
    if c.low_wheel is not None:
        add((rng.uniform(20, 90), f"tpms: wheel {c.low_wheel} pressure {c.low_wheel_kpa:.0f} kPa below target"))
    for t in c.alloc_retry_t:
        add((t, f"mediaservice[{pid}]: alloc retry size={int(rng.integers(64, 2048)) * 1024} free={int(rng.integers(40, 400))}MB"))
    for t in c.crash_t:
        add((t, f"lowmemorykiller: kill pid {pid} (mediaservice) adj {int(rng.integers(0, 200))}"))
        add((t + 0.2, "systemd[1]: mediaservice.service: Main process exited, code=killed"))
        pid += int(rng.integers(5, 50))
    if c.drop_ratio > 0.02:
        for _ in range(1 + int(rng.poisson(c.drop_ratio * 40))):
            add((rng.uniform(5, c.duration_s), f"can1: rx error count={int(rng.integers(96, 128))} state=error-warning"))
    if c.drop_ratio > 0.12:
        for _ in range(1 + int(rng.poisson(c.drop_ratio * 6))):
            add((rng.uniform(5, c.duration_s), "can1: bus-off, restarting in 100 ms"))
    if c.kind == "ota_regression":
        for _ in range(int(rng.poisson(1 + 10 * s))):
            add((rng.uniform(5, c.duration_s), f"ipc: request to vhal timed out after {int(rng.integers(500, 3000))} ms"))

    add((c.duration_s - 1.0, "vhal: shutdown requested by power manager"))
    add((c.duration_s - 0.2, "kernel: reboot: Power down"))
    ev.sort(key=lambda e: e[0])
    return [f"[{t:10.3f}] {m}" for t, m in ev]
