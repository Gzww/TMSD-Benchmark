# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Multi-cycle water-hammer, washout impulse, pitch-coordinated rotor kinetic-debt recharge, and CC-CV BESS simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.hydro_ibr_grid.analytical_bounds import lookup_station_reserve_budget
from src.hydro_ibr_grid.sink_control import anticipatory_sink_target

DT = 0.025
CAP = lookup_station_reserve_budget(48.0 / 300.0, 0.0, 300.0, 10.0).fast_impulse_mws
PERIOD = 45.0
N = 3


def clip(x: float, a: float, b: float) -> float:
    return max(a, min(b, x))


def event(t: float) -> float:
    """25-s active contingency window, 5-s restoration ramp, and inter-fault recovery interval."""
    return clip((30.0 - (t % PERIOD)) / 5.0, 0.0, 1.0)


def control(y: np.ndarray, f: float, frac: float, up: bool, setting: tuple, t: float = 0.0) -> np.ndarray:
    e, soc, ps, pb, lp, p = y
    n, r, tau, rate, bmax, b = setting[:6]
    split = len(setting) == 7 and setting[6] and not up and n == 5
    high = n == 5
    cmd = clip(-4500.0 * f, 0.0, r) if f <= 0.0 else clip(-7200.0 * f, -36.0 if high and not (up and rate > 0) else 0.0, 0.0)
    dps = (cmd - ps) / (0.25 if ps >= -0.03 and cmd >= 0.0 else 8.5)
    if high and up:
        gate = clip((CAP - e) / (0.16 * CAP), 0.0, 1.0)
        fast = gate * clip(6000.0 * (lp - f), 0.0, 27.0)
        draw = (1.0 - gate) * clip(e / 1.05, 0.0, 16.8)
        if rate and frac == 0.0:
            fast = 0.0
            draw = min(abs(rate), max(0.0, e + 0.15 * p) / 1.05) * clip((f * 50.0 + 0.18) / 0.12, 0.0, 1.0)
        dp = (fast - draw - p) / 0.15
        de = p
    elif split:
        left = max(0.0, 10.0 * (1 + int(t // PERIOD)) - e + 0.1 * p)
        request = min(6.5, max(0.0, 3600.0 * (f - lp)), left / 0.1)
        dp = (-request - p) / 0.1
        de = max(0.0, -p)
    elif high:
        demand = anticipatory_sink_target(f - lp, (ps - cmd) / 300.0, soc, e / 300.0, p / 300.0, 0.2, 120.0, 0.9835, 0.13, 8.5)
        dp = (300.0 * demand - p) / 0.1
        de = max(-p, 0.0)
    else:
        dp = de = 0.0
    gain = 18.0 if high and up else 28.0
    charge = 50.0 if bmax == 50 else 39.0
    ff = 0.0 if high else (bmax if up else -45.0) * frac * 0.90
    if split:
        ff = -32.0 * clip(4.0 - (t % PERIOD), 0.0, 1.0)
    absolute = clip(ff - 300.0 * gain * f - b, -charge, bmax)
    absolute *= clip((0.9835 - soc) / 0.0004 if absolute < 0.0 else (soc - 0.05) / 0.01, 0.0, 1.0)
    return np.array([de, (b - pb) / 36000.0, dps, (absolute + b - pb) / 0.12, (f - lp) / (tau if up else 3.0), dp])


def simulate(
    setting: tuple,
    up: bool,
    scale: float,
    cycles: int = N,
    *,
    controller=control,
    ports=None,
    state_ports=None,
) -> pd.DataFrame:
    """Integrate continuous multi-cycle hydro, converter, rotor kinetic-debt, and CC-CV battery states."""
    n = setting[0]
    y = np.array([0.0, 0.55, 0.0, 0.0, 0.0, 0.0])
    disturbance = (-64.5 if up else 45.0) * scale
    z = np.array([0.0, 0.75, 0.75, 0.0])
    f = 0.0

    def hydro(x: np.ndarray, power: float) -> np.ndarray:
        freq, g, q, xtr = x
        head = (q / max(0.1, g)) ** 2
        mech = 0.55 * n / 19.0 * 1.12 * (head * (q - 0.06) - 0.69)
        target = clip(0.75 - (freq + 0.08 * (g - 0.75 - xtr)) / 0.04, 0.58, 1.18)
        return np.array(
            [
                (power / 300.0 + mech - 1.35 * freq) / (2.0 * (1.25 + 3.8 * n / 19.0)),
                clip((target - g) / 0.35, -0.16, 0.16),
                (1.0 - head) / 2.0,
                (g - 0.75 - xtr) / 4.5,
            ]
        )

    rows = [(0.0, 50.0 * f, *y)]
    for i in range(round(cycles * PERIOD / DT)):
        frac = event(i * DT)
        k = controller(y, f, frac, up, setting, i * DT)
        power = disturbance * frac
        runback, thermal = (0.0, 0.0) if ports is None else ports(i * DT, up, setting)
        if state_ports is not None:
            runback, thermal = state_ports(i * DT, up, setting, rows)
        net = power + y[2] + y[3] + y[5] + runback + thermal
        dz = hydro(z, net)
        pred = z + DT * dz
        z += (DT / 2.0) * (dz + hydro(pred, net + DT * (k[2] + k[3] + k[5])))
        y += (DT / 2.0) * (k + controller(y + DT * k, pred[0], frac, up, setting, i * DT))
        f = z[0]
        rows.append(((i + 1) * DT, 50.0 * f, *y))

    frame = pd.DataFrame(rows, columns="t hz debt soc sustained battery lp impulse".split())
    if not np.isfinite(frame).all().all():
        raise RuntimeError("Nonfinite cycle trajectory")
    return frame
