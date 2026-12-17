# TMSD: Trajectory-Manifold Security and Deliverability Benchmark Suite

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-488B76.svg)](./pyproject.toml)
[![Benchmark: 73-Bus RTS-GMLC / ANDES](https://img.shields.io/badge/Benchmark-73--Bus%20RTS--GMLC%20%2F%20ANDES-C68B2C.svg)](./data/)
[![Integrity: SHA-256 Benchmark Lock](https://img.shields.io/badge/Integrity-SHA--256%20Benchmark%20Lock-23576E.svg)](./CAPSULE_LOCK.json)
[![License: Academic Reproducibility](https://img.shields.io/badge/License-Academic%20Reproducibility-7A5978.svg)](./LICENSE)

Standalone simulation, scheduling, and verification suite for **Trajectory-Manifold Security and Deliverability (`TMSD`)** in hybrid grid-following/grid-forming (`GFL`/`GFM`) hydro-renewable high-voltage direct-current (`HVDC`) sending-end power systems.

![TMSD Three-Phase Framework Workflow](./assets/fig1_workflow.png)

---

## 1. Physical & Algorithmic Scope

1. **Rough-Zone-Avoiding Hydro Decommitment**: Shutting down synchronous hydro units to avoid low-load rough-running zones while keeping retained units heavily loaded strips synchronous inertia and collector short-circuit susceptance while locking retained-unit IEEE `HYGOV` penstock water hammer ($T_{w,\mathrm{eff}} = (q_0 / h_0) T_{w0}$) at full strength.
2. **Three-Dimension Reserve Decoupling** (`src/types.py`): Strictly separates sustained megawatt droop headroom (`sustained_mw`, $\mathrm{MW}$), washout-filtered sub-second/multi-second fast-frequency impulse (`fast_impulse_mws`, $\mathrm{MW\cdot s}$, zero steady-state leakage), and cross-interval storage energy (`energy_mwh`, $\mathrm{MWh}$).
3. **Dominant Constraint Swapping & Network Scheduling**: Tracks non-monotonic binding swaps between sub-second hydraulic extrema and multi-second impulse-exhaustion or constant-current/constant-voltage (`CC-CV`) storage saturation cliffs, embedding full-horizon trajectory cuts alongside Schur-complement multi-infeed generalized short-circuit ratio (`gSCR`) constraints into 73-bus `N-1` security-constrained unit commitment (`SCUC`).
4. **Multi-Resource Deliverability Envelopes**: Certifies HVDC runback communication latency ceilings, pitch-coordinated wind rotor kinetic-debt recharge windows across multi-fault trains, and four-point rainflow battery degradation switching on the 73-bus `GridMod/RTS-GMLC` and `CURENT/andes` nonlinear DAE benchmark.

---

## 2. Benchmark Result Gallery

### 2.1 Under-Frequency Generator Outage (`73-Bus ANDES DAE` vs. `TMSD` vs. `SFR`)

![Under-Frequency Dual-Nadir Verification](./assets/fig2_uf_dual_nadir.png)

### 2.2 Over-Frequency HVDC Export Block & Near-Full `CC-CV` Storage Cutoff

![Over-Frequency HVDC Export Block Verification](./assets/fig3_of_dual_peak.png)

### 2.3 3D Dominant-Constraint-Swapping Manifold

![3D Under-Frequency Dominance Manifold](./assets/fig4_3d_uf_manifold.png)

### 2.4 73-Bus Kron-Reduced Multi-Infeed `gSCR` Stability Surface

![3D 73-Bus Kron-Reduced gSCR Surface](./assets/fig5_3d_gscr_surface.png)

### 2.5 Multi-Resource Relay, Rainflow Battery Wear Switching, and HVDC Latency Envelope

![Multi-Resource Relay, Rainflow Wear, and HVDC Latency](./assets/fig6_multiresource_wear.png)

---

## 3. Compact Repository Layout

```text
TMSD-Benchmark/
├── LICENSE                         # Academic Reproducibility & Benchmark Integrity License
├── NOTICE                          # Third-party open-data and DAE engine provenance
├── CAPSULE_LOCK.json               # SHA-256 benchmark parameter & archive integrity manifest
├── pyproject.toml                  # Python package configuration & dependencies
├── README.md                       # Technical overview, result gallery, and quick-start guide
├── assets/                         # 6 high-resolution result figures rendered on GitHub
├── config/                         # Canonical 73-bus benchmark parameters & capability curves
├── data/
│   └── tmsd_benchmark_data.tar.gz  # SHA-256 locked 73-bus RTS-GMLC slice & benchmark summaries
├── src/
│   ├── types.py                    # Strict (MW, MW*s, MWh) ReserveBudget dataclass
│   └── hydro_ibr_grid/             # Core HYGOV, Kron-gSCR, ANDES DAE, DC-SCUC, & cycle engine
├── scripts/
│   ├── run_demo_cases.py           # Fast (<10 s) live physics, 73-bus gSCR, and DAE audit demo
│   └── reproduce_figures_and_tables.py # Regenerates all 40 figure panels & 7 LaTeX tables
└── tests/                          # Automated SHA-256 integrity, physics, & zero-leakage tests
```

---

## 4. Three-Command Quick Start

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
python scripts/run_demo_cases.py
python scripts/reproduce_figures_and_tables.py
```

The bundled `data/tmsd_benchmark_data.tar.gz` archive unpacks automatically on first execution using Python's standard library (`tarfile`), writing generated figures and LaTeX tables to `output/figures/` and `output/tables/`.

---

## 5. Open Benchmark Data Provenance

All network topologies, generator parameters, and empirical telemetry slices originate 100% from public open-source repositories: [`GridMod/RTS-GMLC`](https://github.com/GridMod/RTS-GMLC), [`CURENT/andes`](https://github.com/CURENT/andes), and [`UNSW-CEEM/NEMOSIS`](https://github.com/UNSW-CEEM/NEMOSIS).
