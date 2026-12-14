# NUMA-Aware Task Scheduling for Shared-Memory Parallel Applications Using OpenMP: A Simulation-Based Study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25211625.svg)](https://doi.org/10.5281/zenodo.25211625)

**Authors:** Khalil Ibrahim Abu Zanouna (`kzanouneh@iugaza.edu.ps`) and Mohammed Abdulsalam Seyam (`mseyam7@students.iugaza.edu.ps`, corresponding author)  
**Affiliation:** Computer Engineering Department, Faculty of Engineering, Islamic University of Gaza

This repository contains the complete reproducibility artifact for **NUMA-OTS** (*NUMA-Aware OpenMP Task Scheduler*): the C11 `LD_PRELOAD` runtime interposition prototype, 8-test ASan/UBSan verification suite, pure-C11 discrete-event simulator (DES), deterministic logical-page traces (with SHA-256 digests), Stage 2 Valgrind Cachegrind micro-kernels, optional archived 4-node QEMU virtual-NUMA scripts, raw experimental datasets, and Python statistical/figure-generation scripts.

---

## Repository Structure

```text
NUMA-OTS/
├── results/        # Audited statistical CSVs, raw 30-trial Xeon/EPYC datasets, sweeps, test & host logs
├── scripts/        # Reproducibility drivers (Stage 1 DES/hook, Stage 2 Cachegrind, optional QEMU)
├── sniper_out/     # Raw Valgrind Cachegrind logs across SpMV, BFS, HashJoin, PageRank
├── src/            # C11 runtime hook, DES simulator, trace extractor, tests, Python analysis/plots
├── traces_out/     # Deterministic synthetic logical-page traces
├── CITATION.cff    # Citation metadata (GitHub "Cite this repository")
├── Dockerfile      # Reproducible Ubuntu container recipe
├── LICENSE         # MIT License
└── README.md
```

### Key Files

| Path | Description |
|---|---|
| `src/numa_ots_core.h` | Shared C11 header implementing GCC 13.2–15.2 `depend` ABI parsing, M1 Eq. (5) affinity scoring/tie-breaking, M2 EMA step-change guard, and Proposition 1 $R_{\min}(B)$. |
| `src/00_libnuma_ots_hook.c` | Live single-node `LD_PRELOAD` runtime prototype (`libnuma_ots_hook.so`) intercepting `GOMP_task` and `GOMP_taskwait`, maintaining the 64-stripe PHHT, and logging submitted (`m2_mig_requests`) vs. kernel-confirmed (`m2_mig_confirmed`) `move_pages(2)` requests. |
| `src/01_trace_extractor_openmp.c` | OpenMP 5.2 smoke tests and deterministic synthetic logical-page trace extractor for SpMV, BFS, HashJoin, and PageRank. |
| `src/02_numa_ots_des_sim.c` | Pure-C11 min-heap discrete-event simulator evaluating **13 policies** (including modeled reactive `AutoNUMA`, optimistic zero-fault `AutoNUMA-opt`, and full M1/M2/M3 ablations) across 2, 4, and 8 NUMA domains for Intel Xeon UPI and AMD EPYC NPS4, plus granularity, barrier-guard, dynamic phase-shift, misleading-locator, and parameter-uncertainty ($C_{\mathrm{fix}}$, $C_{\mathrm{bw}}$, $\rho_{\max}$) sweeps. |
| `src/03_analytical_cross_validator.py` | Computes 10,000-resample paired BCa bootstrap 95% CIs, two-sided Holm–Bonferroni Wilcoxon tests, Cohen's $d_z$, internal Roofline consistency checks, and the 13-policy ablation summary. |
| `src/04_generate_figures.py` | Programmatically generates vector PDF figures (`Fig1`–`Fig3`) using `matplotlib` with embedded fonts. |
| `src/05_qemu_numa_functional_verify.c` | Optional archived Linux `libnuma`/`move_pages(2)` functional verifier for 4-node virtual NUMA QEMU guests (not executed on single-node WSL2). |
| `src/06_sniper_microbench_openmp.c` | Controlled OpenMP micro-kernels for Stage 2 single-hierarchy Valgrind Cachegrind locality illustration (`src/07_parse_sniper_results.py`). |
| `src/08_populate_latex_metrics.py` | Automatically synchronizes all LaTeX table macros and inline numeric macros (`generated_metrics.tex`) from `results/*.csv`. |
| `src/09_unit_and_stress_tests.c` | 8-test automated verification suite (`T1`–`T8`) covering PHHT concurrency, GCC ABI, M1/M2 math, OpenMP 5.2 `depend`/`untied`/`detach`/`cancel`, nested teams, and liveness (verified under ASan/UBSan). |
| `scripts/run_all.sh` | One-command reproducible driver executing Stage 1 (tests, live hook, 30-trial DES, statistics, sweeps, figures, and `generated_metrics.tex`). |
| `scripts/run_stage3_cachegrind.sh` | Stage 2 Valgrind Cachegrind micro-kernel driver (legacy `stage3` filename retained for repository compatibility). |
| `results/` | Contains `sim_results_raw.csv` (4,680 Xeon trials), `sim_results_epyc_raw.csv` (3,120 EPYC trials), `summary_table.csv`, `ablation_table.csv`, `autonuma_opt_bound.csv`, `controller_accounting.csv`, `migration_batch_hist.csv`, `granularity_sweep.csv`, `migration_sensitivity_sweep.csv`, `extra_experiments.csv`, `theta_guard_sweep.csv`, `param_uncertainty_sweep.csv`, `sniper_cache_energy.csv`, `hook_telemetry.csv`, `unit_test_report.csv`, `unit_test_asan_log.txt`, `traces_sha256.txt`, `env_versions.txt`, `host_lscpu.txt`, and `host_numactl.txt`. |

---

## Reproducing the Experiments (Ubuntu / WSL2)

### 1. Stage 1: Unit Tests, `LD_PRELOAD` Prototype, Trace Extractor, 13-Policy DES, Statistics & Figures

```bash
git clone https://github.com/MohaSeyam/NUMA-OTS.git
cd NUMA-OTS
sudo apt-get update
sudo apt-get install -y build-essential numactl python3 python3-numpy python3-pandas python3-scipy python3-matplotlib
chmod +x scripts/*.sh
./scripts/run_all.sh 30
```

### 2. Stage 2: Valgrind Cachegrind Micro-Kernels

```bash
./scripts/run_stage3_cachegrind.sh
```

### 3. Optional Archived 4-Node Virtual NUMA Guest Verification (QEMU)

```bash
./scripts/run_stage2_qemu_host.sh
```

Inside the booted guest (`ubuntu` / `ubuntu`):

```bash
sudo mount -t 9p -o trans=virtio hostshare /mnt || true
cd /mnt && ./scripts/run_stage2_inside_guest.sh
```
