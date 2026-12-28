# Stage 3C report (send_to_claude_3c.md)

Generated 2026-12-26 08:41:11 | stage_id=32 | B=499 | single process, 1 BLAS thread | end-to-end seconds from raw data

## 1. Environment
```
{
 "python": "3.13.18",
 "numpy": "2.4.6",
 "scipy": "1.16.3",
 "pandas": "2.2.3",
 "matplotlib": "3.10.0",
 "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
 "cpu_count": 2,
 "dtype": "float64",
 "master_seed": 20261220,
 "threads": {
  "OMP_NUM_THREADS": "1",
  "OPENBLAS_NUM_THREADS": "1",
  "MKL_NUM_THREADS": "1"
 },
 "cpu_model": "Intel(R) Xeon(R) CPU @ 2.20GHz",
 "pyarrow": "23.0.1",
 "gpu": "none",
 "blas": [
  {
   "internal_api": "openblas",
   "version": "0.3.29.dev",
   "num_threads": 1,
   "threading_layer": "pthreads",
   "architecture": "Haswell"
  },
  {
   "internal_api": "openblas",
   "version": "0.3.31.188.0",
   "num_threads": 1,
   "threading_layer": "pthreads",
   "architecture": "Haswell"
  }
 ],
 "load_average_at_start": [
  0.76,
  0.57,
  0.3
 ],
 "lscpu": {
  "Thread(s) per core": "2",
  "Core(s) per socket": "1",
  "Socket(s)": "1",
  "Hypervisor vendor": "KVM",
  "L1d cache": "32 KiB (1 instance)",
  "L2 cache": "256 KiB (1 instance)",
  "L3 cache": "55 MiB (1 instance)"
 },
 "mem_total_gb": 13.6
}
```
Unit checks: W1=PASS; W2=PASS; W3=PASS
Timed calls 3,622/3,622

## 2. Median milliseconds [IQR], d=5 (mean of the two core kernels)
| method | n=100 | n=250 | n=500 | n=1000 | n=2000 | n=4000 |
|---|---|---|---|---|---|---|
| Perm | 6.48 [6.4-9.17] | 24.3 [23.9-34.6] | 84.2 [82.6-95.8] | 294 [284-450] | - | - |
| DWB-20 | 6.64 [6.54-7.91] | 23.1 [22.7-28.2] | 80.1 [78.5-100] | 286 [273-389] | - | - |
| DWB-ad | 9.75 [9.57-10.9] | 28 [27.4-34.5] | 87.5 [85.6-107] | 293 [286-345] | 1.1e+03 [1.09e+03-1.38e+03] | 4.59e+03 [4.38e+03-4.79e+03] |
| RCBB-ad | 8.93 [8.77-10.2] | 26.4 [25.6-38.5] | 84.7 [82.7-111] | 291 [279-341] | - | - |
| 2S-SS-SN | 4.18 [4.03-5.86] | 8.45 [8.09-10.7] | 20.9 [19.2-27.4] | 66.9 [62.5-90.8] | 253 [244-262] | 1.04e+03 [1.01e+03-1.12e+03] |
| LR-Sat | 3.63 [3.5-4.34] | 17.3 [16.8-21.4] | 96 [93.3-124] | 496 [488-515] | 3.33e+03 [3.21e+03-3.66e+03] | 2.41e+04 [2.4e+04-2.42e+04] |
| tr_floor (lean) | 2.47 [2.38-3.36] | 9.88 [9.49-12.6] | 43.1 [41.6-52.2] | 170 [165-181] | 782 [754-910] | 3.28e+03 [3.19e+03-3.37e+03] |
| 2S-SS-SN (full K) | 4.62 [4.48-5.92] | 11.5 [11.3-14.5] | 39.9 [38.5-54.8] | 138 [131-186] | 675 [505-701] | 2.14e+03 [2.06e+03-2.48e+03] |
| tr_floor (as run) | 3.57 [3.46-4.16] | 17 [16.7-21.9] | 95.1 [93.1-122] | 496 [483-676] | 3.57e+03 [3.44e+03-3.78e+03] | 2.36e+04 [2.34e+04-2.38e+04] |
Repeats: 30 (10 at n=1000 for d=1 and d=20; 2 to 10 above n=1000). Min and max per cell are in summary_stage3c_timings.csv.

## 3. Scaling exponent alpha in time ~ n^alpha (d=5)
| method | fit n=100-1000 | local, two largest n |
|---|---|---|
| Perm | 1.66 | 1.80 (500-1000) |
| DWB-20 | 1.64 | 1.83 (500-1000) |
| DWB-ad | 1.48 | 2.06 (2000-4000) |
| RCBB-ad | 1.52 | 1.78 (500-1000) |
| 2S-SS-SN | 1.20 | 2.04 (2000-4000) |
| LR-Sat | 2.15 | 2.86 (2000-4000) |
| tr_floor (lean) | 1.85 | 2.08 (2000-4000) |
| 2S-SS-SN (full K) | 1.49 | 1.73 (2000-4000) |
| tr_floor (as run) | 2.16 | 2.73 (2000-4000) |

## 4. Kernel and dimension (median ms)
| method | n | G d=1 | G d=5 | G d=20 | E d=1 | E d=5 | E d=20 |
|---|---|---|---|---|---|---|---|
| Perm | 250 | 24.8 | 25.4 | 27.1 | 24 | 23.2 | 25.3 |
| Perm | 1000 | 310 | 316 | 344 | 257 | 271 | 307 |
| DWB-20 | 250 | 23.7 | 24 | 25.7 | 22.6 | 22.1 | 23.8 |
| DWB-20 | 1000 | 285 | 303 | 341 | 246 | 268 | 294 |
| DWB-ad | 250 | 26.5 | 29 | 35.6 | 23.7 | 27 | 37.7 |
| DWB-ad | 1000 | 300 | 316 | 358 | 251 | 270 | 316 |
| RCBB-ad | 250 | 24.3 | 27.2 | 35 | 22 | 25.5 | 32.6 |
| RCBB-ad | 1000 | 289 | 314 | 352 | 262 | 268 | 314 |
| 2S-SS-SN | 250 | 6.04 | 8.54 | 14.6 | 5.63 | 8.36 | 14.4 |
| 2S-SS-SN | 1000 | 54.7 | 70.2 | 110 | 45.4 | 63.6 | 102 |
| LR-Sat | 250 | 17.8 | 18.2 | 20 | 15.7 | 16.3 | 18.7 |
| LR-Sat | 1000 | 505 | 520 | 558 | 461 | 472 | 515 |
| tr_floor (lean) | 250 | 10.6 | 10.8 | 12.6 | 9.35 | 8.95 | 10.8 |
| tr_floor (lean) | 1000 | 180 | 188 | 224 | 141 | 152 | 185 |
| 2S-SS-SN (full K) | 250 | 9.88 | 12.6 | 19.3 | 7.75 | 10.3 | 16.8 |
| 2S-SS-SN (full K) | 1000 | - | 154 | - | - | 121 | - |
| tr_floor (as run) | 250 | 17.4 | 18.1 | 19.9 | 15.9 | 15.9 | 17.8 |
| tr_floor (as run) | 1000 | - | 518 | - | - | 474 | - |

## 5. 25 s of EEG: 160 Hz (n=4000) against 40 Hz (n=1000), d=5
| method | n=1000 ms | n=4000 ms | speed-up at 40 Hz |
|---|---|---|---|
| DWB-ad | 293 | 4.59e+03 | 15.7x |
| 2S-SS-SN | 66.9 | 1.04e+03 | 15.6x |
| LR-Sat | 496 | 2.41e+04 | 48.6x |
| tr_floor (lean) | 170 | 3.28e+03 | 19.3x |
| 2S-SS-SN (full K) | 138 | 2.14e+03 | 15.5x |
| tr_floor (as run) | 496 | 2.36e+04 | 47.6x |

## 6. Size, power, runtime
Size: Stage 3A core cells. Power: Stage 3B n=250 cell-kernel units where DWB-ad, RCBB-ad and SN are all in band (no unit has all six methods in band). Adjusted power of a method that is out of band is not attainable in practice.
| method | RMSE all | in band all | RMSE n=250 | in band n=250 | RMSE n=500 | adj power | base-balanced | power cells in band | ms n=250 | ms n=1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Perm | 0.581 | 11% | 0.595 | 7% | 0.588 | 0.489 | 0.506 | 26% | 24.3 | 294 |
| DWB-20 | 0.149 | 15% | 0.150 | 9% | 0.143 | 0.471 | 0.487 | 0% | 23.1 | 286 |
| DWB-ad | 0.069 | 53% | 0.082 | 50% | 0.067 | 0.468 | 0.484 | 100% | 28 | 293 |
| RCBB-ad | 0.080 | 57% | 0.096 | 56% | 0.084 | 0.471 | 0.485 | 100% | 26.4 | 291 |
| 2S-SS-SN | 0.035 | 79% | 0.040 | 75% | 0.033 | 0.364 | 0.382 | 100% | 8.45 | 66.9 |
| LR-Sat | 0.147 | 33% | 0.161 | 34% | 0.159 | 0.477 | 0.494 | 74% | 17.3 | 496 |

Power units in the common set: 68.
- Pareto front at n=250 (size from n=250 cells; tolerances: runtime 10%, power 0.01, RMSE 0.005): Perm, DWB-20, DWB-ad, 2S-SS-SN, LR-Sat. Dominated: RCBB-ad by DWB-ad
  - Restricted to methods in band in at least half of those size cells (the usable tests): front = DWB-ad, 2S-SS-SN. Dominated: RCBB-ad by DWB-ad
- Pareto front at n=1000 (size from n=500 cells; tolerances: runtime 10%, power 0.01, RMSE 0.005): Perm, DWB-ad, 2S-SS-SN. Dominated: DWB-20 by DWB-ad, RCBB-ad; RCBB-ad by DWB-ad; LR-Sat by DWB-20, DWB-ad, RCBB-ad
  - Restricted to methods in band in at least half of those size cells (the usable tests): front = DWB-ad, 2S-SS-SN. Dominated: RCBB-ad by DWB-ad

## 7. Files
- checkpoints/stage_3c/timings_stage3c.csv (every repeat), summary_stage3c_timings.csv, summary_stage3c_scaling.csv, environment_stage3c.json, manifest_stage3c.json
- figures/stage_3c/fig1, fig2 (.png 300 DPI + .pdf)