# Stage 4 report (send_to_claude_4.md)

Generated 2026-12-27 06:07:17 | stage_id=40 | B=499 | rejection at .05; [ ] = 95% subject-cluster bootstrap; band [0.025, 0.075]
Python 3.13.18 | numpy 2.4.6 | scipy 1.16.3 | Intel(R) Xeon(R) CPU @ 2.20GHz

## 1. Integrity and cohort
- shards 357/357; rows 12,602; duplicate keys 0
- subjects screened 109, valid 109; excluded: none
- literature-flagged subjects retained by screening: S088, S089, S092, S100, S104, S106 (excluded from motor imagery)
- preflight: P1=PASS; P2=PASS; P3=PASS; P4=PASS; P5=PASS; P6=PASS; P7=PASS; P8=PASS; P9=PASS; P10=PASS

## 2. Surrogate generator check (synthetic process with known truth; n*MMD^2)
| preprocessing | generator | mean | median | q95 |
|---|---|---|---|---|
| hp1 | truth | 0.510 | 0.438 | 1.014 |
| hp1 | smoothed | 0.516 | 0.458 | 1.012 |
| hp1 | phase_randomised | 0.321 | 0.295 | 0.591 |
| hp0 | truth | 2.960 | 2.536 | 6.637 |
| hp0 | smoothed | 2.667 | 2.229 | 6.064 |
| hp0 | phase_randomised | 2.844 | 2.094 | 8.166 |

## 3. Pillar A: null calibration (40 Hz, 25 s, 1 Hz high-pass)
| analysis | montage | kernel | Perm | DWB-20 | DWB-ad | RCBB-ad | 2S-SS-SN | LR-Sat | tests |
|---|---|---|---|---|---|---|---|---|---|
| A1 phase randomised (control) | 19 | E q1.0 | 0.009 [0.00,0.02] | 0.009 [0.00,0.02] | 0.005 [0.00,0.01] | 0.009 [0.00,0.02] | 0.018 [0.00,0.04] | 0.014 [0.00,0.03] | 218 |
| A1 phase randomised (control) | 19 | G | 0.014 [0.00,0.03] | 0.009 [0.00,0.02] | 0.005 [0.00,0.01] | 0.014 [0.00,0.03] | 0.023 [0.00,0.05] | 0.018 [0.00,0.04] | 218 |
| A1 smoothed surrogate | 8 | E q1.0 | 0.017 [0.01,0.03] | 0.041 [0.03,0.06] | 0.047 [0.03,0.06] | 0.047 [0.03,0.06] | 0.056 [0.04,0.07] | 0.040 [0.02,0.06] | 872 |
| A1 smoothed surrogate | 8 | G | 0.056 [0.04,0.07] | 0.060 [0.04,0.08] | 0.065 [0.05,0.08] | 0.061 [0.05,0.08] | 0.050 [0.04,0.07] | 0.053 [0.04,0.07] | 872 |
| A1 smoothed surrogate | 19 | E q1.0 | 0.024 [0.01,0.04] | 0.038 [0.02,0.05] | 0.041 [0.03,0.06] | 0.048 [0.03,0.06] | 0.052 [0.04,0.07] | 0.038 [0.02,0.05] | 872 |
| A1 smoothed surrogate | 19 | G | 0.060 [0.04,0.08] | 0.064 [0.05,0.08] | 0.064 [0.05,0.08] | 0.070 [0.05,0.09] | 0.056 [0.04,0.07] | 0.056 [0.04,0.07] | 872 |
| A1 smoothed surrogate | 64 | E q1.0 | 0.005 [0.00,0.01] | 0.018 [0.00,0.04] | 0.023 [0.00,0.05] | 0.028 [0.01,0.05] | 0.069 [0.04,0.11] | 0.009 [0.00,0.02] | 218 |
| A1 smoothed surrogate | 64 | G | 0.032 [0.01,0.06] | 0.028 [0.01,0.05] | 0.050 [0.02,0.08] | 0.055 [0.02,0.09] | 0.055 [0.03,0.09] | 0.037 [0.01,0.06] | 218 |
| A2 split EC | 8 | E q1.0 | 0.330 [0.25,0.41] | 0.248 [0.17,0.33] | 0.211 [0.14,0.29] | 0.248 [0.17,0.33] | 0.101 [0.05,0.17] | 0.229 [0.16,0.31] | 109 |
| A2 split EC | 8 | G | 0.376 [0.28,0.47] | 0.303 [0.22,0.39] | 0.211 [0.14,0.29] | 0.229 [0.15,0.31] | 0.119 [0.06,0.18] | 0.266 [0.18,0.35] | 109 |
| A2 split EC | 19 | E q1.0 | 0.312 [0.23,0.39] | 0.248 [0.17,0.33] | 0.193 [0.13,0.27] | 0.229 [0.16,0.31] | 0.128 [0.07,0.19] | 0.239 [0.17,0.32] | 109 |
| A2 split EC | 19 | G | 0.394 [0.30,0.49] | 0.294 [0.21,0.38] | 0.202 [0.13,0.28] | 0.229 [0.16,0.31] | 0.119 [0.06,0.18] | 0.284 [0.20,0.37] | 109 |
| A2 split EO | 8 | E q1.0 | 0.330 [0.25,0.41] | 0.211 [0.14,0.28] | 0.156 [0.09,0.23] | 0.183 [0.11,0.26] | 0.128 [0.06,0.19] | 0.147 [0.08,0.21] | 109 |
| A2 split EO | 8 | G | 0.468 [0.38,0.56] | 0.220 [0.15,0.29] | 0.193 [0.12,0.27] | 0.193 [0.12,0.27] | 0.128 [0.07,0.19] | 0.239 [0.16,0.31] | 109 |
| A2 split EO | 19 | E q1.0 | 0.339 [0.26,0.43] | 0.220 [0.15,0.29] | 0.156 [0.09,0.23] | 0.193 [0.12,0.27] | 0.147 [0.08,0.21] | 0.147 [0.08,0.21] | 109 |
| A2 split EO | 19 | G | 0.495 [0.40,0.59] | 0.211 [0.14,0.28] | 0.174 [0.11,0.25] | 0.193 [0.12,0.27] | 0.138 [0.07,0.20] | 0.220 [0.15,0.30] | 109 |

A1 phase randomised is conservative by construction (identical periodograms): do not read it as calibration.

## 4. Pillar B: eyes open vs eyes closed (rejection rate; not power unless the method is calibrated in section 3)
| montage | kernel | Perm | DWB-20 | DWB-ad | RCBB-ad | 2S-SS-SN | LR-Sat | tests |
|---|---|---|---|---|---|---|---|---|
| 8 | E q1.0 | 0.890 [0.83,0.94] | 0.789 [0.71,0.86] | 0.771 [0.69,0.84] | 0.771 [0.69,0.84] | 0.670 [0.58,0.75] | 0.752 [0.66,0.83] | 109 |
| 8 | G | 0.927 [0.87,0.97] | 0.826 [0.74,0.90] | 0.780 [0.70,0.85] | 0.761 [0.68,0.83] | 0.661 [0.57,0.74] | 0.789 [0.71,0.86] | 109 |
| 19 | E q1.0 | 0.881 [0.82,0.94] | 0.826 [0.74,0.89] | 0.789 [0.71,0.86] | 0.798 [0.72,0.87] | 0.697 [0.61,0.78] | 0.789 [0.71,0.86] | 109 |
| 19 | G | 0.936 [0.89,0.98] | 0.817 [0.73,0.89] | 0.780 [0.70,0.85] | 0.780 [0.70,0.85] | 0.679 [0.59,0.77] | 0.817 [0.73,0.89] | 109 |
| 64 | E q1.0 | 0.881 [0.82,0.94] | 0.798 [0.72,0.87] | 0.780 [0.70,0.85] | 0.780 [0.70,0.85] | 0.679 [0.59,0.76] | 0.771 [0.69,0.84] | 109 |
| 64 | G | 0.945 [0.90,0.98] | 0.826 [0.75,0.89] | 0.780 [0.70,0.85] | 0.780 [0.70,0.85] | 0.670 [0.58,0.76] | 0.798 [0.72,0.87] | 109 |

## 5. Sensitivity: no high-pass (run-mean removal only)
| analysis | montage | kernel | Perm | DWB-20 | DWB-ad | RCBB-ad | 2S-SS-SN | LR-Sat | tests |
|---|---|---|---|---|---|---|---|---|---|
| A1 smoothed surrogate | 19 | E q1.0 | 0.849 [0.79,0.90] | 0.103 [0.08,0.14] | 0.028 [0.01,0.04] | 0.030 [0.02,0.05] | 0.028 [0.01,0.04] | 0.039 [0.02,0.06] | 436 |
| A1 smoothed surrogate | 19 | G | 0.842 [0.78,0.90] | 0.106 [0.07,0.14] | 0.028 [0.01,0.04] | 0.028 [0.01,0.04] | 0.028 [0.01,0.04] | 0.030 [0.01,0.05] | 436 |
| A2 split EC | 8 | E q1.0 | 0.844 [0.77,0.91] | 0.183 [0.12,0.26] | 0.110 [0.06,0.17] | 0.128 [0.07,0.19] | 0.073 [0.03,0.13] | 0.138 [0.07,0.20] | 109 |
| A2 split EC | 8 | G | 0.890 [0.83,0.94] | 0.239 [0.17,0.32] | 0.147 [0.08,0.21] | 0.156 [0.09,0.22] | 0.101 [0.05,0.17] | 0.147 [0.08,0.21] | 109 |
| A2 split EC | 19 | E q1.0 | 0.908 [0.84,0.96] | 0.239 [0.17,0.32] | 0.119 [0.06,0.18] | 0.147 [0.08,0.22] | 0.110 [0.06,0.17] | 0.156 [0.09,0.23] | 109 |
| A2 split EC | 19 | G | 0.945 [0.90,0.98] | 0.266 [0.18,0.35] | 0.165 [0.10,0.24] | 0.183 [0.12,0.26] | 0.128 [0.07,0.19] | 0.183 [0.11,0.26] | 109 |
| A2 split EO | 8 | E q1.0 | 0.908 [0.85,0.95] | 0.257 [0.17,0.34] | 0.128 [0.07,0.19] | 0.110 [0.06,0.17] | 0.119 [0.06,0.18] | 0.138 [0.07,0.21] | 109 |
| A2 split EO | 8 | G | 0.945 [0.90,0.98] | 0.330 [0.24,0.42] | 0.147 [0.08,0.22] | 0.165 [0.10,0.24] | 0.119 [0.06,0.18] | 0.183 [0.11,0.27] | 109 |
| A2 split EO | 19 | E q1.0 | 0.954 [0.91,0.99] | 0.266 [0.18,0.35] | 0.147 [0.08,0.22] | 0.156 [0.09,0.23] | 0.110 [0.06,0.17] | 0.147 [0.08,0.22] | 109 |
| A2 split EO | 19 | G | 0.972 [0.94,1.00] | 0.349 [0.26,0.44] | 0.156 [0.09,0.23] | 0.165 [0.10,0.24] | 0.119 [0.06,0.18] | 0.183 [0.11,0.26] | 109 |
| B eyes open vs closed | 8 | E q1.0 | 0.982 [0.95,1.00] | 0.459 [0.37,0.55] | 0.321 [0.23,0.40] | 0.284 [0.20,0.37] | 0.275 [0.19,0.36] | 0.303 [0.22,0.39] | 109 |
| B eyes open vs closed | 8 | G | 0.982 [0.95,1.00] | 0.596 [0.50,0.69] | 0.376 [0.28,0.47] | 0.404 [0.30,0.49] | 0.294 [0.21,0.38] | 0.404 [0.31,0.50] | 109 |
| B eyes open vs closed | 19 | E q1.0 | 0.991 [0.97,1.00] | 0.495 [0.40,0.59] | 0.294 [0.21,0.38] | 0.275 [0.19,0.36] | 0.220 [0.15,0.30] | 0.303 [0.22,0.39] | 109 |
| B eyes open vs closed | 19 | G | 0.991 [0.97,1.00] | 0.587 [0.50,0.68] | 0.330 [0.24,0.42] | 0.376 [0.28,0.47] | 0.284 [0.20,0.37] | 0.358 [0.27,0.45] | 109 |

## 6. 160 Hz bridge (19 channels; 2S-SS-SN)
| analysis | kernel | rate | SN rejection | tests |
|---|---|---|---|---|
| A1 smoothed surrogate | energy_q1.0 | 160 | 0.058 [0.03,0.09] | 327 |
| A1 smoothed surrogate | energy_q1.0 | 160bl | 0.034 [0.02,0.06] | 327 |
| A1 smoothed surrogate | energy_q1.0 | 40 | 0.052 [0.04,0.07] | 872 |
| A1 smoothed surrogate | gaussian | 160 | 0.046 [0.02,0.07] | 327 |
| A1 smoothed surrogate | gaussian | 160bl | 0.049 [0.03,0.07] | 327 |
| A1 smoothed surrogate | gaussian | 40 | 0.056 [0.04,0.07] | 872 |
| A2 split EC | energy_q1.0 | 160 | 0.138 [0.07,0.20] | 109 |
| A2 split EC | energy_q1.0 | 160bl | 0.119 [0.06,0.18] | 109 |
| A2 split EC | energy_q1.0 | 40 | 0.128 [0.07,0.19] | 109 |
| A2 split EC | gaussian | 160 | 0.101 [0.05,0.16] | 109 |
| A2 split EC | gaussian | 160bl | 0.119 [0.06,0.18] | 109 |
| A2 split EC | gaussian | 40 | 0.119 [0.06,0.18] | 109 |
| A2 split EO | energy_q1.0 | 160 | 0.174 [0.11,0.25] | 109 |
| A2 split EO | energy_q1.0 | 160bl | 0.156 [0.09,0.23] | 109 |
| A2 split EO | energy_q1.0 | 40 | 0.147 [0.08,0.21] | 109 |
| A2 split EO | gaussian | 160 | 0.138 [0.07,0.20] | 109 |
| A2 split EO | gaussian | 160bl | 0.128 [0.07,0.19] | 109 |
| A2 split EO | gaussian | 40 | 0.138 [0.07,0.20] | 109 |
| B eyes open vs closed | energy_q1.0 | 160 | 0.771 [0.69,0.85] | 109 |
| B eyes open vs closed | energy_q1.0 | 160bl | 0.716 [0.62,0.80] | 109 |
| B eyes open vs closed | energy_q1.0 | 40 | 0.697 [0.61,0.78] | 109 |
| B eyes open vs closed | gaussian | 160 | 0.761 [0.68,0.84] | 109 |
| B eyes open vs closed | gaussian | 160bl | 0.706 [0.61,0.79] | 109 |
| B eyes open vs closed | gaussian | 40 | 0.679 [0.59,0.77] | 109 |
A1 at 40 Hz uses all pairs; the paired table below uses only the pairs run at both rates. 160 = high-pass only (full band); 160bl = same 18 Hz low-pass as 40 Hz, not decimated.
| analysis | kernel | 40 Hz vs | pairs | both | only 40 | only other | neither | McNemar p |
|---|---|---|---|---|---|---|---|---|
| A1 smoothed surrogate | energy_q1.0 | 160 | 327 | 8 | 1 | 11 | 307 | 0.006 |
| A1 smoothed surrogate | gaussian | 160 | 327 | 9 | 4 | 6 | 308 | 0.754 |
| A2 split EC | energy_q1.0 | 160 | 109 | 10 | 4 | 5 | 90 | 1.000 |
| A2 split EC | gaussian | 160 | 109 | 8 | 5 | 3 | 93 | 0.727 |
| A2 split EO | energy_q1.0 | 160 | 109 | 14 | 2 | 5 | 88 | 0.453 |
| A2 split EO | gaussian | 160 | 109 | 11 | 4 | 4 | 90 | 1.000 |
| B eyes open vs closed | energy_q1.0 | 160 | 109 | 73 | 3 | 11 | 22 | 0.057 |
| B eyes open vs closed | gaussian | 160 | 109 | 72 | 2 | 11 | 24 | 0.022 |
| A1 smoothed surrogate | energy_q1.0 | 160bl | 327 | 9 | 0 | 2 | 316 | 0.500 |
| A1 smoothed surrogate | gaussian | 160bl | 327 | 11 | 2 | 5 | 309 | 0.453 |
| A2 split EC | energy_q1.0 | 160bl | 109 | 10 | 4 | 3 | 92 | 1.000 |
| A2 split EC | gaussian | 160bl | 109 | 9 | 4 | 4 | 92 | 1.000 |
| A2 split EO | energy_q1.0 | 160bl | 109 | 15 | 1 | 2 | 91 | 1.000 |
| A2 split EO | gaussian | 160bl | 109 | 13 | 2 | 1 | 93 | 1.000 |
| B eyes open vs closed | energy_q1.0 | 160bl | 109 | 74 | 2 | 4 | 29 | 0.688 |
| B eyes open vs closed | gaussian | 160bl | 109 | 72 | 2 | 5 | 30 | 0.453 |

## 7. tr_floor: per-subject band (split-rest eyes closed) and prediction check
| montage | hp | kernel | subjects | safe <=.06 | caution | unsafe >.10 | median pred | median Lambda |
|---|---|---|---|---|---|---|---|---|
| 8 | hp0 | energy_q1.0 | 109 | 0 | 0 | 109 | 0.996 | 11.30 |
| 8 | hp0 | gaussian | 109 | 0 | 0 | 109 | 0.986 | 14.51 |
| 8 | hp1 | energy_q1.0 | 109 | 27 | 28 | 54 | 0.093 | 1.14 |
| 8 | hp1 | gaussian | 109 | 20 | 8 | 81 | 0.155 | 1.35 |
| 19 | hp0 | energy_q1.0 | 109 | 0 | 0 | 109 | 1.000 | 12.89 |
| 19 | hp0 | gaussian | 109 | 0 | 0 | 109 | 0.997 | 17.12 |
| 19 | hp1 | energy_q1.0 | 109 | 24 | 21 | 64 | 0.114 | 1.16 |
| 19 | hp1 | gaussian | 109 | 24 | 8 | 77 | 0.153 | 1.31 |

Surrogate null, pooled: mean predicted vs observed permutation size
| montage | hp | kernel | predicted | observed |
|---|---|---|---|---|
| 8 | hp1 | energy_q1.0 | 0.106 | 0.017 |
| 8 | hp1 | gaussian | 0.093 | 0.056 |
| 19 | hp0 | energy_q1.0 | 0.928 | 0.849 |
| 19 | hp0 | gaussian | 0.916 | 0.842 |
| 19 | hp1 | energy_q1.0 | 0.127 | 0.024 |
| 19 | hp1 | gaussian | 0.097 | 0.060 |
| 64 | hp1 | energy_q1.0 | 0.148 | 0.005 |
| 64 | hp1 | gaussian | 0.113 | 0.032 |

## 8. Pillar C: 4 s motor-imagery epochs (19 channels)
| analysis | rate | kernel | Perm | DWB-20 | DWB-ad | RCBB-ad | 2S-SS-SN | LR-Sat | tests |
|---|---|---|---|---|---|---|---|---|---|
| C T1 vs T2 | 160 | E q1.0 | 0.529 [0.43,0.63] | 0.025 [0.01,0.05] | 0.033 [0.01,0.06] | 0.029 [0.01,0.05] | 0.054 [0.02,0.10] | 0.021 [0.00,0.05] | 240 |
| C T1 vs T2 | 160 | G | 0.650 [0.55,0.75] | 0.050 [0.03,0.07] | 0.050 [0.03,0.07] | 0.050 [0.03,0.07] | 0.079 [0.04,0.12] | 0.042 [0.02,0.07] | 240 |
| C T1 vs T2 | 40 | E q1.0 | 0.142 [0.09,0.20] | 0.062 [0.04,0.09] | 0.033 [0.02,0.05] | 0.033 [0.01,0.06] | 0.050 [0.02,0.09] | 0.008 [0.00,0.02] | 240 |
| C T1 vs T2 | 40 | G | 0.250 [0.18,0.32] | 0.092 [0.06,0.12] | 0.058 [0.03,0.09] | 0.046 [0.02,0.07] | 0.054 [0.02,0.10] | 0.046 [0.02,0.07] | 240 |
| C surrogate null | 160 | E q1.0 | 0.508 [0.42,0.60] | 0.079 [0.01,0.17] | 0.100 [0.03,0.18] | 0.092 [0.02,0.17] | 0.129 [0.07,0.20] | 0.083 [0.01,0.17] | 240 |
| C surrogate null | 160 | G | 0.583 [0.50,0.67] | 0.104 [0.03,0.20] | 0.133 [0.06,0.21] | 0.108 [0.03,0.20] | 0.146 [0.09,0.21] | 0.096 [0.02,0.19] | 240 |
| C surrogate null | 40 | E q1.0 | 0.050 [0.02,0.09] | 0.037 [0.02,0.06] | 0.025 [0.01,0.05] | 0.033 [0.01,0.06] | 0.046 [0.03,0.07] | 0.000 [0.00,0.00] | 240 |
| C surrogate null | 40 | G | 0.121 [0.08,0.16] | 0.067 [0.04,0.10] | 0.050 [0.03,0.08] | 0.058 [0.03,0.09] | 0.050 [0.03,0.07] | 0.013 [0.00,0.03] | 240 |

## 9. Flags on the primary analyses (40 Hz, 1 Hz high-pass), largest first
- ANTI-CONSERVATIVE C surrogate null d=19 160 Hz [gaussian] Perm: 0.583
- ANTI-CONSERVATIVE C surrogate null d=19 160 Hz [energy_q1.0] Perm: 0.508
- ANTI-CONSERVATIVE C surrogate null d=19 160 Hz [gaussian] 2S-SS-SN: 0.146
- ANTI-CONSERVATIVE C surrogate null d=19 40 Hz [gaussian] Perm: 0.121
- conservative C surrogate null d=19 40 Hz [energy_q1.0] LR-Sat: 0.000
- conservative A1 smoothed surrogate d=64 40 Hz [energy_q1.0] Perm: 0.005
- conservative A1 smoothed surrogate d=64 40 Hz [energy_q1.0] LR-Sat: 0.009
(7 flags in total)

## 10. Files
- checkpoints/stage_4/: replicates_stage4.parquet (per test p-values), summary_stage4_rates.csv, summary_stage4_agreement.csv, summary_stage4_trfloor.csv, screening.csv, surrogate_validation.csv, manifest_stage4.json
- figures/stage_4/fig1..fig4 (.png 300 DPI + .pdf)