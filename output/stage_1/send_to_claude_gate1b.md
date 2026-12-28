# Gate 1b audit report (send_to_claude_gate1b.md)

Generated 2026-12-21 08:06:11 | master seed 20261220 | seed namespace stage_id=11 | pre-registration: `reports/stage_1/gate1b_preregistration.json`

## 1. Run metadata
- Python 3.13.18 | numpy 2.4.6 | scipy 1.16.3 | CPU Intel(R) Xeon(R) CPU @ 2.20GHz (cpu_count 2) | dtype float64 | threads {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
- Design: 14 held-out configs x 3 kernels = 42 cells; n_x=n_y=250, R=500, B=499; spectral arm off; 21,000 replicate-kernel rows; NaN count in key columns = 0
- Compute: 0.53 worker-hours; 1 invocation(s), 0 resumed; 140/140 shards verified (sha256).
- T6 ledger: budget = 2-process wall-clock <= 15 h (user clarification) -> Stage 3 = 15.9 single-core h = ~8 h wall: PASS.
- Pre-registered primary variant `s2d`: Parzen truncation L = 2*M_f, M_f = max(2 m_hat, ceil(n^(1/3))), window scaled by kappa = 1/(1-W/n) (demeaning). Sensitivity: `s4d` (L=4M_f, demeaned), `s2` (L=2M_f, no demeaning).

## 2. Gate 1b scorecard (alpha=0.05; 42 cells)
| arm | slope [non-sat n] | RMSE prob | RMSE prob non-sat | RMSE logit non-sat | bias prob | Spearman mean/min | false-safe / pred-safe | iid pred range (mean) | gain vs base_tr [95% CI] | Sat vs same-window tr: gain [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| lambda_tr_implied (unfloored, audited Stage-1 arm 1) | 0.90 [39] | 0.203 | 0.211 | 1.54 | -0.117 | 0.725/0.431 | 12/24 | 0.050-0.050 (0.050) | - | - |
| lambda_tr_implied + M-floor (PSD, demeaned) | 0.86 [39] | 0.044 | 0.045 | 0.54 | -0.001 | 0.966/0.956 | 0/9 | 0.052-0.057 (0.054) | 78% [52, 91] | - |
| lambda_sat_psd + M-floor (PSD, demeaned) | 1.18 [39] | 0.051 | 0.053 | 0.57 | -0.019 | 0.967/0.952 | 0/9 | 0.043-0.053 (0.050) | 75% [49, 86] | -16% [-112, 11] (dRMSE -0.0070) |
| sens: tr, L=4M, demeaned | 0.78 [39] | 0.050 | 0.052 | 0.75 | +0.017 | 0.984/0.982 | 0/9 | 0.053-0.061 (0.056) | 75% [52, 87] | - |
| sens: sat, L=4M, demeaned | 1.15 [39] | 0.044 | 0.046 | 0.55 | -0.010 | 0.982/0.978 | 0/9 | 0.019-0.051 (0.045) | 78% [61, 85] | 11% [-61, 49] (dRMSE +0.0055) |
| sens: tr, L=2M, no demean | 0.88 [39] | 0.051 | 0.053 | 0.52 | -0.028 | 0.970/0.952 | 0/11 | 0.020-0.046 (0.037) | 75% [44, 90] | - |
| sens: sat, L=2M, no demean | 1.13 [39] | 0.062 | 0.065 | 0.72 | -0.043 | 0.973/0.960 | 1/11 | 0.014-0.045 (0.035) | 69% [39, 80] | -21% [-156, 12] (dRMSE -0.0108) |

Within-family Spearman: lambda_tr_implied: E1.0 0.800, gaussian 0.944, laplacian 0.431; lambda_tr_implied + M-floor: E1.0 0.956, gaussian 0.968, laplacian 0.974; lambda_sat_psd + M-floor: E1.0 0.952, gaussian 0.972, laplacian 0.978

False-safe cells for base_tr: DGP1 rho=+0.45 d=1 / laplacian (pred 0.052, obs 0.186); DGP1 rho=+0.15 d=5 / energy_q1.0 (pred 0.050, obs 0.164); DGP1 rho=+0.15 d=5 / gaussian (pred 0.050, obs 0.160); DGP1 rho=+0.15 d=5 / laplacian (pred 0.050, obs 0.160); DGP1 rho=+0.45 d=5 / laplacian (pred 0.051, obs 0.570); DGP1 rho=+0.15 d=20 / energy_q1.0 (pred 0.050, obs 0.284); DGP1 rho=+0.15 d=20 / gaussian (pred 0.050, obs 0.288); DGP1 rho=+0.15 d=20 / laplacian (pred 0.050, obs 0.282); DGP1 rho=+0.45 d=20 / laplacian (pred 0.050, obs 0.970); DGP3 GARCH(0.12,0.82) d=1 / energy_q1.0 (pred 0.050, obs 0.194); DGP3 GARCH(0.12,0.82) d=1 / gaussian (pred 0.050, obs 0.258); DGP3 GARCH(0.12,0.82) d=1 / laplacian (pred 0.050, obs 0.246)

## 3. Pre-registered pass rules
- lambda_tr_implied + M-floor (PSD, demeaned): zero_false_safe=ok, spearman>=0.85=ok, slope_in_[0.8,1.25]=ok, rmse_gain>=20%&CI>0=ok, iid_in_[0.03,0.10]=ok
- lambda_sat_psd + M-floor (PSD, demeaned): zero_false_safe=ok, spearman>=0.85=ok, slope_in_[0.8,1.25]=ok, rmse_gain>=20%&CI>0=ok, iid_in_[0.03,0.10]=ok

**Gate 1b outcome:** winner = tr_floor; both gated arms pass; Satterthwaite's 2nd moment adds no CI-significant gain -> lock the simpler scale-only tr_floor; gate_pass = True (final sign-off by Claude audit)

## 4. iid (rho=0) and demeaning check (mean predicted size at alpha=.05 vs observed permutation size)
| cell | observed | base_tr | tr_floor | sat_floor | sens s2 tr (no demean) | sens s2 sat (no demean) | lam_hat base / s2d |
|---|---|---|---|---|---|---|---|
| d=1 energy_q1.0 | 0.040 | 0.050 | 0.053 | 0.052 | 0.046 | 0.045 | 1.000 / 1.011 |
| d=1 gaussian | 0.044 | 0.050 | 0.053 | 0.052 | 0.046 | 0.045 | 1.000 / 1.011 |
| d=1 laplacian | 0.048 | 0.050 | 0.053 | 0.053 | 0.044 | 0.043 | 1.000 / 1.009 |
| d=5 energy_q1.0 | 0.056 | 0.050 | 0.053 | 0.051 | 0.038 | 0.037 | 1.000 / 1.004 |
| d=5 gaussian | 0.058 | 0.050 | 0.052 | 0.051 | 0.041 | 0.040 | 1.000 / 1.003 |
| d=5 laplacian | 0.056 | 0.050 | 0.053 | 0.051 | 0.033 | 0.031 | 1.000 / 1.004 |
| d=20 energy_q1.0 | 0.044 | 0.050 | 0.054 | 0.050 | 0.029 | 0.026 | 1.000 / 1.004 |
| d=20 gaussian | 0.044 | 0.050 | 0.053 | 0.051 | 0.035 | 0.033 | 1.000 / 1.004 |
| d=20 laplacian | 0.044 | 0.050 | 0.057 | 0.043 | 0.020 | 0.014 | 1.000 / 1.005 |

## 5. Design-selection evidence (old Stage-1 DGP1 configs, fresh seeds, R=50; truth = Stage-1 R=500)
| variant | arm | iid pred d=1/5/20 | false-safe (of 45) | prob RMSE |
|---|---|---|---|---|
| unfloored (Stage-1 arm 1) | tr | 0.050/0.050/0.050 | 7 | 0.163 |
| floor, L=1M, no demean | sat | 0.049/0.043/0.038 | 0 | 0.077 |
| floor, L=2M, no demean | sat | 0.048/0.036/0.025 | 0 | 0.048 |
| floor, L=4M, no demean (Stage-1 SUPP arm) | sat | 0.041/0.024/0.009 | 0 | 0.062 |
| floor, L=1M, demean | sat | 0.053/0.051/0.053 | 0 | 0.067 |
| floor, L=2M, demean  <-- PRE-REGISTERED PRIMARY | sat | 0.057/0.051/0.049 | 0 | 0.029 |
| floor, L=2M, demean | tr | 0.057/0.053/0.056 | 0 | 0.030 |
| floor, L=4M, demean | sat | 0.056/0.048/0.034 | 0 | 0.024 |
| NO floor, L=4M, demean | sat | 0.051/0.052/0.053 | 7 | 0.154 |

## 6. All 42 cells (observed vs mean predicted size at alpha=.05; full table: `checkpoints/stage_1b/summary_gate1b_cells.csv`)
| cell | obs .01/.05/.10 | base_tr | tr_floor | sat_floor | sens s4d sat | lam base [s2d] (oracle) | m_hat med | clip% |
|---|---|---|---|---|---|---|---|---|
| DGP1 rho=+0.00 d=1 E1.0 | 0.010/0.040/0.078 | 0.05±0.00 | 0.05±0.02 | 0.05±0.02 | 0.05 | 1.00 [1.01] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=1 gaussian | 0.008/0.044/0.098 | 0.05±0.00 | 0.05±0.02 | 0.05±0.02 | 0.05 | 1.00 [1.01] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=1 laplacian | 0.004/0.048/0.088 | 0.05±0.00 | 0.05±0.02 | 0.05±0.02 | 0.05 | 1.00 [1.01] (1.00) | 0 | 0 |
| DGP1 rho=+0.15 d=1 E1.0 | 0.034/0.090/0.160 | 0.05±0.00 | 0.09±0.02 | 0.10±0.03 | 0.10 | 1.00 [1.18] (1.16) | 0 | 0 |
| DGP1 rho=+0.15 d=1 gaussian | 0.030/0.094/0.146 | 0.05±0.00 | 0.08±0.02 | 0.08±0.03 | 0.09 | 1.00 [1.17] (1.15) | 0 | 0 |
| DGP1 rho=+0.15 d=1 laplacian | 0.028/0.092/0.136 | 0.05±0.00 | 0.08±0.02 | 0.08±0.03 | 0.09 | 1.00 [1.09] (1.08) | 0 | 0 |
| DGP1 rho=+0.45 d=1 E1.0 | 0.090/0.190/0.276 | 0.16±0.03 | 0.23±0.04 | 0.24±0.04 | 0.25 | 1.48 [1.79] (1.91) | 1 | 0 |
| DGP1 rho=+0.45 d=1 gaussian | 0.084/0.186/0.260 | 0.14±0.03 | 0.20±0.04 | 0.21±0.04 | 0.22 | 1.47 [1.77] (1.87) | 1 | 0 |
| DGP1 rho=+0.45 d=1 laplacian | 0.066/0.186/0.234 | 0.05±0.01 | 0.19±0.04 | 0.21±0.04 | 0.22 | 1.01 [1.42] (1.46) | 0 | 0 |
| DGP1 rho=+0.75 d=1 E1.0 | 0.348/0.506/0.602 | 0.52±0.07 | 0.54±0.05 | 0.46±0.04 | 0.49 | 3.37 [3.50] (4.41) | 3 | 0 |
| DGP1 rho=+0.75 d=1 gaussian | 0.352/0.512/0.598 | 0.47±0.06 | 0.49±0.05 | 0.45±0.04 | 0.49 | 3.46 [3.59] (4.48) | 3 | 0 |
| DGP1 rho=+0.75 d=1 laplacian | 0.342/0.488/0.592 | 0.34±0.09 | 0.53±0.06 | 0.46±0.04 | 0.49 | 1.84 [2.40] (2.89) | 1 | 0 |
| DGP1 rho=+0.00 d=5 E1.0 | 0.010/0.056/0.104 | 0.05±0.00 | 0.05±0.01 | 0.05±0.02 | 0.05 | 1.00 [1.00] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=5 gaussian | 0.008/0.058/0.096 | 0.05±0.00 | 0.05±0.02 | 0.05±0.02 | 0.05 | 1.00 [1.00] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=5 laplacian | 0.012/0.056/0.102 | 0.05±0.00 | 0.05±0.01 | 0.05±0.02 | 0.04 | 1.00 [1.00] (1.00) | 0 | 0 |
| DGP1 rho=+0.15 d=5 E1.0 | 0.052/0.164/0.278 | 0.05±0.00 | 0.14±0.03 | 0.17±0.04 | 0.17 | 1.00 [1.18] (1.15) | 0 | 0 |
| DGP1 rho=+0.15 d=5 gaussian | 0.056/0.160/0.270 | 0.05±0.00 | 0.14±0.03 | 0.15±0.03 | 0.16 | 1.00 [1.25] (1.21) | 0 | 0 |
| DGP1 rho=+0.15 d=5 laplacian | 0.044/0.160/0.242 | 0.05±0.00 | 0.13±0.03 | 0.17±0.04 | 0.17 | 1.00 [1.11] (1.09) | 0 | 0 |
| DGP1 rho=+0.45 d=5 E1.0 | 0.322/0.558/0.672 | 0.38±0.02 | 0.60±0.05 | 0.54±0.03 | 0.56 | 1.50 [1.81] (1.89) | 1 | 0 |
| DGP1 rho=+0.45 d=5 gaussian | 0.328/0.552/0.676 | 0.37±0.03 | 0.55±0.04 | 0.52±0.04 | 0.54 | 1.71 [2.13] (2.24) | 1 | 0 |
| DGP1 rho=+0.45 d=5 laplacian | 0.334/0.570/0.686 | 0.05±0.02 | 0.65±0.06 | 0.57±0.03 | 0.58 | 1.00 [1.51] (1.53) | 0 | 0 |
| DGP1 rho=+0.75 d=5 E1.0 | 0.902/0.958/0.982 | 0.96±0.02 | 0.97±0.01 | 0.88±0.01 | 0.90 | 3.31 [3.44] (4.46) | 3 | 0 |
| DGP1 rho=+0.75 d=5 gaussian | 0.902/0.960/0.980 | 0.93±0.02 | 0.93±0.02 | 0.88±0.02 | 0.90 | 4.66 [4.59] (5.81) | 4 | 0 |
| DGP1 rho=+0.75 d=5 laplacian | 0.934/0.980/0.990 | 0.96±0.04 | 1.00±0.00 | 0.91±0.01 | 0.92 | 2.21 [2.64] (3.25) | 2 | 0 |
| DGP1 rho=+0.00 d=20 E1.0 | 0.012/0.044/0.094 | 0.05±0.00 | 0.05±0.01 | 0.05±0.02 | 0.04 | 1.00 [1.00] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=20 gaussian | 0.012/0.044/0.094 | 0.05±0.00 | 0.05±0.01 | 0.05±0.02 | 0.05 | 1.00 [1.00] (1.00) | 0 | 0 |
| DGP1 rho=+0.00 d=20 laplacian | 0.012/0.044/0.094 | 0.05±0.00 | 0.06±0.01 | 0.04±0.02 | 0.02 | 1.00 [1.00] (1.00) | 0 | 1 |
| DGP1 rho=+0.15 d=20 E1.0 | 0.122/0.284/0.412 | 0.05±0.00 | 0.30±0.04 | 0.32±0.04 | 0.34 | 1.00 [1.18] (1.16) | 0 | 0 |
| DGP1 rho=+0.15 d=20 gaussian | 0.124/0.288/0.412 | 0.05±0.00 | 0.29±0.04 | 0.30±0.04 | 0.32 | 1.00 [1.27] (1.24) | 0 | 0 |
| DGP1 rho=+0.15 d=20 laplacian | 0.130/0.282/0.410 | 0.05±0.00 | 0.31±0.05 | 0.35±0.04 | 0.36 | 1.00 [1.11] (1.09) | 0 | 0 |
| DGP1 rho=+0.45 d=20 E1.0 | 0.852/0.952/0.976 | 0.77±0.01 | 0.98±0.01 | 0.88±0.01 | 0.86 | 1.50 [1.81] (1.89) | 1 | 0 |
| DGP1 rho=+0.45 d=20 gaussian | 0.848/0.946/0.972 | 0.74±0.01 | 0.94±0.01 | 0.88±0.01 | 0.87 | 1.75 [2.21] (2.32) | 1 | 0 |
| DGP1 rho=+0.45 d=20 laplacian | 0.904/0.970/0.986 | 0.05±0.00 | 0.99±0.00 | 0.88±0.01 | 0.86 | 1.00 [1.52] (1.55) | 0 | 0 |
| DGP1 rho=+0.75 d=20 E1.0 | 1.000/1.000/1.000 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00 | 3.34 [3.43] (4.43) | 3 | 0 |
| DGP1 rho=+0.75 d=20 gaussian | 1.000/1.000/1.000 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 1.00 | 4.87 [4.75] (6.01) | 4 | 0 |
| DGP1 rho=+0.75 d=20 laplacian | 1.000/1.000/1.000 | 1.00±0.00 | 1.00±0.00 | 1.00±0.00 | 0.99 | 2.31 [2.68] (3.28) | 2 | 0 |
| DGP2 (+0.1,+0.55) d=5 E1.0 | 0.272/0.456/0.590 | 0.24±0.03 | 0.49±0.06 | 0.46±0.04 | 0.49 | 1.32 [1.64] (1.72) | 0 | 0 |
| DGP2 (+0.1,+0.55) d=5 gaussian | 0.262/0.460/0.590 | 0.35±0.07 | 0.45±0.05 | 0.44±0.04 | 0.47 | 1.68 [1.90] (2.01) | 0 | 0 |
| DGP2 (+0.1,+0.55) d=5 laplacian | 0.272/0.470/0.606 | 0.22±0.07 | 0.53±0.07 | 0.49±0.04 | 0.52 | 1.19 [1.41] (1.44) | 0 | 0 |
| DGP3 GARCH(0.12,0.82) d=1 E1.0 | 0.062/0.194/0.294 | 0.05±0.00 | 0.09±0.03 | 0.08±0.03 | 0.12 | 1.00 [1.18] (1.40) | 0 | 0 |
| DGP3 GARCH(0.12,0.82) d=1 gaussian | 0.124/0.258/0.350 | 0.05±0.00 | 0.11±0.03 | 0.11±0.03 | 0.16 | 1.00 [1.29] (1.96) | 0 | 0 |
| DGP3 GARCH(0.12,0.82) d=1 laplacian | 0.116/0.246/0.334 | 0.05±0.00 | 0.10±0.03 | 0.11±0.04 | 0.16 | 1.00 [1.17] (1.17) | 0 | 0 |

## 7. Auto-generated anomaly list
- LARGE ERROR (tr_floor): DGP3 GARCH(0.12,0.82) d=1 gaussian: pred 0.107 vs obs 0.258
- LARGE ERROR (sat_floor): DGP3 GARCH(0.12,0.82) d=1 gaussian: pred 0.107 vs obs 0.258