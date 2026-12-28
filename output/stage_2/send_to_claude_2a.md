# Stage 2A audit report (send_to_claude_2a.md)

Generated 2026-12-22 07:42:41 | master seed 20261220 | stage_id=20 | pre-registration: `reports/stage_2/stage2a_preregistration.json`

## 1. Run metadata
- Python 3.13.18 | numpy 2.4.6 | scipy 1.16.3 | CPU Intel(R) Xeon(R) CPU @ 2.20GHz (cpu_count 2) | float64 | threads {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
- Design: 28 configs x 2 kernels = 56 cells; R=500 datasets/cell (each yields 2 selector outputs, x and y); permutation reference B=199; 28,000 rows; NaN in key columns = 0
- Compute: 1.12 worker-hours; wall 34.2 min (last invocation incl. oracles + unit checks); 1 invocation(s), 0 resumed; shards verified 280/280 (sha256).
- Caps: tight = floor(sqrt n) (15 @250, 22 @500); PW = ceil(min(3 sqrt n, n/3)) (48 @250, 68 @500). Main tables use the tight cap; PW-cap comparison in section 6.

## 2. Unit checks
| check | pass | threshold | detail |
|---|:-:|---|---|
| U1 PPW 2009 constants (D_CB=4/3 g^2, D_SB=2 g^2) vs AR(1) closed form | PASS | rel err < 1e-9 | `{"phi0.5": {"b_sb_closed_form_rel_err": 0.0, "cb_over_sb_vs_(3/2)^(1/3)_rel_err": 0.0, "matches_core_integer_routine": true}, "phi0.8": {"b_sb_closed_form_rel_err": 4.440892098500626e-16, "cb_over_sb_vs_(3/2)^(1/3)_rel_err": 2.220446049250313e-16, "matches_core_integer_routine": true}}` |
| U2 iid behaviour (b_hat~1; B1 null calibration z^2 mean~1, false-detect<=10%) | PASS | z2 in [0.9,1.2]; detect<=0.10; medians=1 | `{"note": "Plan B2 (info only, not a pass criterion): median b=3, P(b>2)=0.64", "z2_mean": 1.0437826284797211, "b1_false_detect_rate": 0.043333333333333335, "median_b_cb_tight": {"raw": 1.0, "b1": 1.0, "b2": 3.0, "b1na": 1.0, "b2na": 3.0, "ppw": 1.0, "st": 1.0}, "P_b_gt_2": {"raw": 0.0, "b1": 0.035, "b2": 0.635, "b1na": 0.035, "b2na": 0.65, "ppw": 0.03, "st": 0.058333333333333334}}` |
| U3 B1 scan critical value tau (95% null quantile) | PASS | |q95 - 4.16| < 0.25 | `{"q95": 4.115951512037953, "tau": 4.16}` |
| U4 demeaning adjustment removes the iid bias of g(0), G (M=14) | PASS | |mean g_adj/R0 - 1|<0.05, |mean G_adj/R0|<0.25 | `{"g_unadj": 0.901817279361615, "g_adj": 0.9845166805257807, "G_unadj": -0.4922515867025085, "G_adj": -0.04331198038275254}` |
| U5 kill/resume bit-identity (Stage 2A worker) | PASS | hashes identical | `{"interrupted": true, "rows_ref": 80, "rows_resumed": 80, "corrupt_detected": 1, "sha_ref": "fb94b763cb2fb75c", "sha_resumed": "fb94b763cb2fb75c"}` |
| U6 long-path oracle vs closed form (Gaussian VAR(1), rho=.6, d=5) | PASS | Lambda* within 15%, b*_CB(250) within 25% | `{"lam_rel_diff": 0.02372303433382139, "bcb_rel_diff": 0.04841899039302189, "detail": "oracle Lambda 3.284 / b* 9.66; closed form Lambda 3.364 / b* 10.15"}` |

## 3. Stage 2A decision gate (rules pre-registered)
- **Raw PW median b_CB (tight cap) over GARCH d=1 cells = 1.0**  -> rule 'median < 3' => **Plan B ACTIVATED**.

| selector | E_garch | E_ar | iid median b | iid P(b>2) | eligible (iid<=2, P<=0.10) | GARCH hit-rate (b>=b*/2) | AR hit-rate | GARCH d=1 median b |
|---|---|---|---|---|---|---|---|---|
| rkhs_pw_raw | 3.91 | 0.46 | 1.0 | 0.00 | yes | 0.38 | 0.84 | 1.0 |
| rkhs_planB1_portmanteau | 0.69 | 0.00 | 1.0 | 0.04 | yes | 0.66 | 0.95 | 6.0 |
| rkhs_planB2_mfloor | 1.52 | 0.16 | 3.5 | 0.66 | no | 0.53 | 0.96 | 7.5 |
| ppw_coord_raw(max) | 3.91 | 0.00 | 1.0 | 0.02 | yes | 0.41 | 1.00 | 1.0 |
| ppw_steelman_x_x2(max) | 0.20 | 0.00 | 1.0 | 0.04 | yes | 0.85 | 1.00 | 16.5 |
| planB1 (no demean) | 0.83 | 0.00 | 1.0 | 0.04 | yes | 0.65 | 0.96 | 5.5 |
| planB2 (no demean) | 1.55 | 0.13 | 3.5 | 0.70 | no | 0.51 | 0.96 | 7.0 |
| ppw_coord_raw(median) | 3.91 | 0.00 | 1.0 | 0.00 | yes | 0.39 | 1.00 | 1.0 |
| ppw_steelman(median) | 0.07 | 0.00 | 1.0 | 0.01 | yes | 0.82 | 1.00 | 16.5 |

E_* = median over cells of |log2(median b_hat / oracle b*)| (both tight-capped; lower is better). Hit-rate = share of datasets with b_hat >= b*/2.

**Plan B carried to Stage 2B: rkhs_planB1_portmanteau.** Beats the steelman PPW(X,X^2) on GARCH (E_garch 0.69 vs 0.20): **False**.

## 4. Selector comparison: median [Q1,Q3] of b_CB (tight cap; pooled x and y), f = % at floor (b=1), c = % at cap
| cell | oracle b* (raw / capped) | raw PW | Plan B1 | Plan B2 | PPW coord (max) | steelman X,X^2 (max) | B1 detect % | PW m_hat med |
|---|---|---|---|---|---|---|---|---|
| AR(1) rho=+0.00 d=1 n=250 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f96/c0 | 4 [3,5] f7/c0 | 1 [1,1] f100/c0 | 1 [1,1] f98/c0 | 4 | 0 |
| AR(1) rho=+0.00 d=1 n=250 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f95/c1 | 4 [3,5] f8/c0 | 1 [1,1] f100/c0 | 1 [1,1] f98/c0 | 5 | 0 |
| AR(1) rho=+0.30 d=1 n=250 E1.0 | 3.9 / 4 | 1 [1,1] f86/c0 | 4 [3,6] f4/c8 | 5 [3,6] f6/c0 | 4 [4,4] f5/c0 | 4 [4,4] f5/c0 | 97 | 0 |
| AR(1) rho=+0.30 d=1 n=250 gaussian | 3.8 / 4 | 1 [1,1] f86/c0 | 4 [3,5] f11/c6 | 5 [3,6] f5/c0 | 4 [4,4] f5/c0 | 4 [4,4] f5/c0 | 89 | 0 |
| AR(1) rho=+0.60 d=1 n=250 E1.0 | 9.0 / 9 | 5 [4,7] f0/c0 | 10 [8,15] f0/c32 | 8 [7,9] f0/c0 | 9 [7,10] f0/c5 | 9 [7,10] f0/c5 | 100 | 1 |
| AR(1) rho=+0.60 d=1 n=250 gaussian | 8.7 / 9 | 5 [4,7] f0/c0 | 9 [7,14] f0/c24 | 8 [7,9] f0/c0 | 9 [7,10] f0/c5 | 9 [7,10] f0/c5 | 100 | 1 |
| AR(1) rho=+0.85 d=1 n=250 E1.0 | 21.0 / 15 | 14 [12,15] f0/c40 | 15 [15,15] f0/c81 | 14 [12,15] f0/c40 | 15 [15,15] f0/c81 | 15 [15,15] f0/c81 | 100 | 5 |
| AR(1) rho=+0.85 d=1 n=250 gaussian | 20.0 / 15 | 14 [12,15] f0/c36 | 15 [15,15] f0/c79 | 14 [12,15] f0/c37 | 15 [15,15] f0/c81 | 15 [15,15] f0/c81 | 100 | 5 |
| AR(1) rho=-0.50 d=1 n=250 E1.0 | 2.6 / 3 | 7 [6,7] f18/c0 | 5 [3,7] f8/c10 | 4 [2,5] f11/c0 | 10 [7,15] f1/c36 | 10 [7,15] f0/c36 | 100 | 1 |
| AR(1) rho=-0.50 d=1 n=250 gaussian | 1.2 / 2 | 1 [1,6] f69/c0 | 4 [3,8] f9/c12 | 4 [3,5] f8/c0 | 10 [7,15] f1/c36 | 10 [7,15] f0/c36 | 99 | 0 |
| AR(1) rho=+0.00 d=5 n=250 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f92/c0 | 2 [2,3] f23/c0 | 1 [1,1] f96/c1 | 1 [1,1] f91/c1 | 8 | 0 |
| AR(1) rho=+0.00 d=5 n=250 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f93/c0 | 3 [2,4] f17/c0 | 1 [1,1] f96/c1 | 1 [1,1] f91/c1 | 7 | 0 |
| AR(1) rho=+0.30 d=5 n=250 E1.0 | 3.8 / 4 | 1 [1,1] f99/c0 | 4 [4,6] f2/c5 | 5 [4,5] f2/c0 | 5 [4,5] f0/c3 | 5 [4,7] f0/c3 | 100 | 0 |
| AR(1) rho=+0.30 d=5 n=250 gaussian | 4.4 / 5 | 4 [4,4] f12/c0 | 5 [5,6] f1/c7 | 5 [4,6] f1/c0 | 5 [4,5] f0/c3 | 5 [4,7] f0/c3 | 100 | 1 |
| AR(1) rho=+0.60 d=5 n=250 E1.0 | 9.0 / 9 | 5 [4,7] f0/c0 | 10 [8,13] f1/c20 | 8 [8,9] f0/c0 | 12 [10,14] f0/c21 | 12 [10,14] f0/c22 | 100 | 1 |
| AR(1) rho=+0.60 d=5 n=250 gaussian | 9.7 / 10 | 7 [7,8] f0/c0 | 10 [9,14] f0/c23 | 9 [9,10] f0/c0 | 12 [10,14] f0/c21 | 12 [10,14] f0/c22 | 100 | 2 |
| AR(1) rho=+0.85 d=5 n=250 E1.0 | 21.4 / 15 | 14 [13,15] f0/c34 | 15 [15,15] f0/c85 | 14 [14,15] f0/c34 | 15 [15,15] f0/c100 | 15 [15,15] f0/c100 | 100 | 5 |
| AR(1) rho=+0.85 d=5 n=250 gaussian | 22.2 / 15 | 15 [15,15] f0/c91 | 15 [15,15] f0/c86 | 15 [15,15] f0/c92 | 15 [15,15] f0/c100 | 15 [15,15] f0/c100 | 100 | 7 |
| AR(1) rho=-0.50 d=5 n=250 E1.0 | 2.3 / 3 | 7 [7,7] f0/c0 | 3 [2,5] f9/c2 | 3 [2,3] f13/c0 | 15 [15,15] f0/c87 | 15 [15,15] f0/c87 | 100 | 1 |
| AR(1) rho=-0.50 d=5 n=250 gaussian | 3.1 / 4 | 9 [3,10] f6/c0 | 4 [3,7] f7/c5 | 3 [2,4] f14/c0 | 15 [15,15] f0/c87 | 15 [15,15] f0/c87 | 100 | 1 |
| GARCH(.15,.80) d=1 n=250 E1.0 | 15.1 / 15 | 1 [1,1] f100/c0 | 1 [1,3] f74/c10 | 5 [4,7] f4/c0 | 1 [1,1] f95/c1 | 7 [1,15] f35/c28 | 26 | 0 |
| GARCH(.15,.80) d=1 n=250 gaussian | 25.2 / 15 | 1 [1,1] f100/c0 | 1 [1,11] f59/c22 | 7 [5,8] f2/c0 | 1 [1,1] f95/c1 | 7 [1,15] f35/c28 | 41 | 0 |
| GARCH(.20,.75) d=1 n=250 E1.0 | 17.9 / 15 | 1 [1,1] f100/c0 | 1 [1,11] f58/c19 | 6 [4,7] f3/c0 | 1 [1,1] f92/c2 | 12 [4,15] f18/c40 | 42 | 0 |
| GARCH(.20,.75) d=1 n=250 gaussian | 24.1 / 15 | 1 [1,1] f99/c0 | 9 [1,15] f39/c35 | 7 [6,9] f1/c0 | 1 [1,1] f92/c2 | 12 [4,15] f18/c40 | 61 | 0 |
| GARCH(.15,.80) d=5 indep-vol n=250 E1.0 | 0.8 / 1 | 1 [1,1] f100/c0 | 1 [1,5] f63/c8 | 4 [3,5] f7/c0 | 1 [1,1] f77/c5 | 15 [15,15] f0/c82 | 37 | 0 |
| GARCH(.15,.80) d=5 indep-vol n=250 gaussian | 16.7 / 15 | 1 [1,1] f100/c0 | 2 [1,12] f48/c20 | 5 [4,6] f3/c0 | 1 [1,1] f77/c5 | 15 [15,15] f0/c82 | 52 | 0 |
| GARCH(.15,.80) d=5 common-vol n=250 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f91/c1 | 3 [2,4] f16/c0 | 1 [1,1] f94/c1 | 1 [1,9] f53/c9 | 10 | 0 |
| GARCH(.15,.80) d=5 common-vol n=250 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f87/c3 | 4 [2,5] f9/c0 | 1 [1,1] f94/c1 | 1 [1,9] f53/c9 | 14 | 0 |
| AR(1) rho=+0.00 d=1 n=500 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f95/c0 | 4 [3,6] f7/c0 | 1 [1,1] f100/c0 | 1 [1,1] f99/c0 | 5 | 0 |
| AR(1) rho=+0.00 d=1 n=500 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f96/c0 | 5 [3,6] f6/c0 | 1 [1,1] f100/c0 | 1 [1,1] f99/c0 | 4 | 0 |
| AR(1) rho=+0.30 d=1 n=500 E1.0 | 4.9 / 5 | 4 [1,4] f32/c0 | 6 [4,8] f1/c8 | 6 [4,8] f3/c0 | 5 [5,5] f0/c0 | 5 [5,5] f0/c0 | 100 | 1 |
| AR(1) rho=+0.30 d=1 n=500 gaussian | 4.8 / 5 | 4 [1,4] f42/c0 | 5 [4,7] f1/c6 | 6 [4,8] f4/c0 | 5 [5,5] f0/c0 | 5 [5,5] f0/c0 | 99 | 1 |
| AR(1) rho=+0.60 d=1 n=500 E1.0 | 11.3 / 12 | 8 [8,9] f0/c0 | 13 [10,22] f0/c28 | 11 [10,12] f0/c0 | 12 [11,13] f0/c1 | 12 [11,13] f0/c1 | 100 | 2 |
| AR(1) rho=+0.60 d=1 n=500 gaussian | 11.0 / 12 | 8 [8,9] f0/c0 | 12 [9,20] f0/c22 | 11 [9,12] f0/c0 | 12 [11,13] f0/c1 | 12 [11,13] f0/c1 | 100 | 2 |
| AR(1) rho=+0.85 d=1 n=500 E1.0 | 26.5 / 22 | 20 [18,22] f0/c33 | 22 [21,22] f0/c73 | 20 [18,22] f0/c35 | 22 [21,22] f0/c71 | 22 [21,22] f0/c72 | 100 | 7 |
| AR(1) rho=+0.85 d=1 n=500 gaussian | 25.2 / 22 | 19 [17,22] f0/c25 | 22 [21,22] f0/c70 | 19 [17,22] f0/c28 | 22 [21,22] f0/c71 | 22 [21,22] f0/c72 | 100 | 6 |
| AR(1) rho=-0.50 d=1 n=500 E1.0 | 3.2 / 4 | 8 [3,9] f9/c0 | 5 [3,10] f6/c9 | 4 [3,5] f8/c0 | 10 [8,15] f0/c8 | 10 [8,15] f0/c8 | 100 | 1 |
| AR(1) rho=-0.50 d=1 n=500 gaussian | 1.6 / 2 | 6 [3,7] f16/c0 | 5 [3,9] f8/c8 | 4 [3,6] f7/c0 | 10 [8,15] f0/c8 | 10 [8,15] f0/c8 | 100 | 1 |
| AR(1) rho=+0.00 d=5 n=500 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f95/c0 | 3 [2,3] f18/c0 | 1 [1,1] f98/c0 | 1 [1,1] f94/c0 | 6 | 0 |
| AR(1) rho=+0.00 d=5 n=500 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f96/c0 | 3 [2,4] f14/c0 | 1 [1,1] f98/c0 | 1 [1,1] f94/c0 | 5 | 0 |
| AR(1) rho=+0.30 d=5 n=500 E1.0 | 4.8 / 5 | 4 [4,4] f13/c0 | 5 [5,7] f1/c3 | 6 [5,7] f0/c0 | 6 [5,8] f0/c0 | 6 [5,8] f0/c0 | 100 | 1 |
| AR(1) rho=+0.30 d=5 n=500 gaussian | 5.5 / 6 | 5 [5,5] f0/c0 | 6 [6,8] f1/c4 | 7 [5,7] f0/c0 | 6 [5,8] f0/c0 | 6 [5,8] f0/c0 | 100 | 1 |
| AR(1) rho=+0.60 d=5 n=500 E1.0 | 11.3 / 12 | 9 [8,9] f0/c0 | 12 [11,17] f1/c13 | 11 [11,12] f0/c0 | 14 [13,17] f0/c9 | 15 [13,17] f0/c9 | 100 | 2 |
| AR(1) rho=+0.60 d=5 n=500 gaussian | 12.2 / 13 | 11 [9,11] f0/c0 | 13 [11,18] f0/c17 | 12 [11,12] f0/c0 | 14 [13,17] f0/c9 | 15 [13,17] f0/c9 | 100 | 3 |
| AR(1) rho=+0.85 d=5 n=500 E1.0 | 26.9 / 22 | 20 [19,21] f0/c21 | 22 [21,22] f0/c74 | 21 [19,21] f0/c22 | 22 [22,22] f0/c100 | 22 [22,22] f0/c100 | 100 | 7 |
| AR(1) rho=+0.85 d=5 n=500 gaussian | 27.9 / 22 | 22 [21,22] f0/c67 | 22 [22,22] f0/c77 | 22 [22,22] f0/c80 | 22 [22,22] f0/c100 | 22 [22,22] f0/c100 | 100 | 9 |
| AR(1) rho=-0.50 d=5 n=500 E1.0 | 2.9 / 3 | 8 [8,9] f0/c0 | 4 [3,6] f6/c0 | 3 [2,4] f10/c0 | 18 [14,22] f0/c31 | 18 [14,22] f0/c31 | 100 | 1 |
| AR(1) rho=-0.50 d=5 n=500 gaussian | 3.9 / 4 | 3 [2,4] f5/c0 | 5 [3,8] f6/c2 | 3 [2,4] f13/c0 | 18 [14,22] f0/c31 | 18 [14,22] f0/c31 | 100 | 2 |
| GARCH(.15,.80) d=1 n=500 E1.0 | 19.0 / 20 | 1 [1,1] f100/c0 | 3 [1,17] f50/c19 | 8 [6,9] f2/c0 | 1 [1,1] f94/c1 | 21 [12,22] f9/c50 | 50 | 0 |
| GARCH(.15,.80) d=1 n=500 gaussian | 31.7 / 22 | 1 [1,1] f100/c0 | 14 [1,22] f30/c37 | 10 [8,11] f0/c0 | 1 [1,1] f94/c1 | 21 [12,22] f9/c50 | 70 | 0 |
| GARCH(.20,.75) d=1 n=500 E1.0 | 22.6 / 22 | 1 [1,1] f99/c0 | 12 [1,22] f32/c31 | 9 [7,10] f1/c0 | 1 [1,1] f89/c1 | 22 [16,22] f2/c57 | 68 | 0 |
| GARCH(.20,.75) d=1 n=500 gaussian | 30.3 / 22 | 1 [1,1] f97/c0 | 20 [11,22] f14/c48 | 11 [9,12] f0/c0 | 1 [1,1] f89/c1 | 22 [16,22] f2/c57 | 86 | 0 |
| GARCH(.15,.80) d=5 indep-vol n=500 E1.0 | 1.0 / 2 | 1 [1,1] f100/c0 | 6 [1,16] f36/c14 | 6 [5,6] f1/c0 | 1 [1,1] f76/c2 | 22 [22,22] f0/c97 | 64 | 0 |
| GARCH(.15,.80) d=5 indep-vol n=500 gaussian | 21.0 / 22 | 1 [1,1] f100/c0 | 17 [8,22] f14/c36 | 8 [7,9] f0/c0 | 1 [1,1] f76/c2 | 22 [22,22] f0/c97 | 86 | 0 |
| GARCH(.15,.80) d=5 common-vol n=500 E1.0 | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,1] f84/c1 | 4 [3,5] f7/c0 | 1 [1,1] f96/c0 | 7 [1,15] f35/c12 | 16 | 0 |
| GARCH(.15,.80) d=5 common-vol n=500 gaussian | 0.0 / 1 | 1 [1,1] f100/c0 | 1 [1,4] f71/c6 | 5 [4,7] f3/c0 | 1 [1,1] f96/c0 | 7 [1,15] f35/c12 | 29 | 0 |

## 5. b_SB medians (tight cap) vs oracle
| cell | b*_SB | raw | B1 | B2 | PPW | steelman |
|---|---|---|---|---|---|---|
| AR(1) rho=+0.00 d=1 n=250 E1.0 | 0.0 | 1 | 1 | 3 | 1 | 1 |
| AR(1) rho=+0.00 d=1 n=250 gaussian | 0.0 | 1 | 1 | 4 | 1 | 1 |
| AR(1) rho=+0.30 d=1 n=250 E1.0 | 3.4 | 1 | 4 | 4 | 4 | 4 |
| AR(1) rho=+0.30 d=1 n=250 gaussian | 3.3 | 1 | 3 | 4 | 4 | 4 |
| AR(1) rho=+0.60 d=1 n=250 E1.0 | 7.9 | 4 | 9 | 7 | 8 | 8 |
| AR(1) rho=+0.60 d=1 n=250 gaussian | 7.6 | 4 | 8 | 7 | 8 | 8 |
| AR(1) rho=+0.85 d=1 n=250 E1.0 | 18.4 | 12 | 15 | 12 | 15 | 15 |
| AR(1) rho=+0.85 d=1 n=250 gaussian | 17.5 | 12 | 15 | 12 | 15 | 15 |
| AR(1) rho=-0.50 d=1 n=250 E1.0 | 2.2 | 6 | 4 | 3 | 9 | 9 |
| AR(1) rho=-0.50 d=1 n=250 gaussian | 1.1 | 1 | 4 | 3 | 9 | 9 |
| AR(1) rho=+0.00 d=5 n=250 E1.0 | 0.0 | 1 | 1 | 2 | 1 | 1 |
| AR(1) rho=+0.00 d=5 n=250 gaussian | 0.0 | 1 | 1 | 2 | 1 | 1 |
| AR(1) rho=+0.30 d=5 n=250 E1.0 | 3.3 | 1 | 4 | 4 | 4 | 4 |
| AR(1) rho=+0.30 d=5 n=250 gaussian | 3.8 | 3 | 4 | 5 | 4 | 4 |
| AR(1) rho=+0.60 d=5 n=250 E1.0 | 7.8 | 4 | 8 | 7 | 10 | 10 |
| AR(1) rho=+0.60 d=5 n=250 gaussian | 8.4 | 7 | 9 | 8 | 10 | 10 |
| AR(1) rho=+0.85 d=5 n=250 E1.0 | 18.7 | 12 | 15 | 12 | 15 | 15 |
| AR(1) rho=+0.85 d=5 n=250 gaussian | 19.4 | 14 | 15 | 15 | 15 | 15 |
| AR(1) rho=-0.50 d=5 n=250 E1.0 | 2.0 | 6 | 3 | 2 | 15 | 15 |
| AR(1) rho=-0.50 d=5 n=250 gaussian | 2.7 | 8 | 4 | 3 | 15 | 15 |
| GARCH(.15,.80) d=1 n=250 E1.0 | 13.2 | 1 | 1 | 5 | 1 | 6 |
| GARCH(.15,.80) d=1 n=250 gaussian | 22.0 | 1 | 1 | 6 | 1 | 6 |
| GARCH(.20,.75) d=1 n=250 E1.0 | 15.7 | 1 | 1 | 5 | 1 | 11 |
| GARCH(.20,.75) d=1 n=250 gaussian | 21.0 | 1 | 8 | 7 | 1 | 11 |
| GARCH(.15,.80) d=5 indep-vol n=250 E1.0 | 0.7 | 1 | 1 | 3 | 1 | 15 |
| GARCH(.15,.80) d=5 indep-vol n=250 gaussian | 14.6 | 1 | 2 | 5 | 1 | 15 |
| GARCH(.15,.80) d=5 common-vol n=250 E1.0 | 0.0 | 1 | 1 | 2 | 1 | 1 |
| GARCH(.15,.80) d=5 common-vol n=250 gaussian | 0.0 | 1 | 1 | 3 | 1 | 1 |
| AR(1) rho=+0.00 d=1 n=500 E1.0 | 0.0 | 1 | 1 | 4 | 1 | 1 |
| AR(1) rho=+0.00 d=1 n=500 gaussian | 0.0 | 1 | 1 | 4 | 1 | 1 |
| AR(1) rho=+0.30 d=1 n=500 E1.0 | 4.3 | 4 | 5 | 5 | 5 | 5 |
| AR(1) rho=+0.30 d=1 n=500 gaussian | 4.2 | 4 | 5 | 5 | 5 | 5 |
| AR(1) rho=+0.60 d=1 n=500 E1.0 | 9.9 | 7 | 11 | 10 | 10 | 10 |
| AR(1) rho=+0.60 d=1 n=500 gaussian | 9.6 | 7 | 10 | 9 | 10 | 10 |
| AR(1) rho=+0.85 d=1 n=500 E1.0 | 23.1 | 18 | 22 | 18 | 21 | 21 |
| AR(1) rho=+0.85 d=1 n=500 gaussian | 22.0 | 16 | 22 | 17 | 21 | 21 |
| AR(1) rho=-0.50 d=1 n=500 E1.0 | 2.8 | 7 | 5 | 3 | 9 | 9 |
| AR(1) rho=-0.50 d=1 n=500 gaussian | 1.4 | 5 | 4 | 4 | 9 | 9 |
| AR(1) rho=+0.00 d=5 n=500 E1.0 | 0.0 | 1 | 1 | 2 | 1 | 1 |
| AR(1) rho=+0.00 d=5 n=500 gaussian | 0.0 | 1 | 1 | 3 | 1 | 1 |
| AR(1) rho=+0.30 d=5 n=500 E1.0 | 4.2 | 4 | 5 | 5 | 5 | 5 |
| AR(1) rho=+0.30 d=5 n=500 gaussian | 4.8 | 4 | 6 | 6 | 5 | 5 |
| AR(1) rho=+0.60 d=5 n=500 E1.0 | 9.9 | 7 | 11 | 10 | 13 | 13 |
| AR(1) rho=+0.60 d=5 n=500 gaussian | 10.6 | 10 | 12 | 10 | 13 | 13 |
| AR(1) rho=+0.85 d=5 n=500 E1.0 | 23.5 | 18 | 22 | 18 | 22 | 22 |
| AR(1) rho=+0.85 d=5 n=500 gaussian | 24.4 | 20 | 22 | 20 | 22 | 22 |
| AR(1) rho=-0.50 d=5 n=500 E1.0 | 2.5 | 7 | 4 | 3 | 16 | 16 |
| AR(1) rho=-0.50 d=5 n=500 gaussian | 3.4 | 3 | 4 | 3 | 16 | 16 |
| GARCH(.15,.80) d=1 n=500 E1.0 | 16.6 | 1 | 2 | 7 | 1 | 19 |
| GARCH(.15,.80) d=1 n=500 gaussian | 27.7 | 1 | 12 | 8 | 1 | 19 |
| GARCH(.20,.75) d=1 n=500 E1.0 | 19.8 | 1 | 10 | 8 | 1 | 21 |
| GARCH(.20,.75) d=1 n=500 gaussian | 26.5 | 1 | 18 | 10 | 1 | 21 |
| GARCH(.15,.80) d=5 indep-vol n=500 E1.0 | 0.9 | 1 | 6 | 5 | 1 | 22 |
| GARCH(.15,.80) d=5 indep-vol n=500 gaussian | 18.4 | 1 | 15 | 7 | 1 | 22 |
| GARCH(.15,.80) d=5 common-vol n=500 E1.0 | 0.0 | 1 | 1 | 3 | 1 | 6 |
| GARCH(.15,.80) d=5 common-vol n=500 gaussian | 0.0 | 1 | 1 | 5 | 1 | 6 |

## 6. Cap-rule comparison (mean over cells in group): median b under tight cap / PW cap  |  % at cap tight / PW
| group | n | raw | B1 | B2 | PPW | steelman |
|---|---|---|---|---|---|---|
| iid | 250 | 1.0/1.0  |  0%/0% | 1.0/1.0  |  0%/0% | 3.2/3.2  |  0%/0% | 1.0/1.0  |  0%/0% | 1.0/1.0  |  1%/0% |
| AR weak (0.3) | 250 | 1.8/1.8  |  0%/0% | 4.2/4.2  |  7%/0% | 5.0/5.0  |  0%/0% | 4.5/4.5  |  2%/0% | 4.5/4.5  |  2%/0% |
| AR mid (0.6) | 250 | 5.5/5.5  |  0%/0% | 9.8/9.8  |  25%/2% | 8.2/8.2  |  0%/0% | 10.5/10.5  |  13%/0% | 10.5/10.5  |  14%/0% |
| AR strong (0.85) | 250 | 14.2/14.5  |  50%/0% | 15.0/20.5  |  83%/2% | 14.2/14.8  |  51%/0% | 15.0/21.5  |  90%/1% | 15.0/21.5  |  91%/1% |
| AR neg (-0.5) | 250 | 6.0/6.0  |  0%/0% | 4.0/4.0  |  7%/0% | 3.5/3.5  |  0%/0% | 12.5/20.0  |  61%/0% | 12.5/20.0  |  62%/0% |
| GARCH | 250 | 1.0/1.0  |  0%/0% | 2.1/2.1  |  15%/0% | 5.1/5.1  |  0%/0% | 1.0/1.0  |  2%/0% | 8.8/10.8  |  40%/0% |
| iid | 500 | 1.0/1.0  |  0%/0% | 1.0/1.0  |  0%/0% | 3.8/3.8  |  0%/0% | 1.0/1.0  |  0%/0% | 1.0/1.0  |  0%/0% |
| AR weak (0.3) | 500 | 4.2/4.2  |  0%/0% | 5.5/5.5  |  5%/0% | 6.2/6.2  |  0%/0% | 5.5/5.5  |  0%/0% | 5.5/5.5  |  0%/0% |
| AR mid (0.6) | 500 | 9.0/9.0  |  0%/0% | 12.5/12.5  |  20%/2% | 11.2/11.2  |  0%/0% | 13.0/13.0  |  5%/0% | 13.5/13.5  |  5%/0% |
| AR strong (0.85) | 500 | 20.2/20.2  |  37%/0% | 22.0/27.2  |  74%/2% | 20.5/20.8  |  41%/0% | 22.0/28.5  |  85%/0% | 22.0/28.5  |  86%/0% |
| AR neg (-0.5) | 500 | 6.2/6.2  |  0%/0% | 4.8/4.8  |  5%/0% | 3.5/3.5  |  0%/0% | 14.0/14.0  |  19%/0% | 14.0/14.0  |  20%/0% |
| GARCH | 500 | 1.0/1.0  |  0%/0% | 9.2/9.2  |  24%/0% | 7.6/7.6  |  0%/0% | 1.0/1.0  |  1%/0% | 18.0/22.4  |  54%/0% |

## 7. Long-run trace accuracy  g_hat(0)/g_oracle(0): median [Q1,Q3];  % datasets where g(0) floor (0.1 R0) is active
| cell | Lambda* | raw | B1 (adj) | B2 (adj) | B2 (no adj) | g-floor % raw/B1/B2 |
|---|---|---|---|---|---|---|
| AR(1) rho=+0.00 d=1 n=250 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 0.99 [0.90,1.10] | 0.95 [0.87,1.06] | 0/0/0 |
| AR(1) rho=+0.00 d=1 n=250 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.00 [0.89,1.11] | 0.96 [0.85,1.07] | 0/0/0 |
| AR(1) rho=+0.30 d=1 n=250 E1.0 | 1.44 | 0.69 [0.69,0.69] | 0.94 [0.87,1.06] | 1.01 [0.90,1.12] | 0.97 [0.86,1.07] | 0/0/0 |
| AR(1) rho=+0.30 d=1 n=250 gaussian | 1.42 | 0.70 [0.70,0.70] | 0.94 [0.87,1.05] | 0.99 [0.89,1.11] | 0.95 [0.85,1.06] | 0/0/0 |
| AR(1) rho=+0.60 d=1 n=250 E1.0 | 2.63 | 0.66 [0.63,0.89] | 0.95 [0.76,1.18] | 0.96 [0.86,1.06] | 0.92 [0.82,1.01] | 0/0/0 |
| AR(1) rho=+0.60 d=1 n=250 gaussian | 2.61 | 0.68 [0.65,0.91] | 0.95 [0.78,1.15] | 0.97 [0.86,1.07] | 0.93 [0.83,1.02] | 0/0/0 |
| AR(1) rho=+0.85 d=1 n=250 E1.0 | 7.48 | 0.72 [0.60,0.88] | 0.92 [0.67,1.25] | 0.77 [0.63,0.95] | 0.72 [0.60,0.88] | 0/0/0 |
| AR(1) rho=+0.85 d=1 n=250 gaussian | 7.63 | 0.74 [0.63,0.89] | 0.91 [0.67,1.22] | 0.79 [0.66,0.96] | 0.74 [0.63,0.89] | 0/0/0 |
| AR(1) rho=-0.50 d=1 n=250 E1.0 | 0.73 | 0.77 [0.71,0.83] | 1.01 [0.92,1.12] | 1.01 [0.94,1.09] | 0.97 [0.90,1.05] | 0/0/0 |
| AR(1) rho=-0.50 d=1 n=250 gaussian | 0.82 | 1.22 [0.74,1.22] | 1.00 [0.88,1.14] | 1.01 [0.90,1.12] | 0.97 [0.86,1.08] | 0/0/0 |
| AR(1) rho=+0.00 d=5 n=250 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.00 [0.96,1.04] | 0.96 [0.92,1.00] | 0/0/0 |
| AR(1) rho=+0.00 d=5 n=250 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.00 [0.94,1.06] | 0.95 [0.90,1.01] | 0/0/0 |
| AR(1) rho=+0.30 d=5 n=250 E1.0 | 1.43 | 0.70 [0.70,0.70] | 1.00 [0.93,1.05] | 1.02 [0.97,1.07] | 0.98 [0.93,1.03] | 0/0/0 |
| AR(1) rho=+0.30 d=5 n=250 gaussian | 1.60 | 0.90 [0.88,0.92] | 1.00 [0.92,1.06] | 1.02 [0.96,1.09] | 0.98 [0.92,1.05] | 0/0/0 |
| AR(1) rho=+0.60 d=5 n=250 E1.0 | 2.64 | 0.65 [0.64,0.86] | 0.98 [0.89,1.08] | 0.97 [0.92,1.01] | 0.93 [0.88,0.97] | 0/0/0 |
| AR(1) rho=+0.60 d=5 n=250 gaussian | 3.28 | 0.82 [0.79,0.84] | 0.98 [0.87,1.09] | 0.96 [0.91,1.01] | 0.92 [0.88,0.97] | 0/0/0 |
| AR(1) rho=+0.85 d=5 n=250 E1.0 | 7.69 | 0.71 [0.67,0.79] | 0.98 [0.85,1.13] | 0.75 [0.71,0.85] | 0.71 [0.67,0.79] | 0/0/0 |
| AR(1) rho=+0.85 d=5 n=250 gaussian | 10.22 | 0.77 [0.70,0.85] | 0.98 [0.84,1.14] | 0.84 [0.76,0.94] | 0.77 [0.70,0.85] | 0/0/0 |
| AR(1) rho=-0.50 d=5 n=250 E1.0 | 0.74 | 0.74 [0.72,0.76] | 1.01 [0.97,1.05] | 1.01 [0.98,1.03] | 0.97 [0.94,0.99] | 0/0/0 |
| AR(1) rho=-0.50 d=5 n=250 gaussian | 0.66 | 0.65 [0.61,1.03] | 1.02 [0.96,1.10] | 1.02 [0.97,1.07] | 0.98 [0.93,1.02] | 0/0/0 |
| GARCH(.15,.80) d=1 n=250 E1.0 | 1.70 | 0.59 [0.59,0.59] | 0.59 [0.59,0.59] | 0.72 [0.64,0.80] | 0.69 [0.62,0.77] | 0/0/0 |
| GARCH(.15,.80) d=1 n=250 gaussian | 2.50 | 0.40 [0.40,0.40] | 0.40 [0.40,0.77] | 0.55 [0.49,0.63] | 0.53 [0.47,0.60] | 0/0/0 |
| GARCH(.20,.75) d=1 n=250 E1.0 | 2.02 | 0.49 [0.49,0.49] | 0.50 [0.50,0.86] | 0.64 [0.58,0.73] | 0.62 [0.56,0.70] | 0/0/0 |
| GARCH(.20,.75) d=1 n=250 gaussian | 2.76 | 0.36 [0.36,0.36] | 0.59 [0.36,0.98] | 0.55 [0.48,0.62] | 0.53 [0.46,0.60] | 0/0/0 |
| GARCH(.15,.80) d=5 indep-vol n=250 E1.0 | 1.04 | 0.96 [0.96,0.96] | 0.97 [0.97,1.17] | 1.09 [1.03,1.15] | 1.04 [0.99,1.10] | 0/0/0 |
| GARCH(.15,.80) d=5 indep-vol n=250 gaussian | 1.81 | 0.55 [0.55,0.55] | 0.62 [0.55,0.91] | 0.68 [0.63,0.74] | 0.65 [0.60,0.71] | 0/0/0 |
| GARCH(.15,.80) d=5 common-vol n=250 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.06 [1.01,1.11] | 1.02 [0.97,1.06] | 0/0/0 |
| GARCH(.15,.80) d=5 common-vol n=250 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.11 [1.04,1.18] | 1.07 [0.99,1.13] | 0/0/0 |
| AR(1) rho=+0.00 d=1 n=500 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 0.99 [0.92,1.07] | 0.97 [0.90,1.04] | 0/0/0 |
| AR(1) rho=+0.00 d=1 n=500 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 0.99 [0.91,1.08] | 0.97 [0.89,1.05] | 0/0/0 |
| AR(1) rho=+0.30 d=1 n=500 E1.0 | 1.44 | 0.92 [0.69,0.94] | 0.98 [0.89,1.08] | 1.01 [0.93,1.11] | 0.99 [0.91,1.08] | 0/0/0 |
| AR(1) rho=+0.30 d=1 n=500 gaussian | 1.42 | 0.92 [0.70,0.95] | 0.96 [0.90,1.07] | 1.01 [0.91,1.11] | 0.98 [0.89,1.08] | 0/0/0 |
| AR(1) rho=+0.60 d=1 n=500 E1.0 | 2.63 | 0.85 [0.81,0.89] | 0.96 [0.81,1.15] | 0.98 [0.91,1.06] | 0.96 [0.88,1.04] | 0/0/0 |
| AR(1) rho=+0.60 d=1 n=500 gaussian | 2.61 | 0.86 [0.82,0.90] | 0.97 [0.83,1.12] | 0.99 [0.91,1.07] | 0.97 [0.88,1.04] | 0/0/0 |
| AR(1) rho=+0.85 d=1 n=500 E1.0 | 7.48 | 0.82 [0.71,0.95] | 0.95 [0.72,1.23] | 0.86 [0.74,1.00] | 0.82 [0.71,0.95] | 0/0/0 |
| AR(1) rho=+0.85 d=1 n=500 gaussian | 7.63 | 0.82 [0.73,0.95] | 0.95 [0.74,1.21] | 0.86 [0.75,1.00] | 0.82 [0.73,0.95] | 0/0/0 |
| AR(1) rho=-0.50 d=1 n=500 E1.0 | 0.73 | 0.81 [0.75,1.02] | 1.02 [0.94,1.10] | 1.02 [0.96,1.08] | 1.00 [0.94,1.06] | 0/0/0 |
| AR(1) rho=-0.50 d=1 n=500 gaussian | 0.82 | 0.83 [0.77,1.08] | 1.01 [0.91,1.12] | 1.02 [0.93,1.11] | 0.99 [0.91,1.08] | 0/0/0 |
| AR(1) rho=+0.00 d=5 n=500 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.00 [0.97,1.03] | 0.98 [0.95,1.01] | 0/0/0 |
| AR(1) rho=+0.00 d=5 n=500 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.00 [0.96,1.05] | 0.98 [0.94,1.02] | 0/0/0 |
| AR(1) rho=+0.30 d=5 n=500 E1.0 | 1.43 | 0.92 [0.91,0.94] | 1.00 [0.96,1.04] | 1.02 [0.98,1.06] | 1.00 [0.96,1.03] | 0/0/0 |
| AR(1) rho=+0.30 d=5 n=500 gaussian | 1.60 | 0.91 [0.89,0.92] | 1.00 [0.95,1.06] | 1.02 [0.98,1.07] | 1.00 [0.96,1.05] | 0/0/0 |
| AR(1) rho=+0.60 d=5 n=500 E1.0 | 2.64 | 0.85 [0.83,0.86] | 1.00 [0.92,1.09] | 0.99 [0.95,1.03] | 0.96 [0.93,1.00] | 0/0/0 |
| AR(1) rho=+0.60 d=5 n=500 gaussian | 3.28 | 0.92 [0.81,0.95] | 1.00 [0.91,1.11] | 0.99 [0.95,1.03] | 0.96 [0.92,1.00] | 0/0/0 |
| AR(1) rho=+0.85 d=5 n=500 E1.0 | 7.69 | 0.81 [0.75,0.85] | 0.97 [0.87,1.09] | 0.84 [0.77,0.88] | 0.81 [0.75,0.85] | 0/0/0 |
| AR(1) rho=+0.85 d=5 n=500 gaussian | 10.22 | 0.84 [0.79,0.89] | 0.97 [0.86,1.10] | 0.89 [0.83,0.94] | 0.84 [0.79,0.89] | 0/0/0 |
| AR(1) rho=-0.50 d=5 n=500 E1.0 | 0.74 | 0.75 [0.74,0.77] | 1.01 [0.98,1.04] | 1.01 [0.99,1.03] | 0.99 [0.97,1.01] | 0/0/0 |
| AR(1) rho=-0.50 d=5 n=500 gaussian | 0.66 | 1.05 [1.02,1.07] | 1.03 [0.98,1.08] | 1.03 [1.00,1.07] | 1.01 [0.97,1.04] | 0/0/0 |
| GARCH(.15,.80) d=1 n=500 E1.0 | 1.70 | 0.59 [0.59,0.59] | 0.59 [0.59,1.04] | 0.76 [0.69,0.82] | 0.74 [0.68,0.80] | 0/0/0 |
| GARCH(.15,.80) d=1 n=500 gaussian | 2.50 | 0.40 [0.40,0.40] | 0.68 [0.40,1.05] | 0.59 [0.53,0.65] | 0.58 [0.52,0.64] | 0/0/0 |
| GARCH(.20,.75) d=1 n=500 E1.0 | 2.02 | 0.49 [0.49,0.49] | 0.76 [0.50,1.12] | 0.69 [0.62,0.76] | 0.67 [0.61,0.74] | 0/0/0 |
| GARCH(.20,.75) d=1 n=500 gaussian | 2.76 | 0.36 [0.36,0.36] | 0.80 [0.58,1.17] | 0.59 [0.53,0.66] | 0.58 [0.52,0.65] | 0/0/0 |
| GARCH(.15,.80) d=5 indep-vol n=500 E1.0 | 1.04 | 0.96 [0.96,0.96] | 1.14 [0.96,1.38] | 1.11 [1.07,1.16] | 1.08 [1.04,1.13] | 0/0/0 |
| GARCH(.15,.80) d=5 indep-vol n=500 gaussian | 1.81 | 0.55 [0.55,0.55] | 0.88 [0.71,1.13] | 0.71 [0.68,0.76] | 0.70 [0.66,0.74] | 0/0/0 |
| GARCH(.15,.80) d=5 common-vol n=500 E1.0 | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] | 1.08 [1.04,1.12] | 1.05 [1.02,1.09] | 0/0/0 |
| GARCH(.15,.80) d=5 common-vol n=500 gaussian | 1.00 | 1.00 [1.00,1.00] | 1.00 [1.00,1.14] | 1.14 [1.08,1.20] | 1.11 [1.06,1.17] | 0/0/0 |

## 8. Per-dataset (replicate-level) false-safe rate of the locked tr_floor diagnostic
Definitions: danger cell = permutation size(0.05) > 0.10; benign = size <= 0.075; safe label = predicted size <= 0.075. FS = P(safe label | dataset in danger cell). FA = P(not safe | dataset in benign cell). Cell-level (mean-prediction) false-safe cells listed separately.

| source | FS rate (danger rows) | #danger rows | FA rate (benign rows) | #benign rows | cell-level false-safe cells |
|---|---|---|---|---|---|
| Stage 2A, locked tr_floor | 0.050 | 20000 | 0.029 | 8000 | 0 |
| Stage 1b (held-out, locked tr_floor) | 0.025 | 15000 | 0.086 | 4500 | - |
| Stage 2A, unfloored baseline (reference) | 0.466 | 20000 | 0.000 | - | - |

By family (cell-averaged):

| source | family | danger cells | FS rate | benign cells | FA rate |
|---|---|---|---|---|---|
| 2A | AR | 24 | 0.002 | 16 | 0.029 |
| 2A | GARCH | 16 | 0.122 | 0 | nan |
| 1b | AR | 27 | 0.001 | 9 | 0.086 |
| 1b | GARCH | 3 | 0.245 | 0 | nan |

Per-cell detail (2A):

| cell | perm size | class | mean pred (sd) | per-dataset P(safe) |
|---|---|---|---|---|
| AR(1) rho=+0.00 d=1 n=250 E1.0 | 0.042 | benign | 0.052 (0.017) | 0.906 |
| AR(1) rho=+0.00 d=1 n=250 gaussian | 0.050 | benign | 0.051 (0.016) | 0.916 |
| AR(1) rho=+0.30 d=1 n=250 E1.0 | 0.128 | danger | 0.145 (0.034) | 0.008 |
| AR(1) rho=+0.30 d=1 n=250 gaussian | 0.120 | danger | 0.127 (0.030) | 0.034 |
| AR(1) rho=+0.60 d=1 n=250 E1.0 | 0.348 | danger | 0.363 (0.052) | 0.000 |
| AR(1) rho=+0.60 d=1 n=250 gaussian | 0.330 | danger | 0.321 (0.048) | 0.000 |
| AR(1) rho=+0.85 d=1 n=250 E1.0 | 0.696 | danger | 0.725 (0.068) | 0.000 |
| AR(1) rho=+0.85 d=1 n=250 gaussian | 0.720 | danger | 0.665 (0.068) | 0.000 |
| AR(1) rho=-0.50 d=1 n=250 E1.0 | 0.002 | benign | 0.014 (0.005) | 1.000 |
| AR(1) rho=-0.50 d=1 n=250 gaussian | 0.026 | benign | 0.027 (0.011) | 1.000 |
| AR(1) rho=+0.00 d=5 n=250 E1.0 | 0.046 | benign | 0.052 (0.014) | 0.932 |
| AR(1) rho=+0.00 d=5 n=250 gaussian | 0.046 | benign | 0.051 (0.014) | 0.932 |
| AR(1) rho=+0.30 d=5 n=250 E1.0 | 0.318 | danger | 0.332 (0.051) | 0.000 |
| AR(1) rho=+0.30 d=5 n=250 gaussian | 0.316 | danger | 0.317 (0.045) | 0.000 |
| AR(1) rho=+0.60 d=5 n=250 E1.0 | 0.792 | danger | 0.852 (0.028) | 0.000 |
| AR(1) rho=+0.60 d=5 n=250 gaussian | 0.796 | danger | 0.779 (0.029) | 0.000 |
| AR(1) rho=+0.85 d=5 n=250 E1.0 | 0.998 | danger | 0.998 (0.001) | 0.000 |
| AR(1) rho=+0.85 d=5 n=250 gaussian | 0.998 | danger | 0.988 (0.004) | 0.000 |
| AR(1) rho=-0.50 d=5 n=250 E1.0 | 0.000 | benign | 0.003 (0.001) | 1.000 |
| AR(1) rho=-0.50 d=5 n=250 gaussian | 0.002 | benign | 0.003 (0.001) | 1.000 |
| GARCH(.15,.80) d=1 n=250 E1.0 | 0.282 | danger | 0.103 (0.035) | 0.228 |
| GARCH(.15,.80) d=1 n=250 gaussian | 0.352 | danger | 0.131 (0.043) | 0.080 |
| GARCH(.20,.75) d=1 n=250 E1.0 | 0.318 | danger | 0.131 (0.060) | 0.084 |
| GARCH(.20,.75) d=1 n=250 gaussian | 0.368 | danger | 0.165 (0.062) | 0.014 |
| GARCH(.15,.80) d=5 indep-vol n=250 E1.0 | 0.352 | danger | 0.118 (0.038) | 0.104 |
| GARCH(.15,.80) d=5 indep-vol n=250 gaussian | 0.490 | danger | 0.149 (0.051) | 0.016 |
| GARCH(.15,.80) d=5 common-vol n=250 E1.0 | 0.200 | danger | 0.078 (0.022) | 0.496 |
| GARCH(.15,.80) d=5 common-vol n=250 gaussian | 0.250 | danger | 0.089 (0.026) | 0.340 |
| AR(1) rho=+0.00 d=1 n=500 E1.0 | 0.042 | benign | 0.051 (0.013) | 0.954 |
| AR(1) rho=+0.00 d=1 n=500 gaussian | 0.062 | benign | 0.051 (0.013) | 0.966 |
| AR(1) rho=+0.30 d=1 n=500 E1.0 | 0.148 | danger | 0.147 (0.028) | 0.002 |
| AR(1) rho=+0.30 d=1 n=500 gaussian | 0.144 | danger | 0.130 (0.025) | 0.012 |
| AR(1) rho=+0.60 d=1 n=500 E1.0 | 0.346 | danger | 0.374 (0.040) | 0.000 |
| AR(1) rho=+0.60 d=1 n=500 gaussian | 0.340 | danger | 0.330 (0.037) | 0.000 |
| AR(1) rho=+0.85 d=1 n=500 E1.0 | 0.690 | danger | 0.751 (0.051) | 0.000 |
| AR(1) rho=+0.85 d=1 n=500 gaussian | 0.702 | danger | 0.689 (0.051) | 0.000 |
| AR(1) rho=-0.50 d=1 n=500 E1.0 | 0.008 | benign | 0.014 (0.004) | 1.000 |
| AR(1) rho=-0.50 d=1 n=500 gaussian | 0.028 | benign | 0.027 (0.008) | 1.000 |
| AR(1) rho=+0.00 d=5 n=500 E1.0 | 0.044 | benign | 0.052 (0.011) | 0.970 |
| AR(1) rho=+0.00 d=5 n=500 gaussian | 0.044 | benign | 0.052 (0.011) | 0.966 |
| AR(1) rho=+0.30 d=5 n=500 E1.0 | 0.358 | danger | 0.332 (0.041) | 0.000 |
| AR(1) rho=+0.30 d=5 n=500 gaussian | 0.344 | danger | 0.318 (0.036) | 0.000 |
| AR(1) rho=+0.60 d=5 n=500 E1.0 | 0.806 | danger | 0.868 (0.021) | 0.000 |
| AR(1) rho=+0.60 d=5 n=500 gaussian | 0.808 | danger | 0.796 (0.022) | 0.000 |
| AR(1) rho=+0.85 d=5 n=500 E1.0 | 0.998 | danger | 0.999 (0.000) | 0.000 |
| AR(1) rho=+0.85 d=5 n=500 gaussian | 0.998 | danger | 0.992 (0.003) | 0.000 |
| AR(1) rho=-0.50 d=5 n=500 E1.0 | 0.000 | benign | 0.003 (0.001) | 1.000 |
| AR(1) rho=-0.50 d=5 n=500 gaussian | 0.000 | benign | 0.003 (0.001) | 1.000 |
| GARCH(.15,.80) d=1 n=500 E1.0 | 0.296 | danger | 0.117 (0.048) | 0.058 |
| GARCH(.15,.80) d=1 n=500 gaussian | 0.386 | danger | 0.148 (0.037) | 0.004 |
| GARCH(.20,.75) d=1 n=500 E1.0 | 0.308 | danger | 0.147 (0.050) | 0.022 |
| GARCH(.20,.75) d=1 n=500 gaussian | 0.410 | danger | 0.188 (0.054) | 0.000 |
| GARCH(.15,.80) d=5 indep-vol n=500 E1.0 | 0.426 | danger | 0.131 (0.033) | 0.012 |
| GARCH(.15,.80) d=5 indep-vol n=500 gaussian | 0.558 | danger | 0.173 (0.047) | 0.002 |
| GARCH(.15,.80) d=5 common-vol n=500 E1.0 | 0.240 | danger | 0.084 (0.019) | 0.338 |
| GARCH(.15,.80) d=5 common-vol n=500 gaussian | 0.282 | danger | 0.099 (0.023) | 0.156 |

## 9. Oracle table (long path N=50,000)
| key | kernel | Lambda* | m_hat* | M* | b*_CB(250) | b*_CB(500) | b*_SB(250) | b*_SB(500) |
|---|---|---|---|---|---|---|---|---|
| var1_d1_rho+0.00 | gaussian | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| var1_d1_rho+0.00 | E1.0 | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| var1_d1_rho+0.30 | gaussian | 1.42 | 2 | 4 | 3.8 | 4.8 | 3.3 | 4.2 |
| var1_d1_rho+0.30 | E1.0 | 1.44 | 2 | 4 | 3.9 | 4.9 | 3.4 | 4.3 |
| var1_d1_rho+0.60 | gaussian | 2.61 | 6 | 12 | 8.7 | 11.0 | 7.6 | 9.6 |
| var1_d1_rho+0.60 | E1.0 | 2.63 | 6 | 12 | 9.0 | 11.3 | 7.9 | 9.9 |
| var1_d1_rho+0.85 | gaussian | 7.63 | 18 | 36 | 20.0 | 25.2 | 17.5 | 22.0 |
| var1_d1_rho+0.85 | E1.0 | 7.48 | 19 | 38 | 21.0 | 26.5 | 18.4 | 23.1 |
| var1_d1_rho-0.50 | gaussian | 0.82 | 4 | 8 | 1.2 | 1.6 | 1.1 | 1.4 |
| var1_d1_rho-0.50 | E1.0 | 0.73 | 4 | 8 | 2.6 | 3.2 | 2.2 | 2.8 |
| var1_d5_rho+0.00 | gaussian | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| var1_d5_rho+0.00 | E1.0 | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| var1_d5_rho+0.30 | gaussian | 1.60 | 2 | 4 | 4.4 | 5.5 | 3.8 | 4.8 |
| var1_d5_rho+0.30 | E1.0 | 1.43 | 2 | 4 | 3.8 | 4.8 | 3.3 | 4.2 |
| var1_d5_rho+0.60 | gaussian | 3.28 | 6 | 12 | 9.7 | 12.2 | 8.4 | 10.6 |
| var1_d5_rho+0.60 | E1.0 | 2.64 | 6 | 12 | 9.0 | 11.3 | 7.8 | 9.9 |
| var1_d5_rho+0.85 | gaussian | 10.22 | 21 | 42 | 22.2 | 27.9 | 19.4 | 24.4 |
| var1_d5_rho+0.85 | E1.0 | 7.69 | 20 | 40 | 21.4 | 26.9 | 18.7 | 23.5 |
| var1_d5_rho-0.50 | gaussian | 0.66 | 5 | 10 | 3.1 | 3.9 | 2.7 | 3.4 |
| var1_d5_rho-0.50 | E1.0 | 0.74 | 4 | 8 | 2.3 | 2.9 | 2.0 | 2.5 |
| garch_a0.15_b0.80_d1_independent | gaussian | 2.50 | 19 | 38 | 25.2 | 31.7 | 22.0 | 27.7 |
| garch_a0.15_b0.80_d1_independent | E1.0 | 1.70 | 11 | 22 | 15.1 | 19.0 | 13.2 | 16.6 |
| garch_a0.20_b0.75_d1_independent | gaussian | 2.76 | 19 | 38 | 24.1 | 30.3 | 21.0 | 26.5 |
| garch_a0.20_b0.75_d1_independent | E1.0 | 2.02 | 13 | 26 | 17.9 | 22.6 | 15.7 | 19.8 |
| garch_a0.15_b0.80_d5_independent | gaussian | 1.81 | 12 | 24 | 16.7 | 21.0 | 14.6 | 18.4 |
| garch_a0.15_b0.80_d5_independent | E1.0 | 1.04 | 1 | 2 | 0.8 | 1.0 | 0.7 | 0.9 |
| garch_a0.15_b0.80_d5_common | gaussian | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |
| garch_a0.15_b0.80_d5_common | E1.0 | 1.00 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 10. Auto-generated anomaly list
- CAP: rkhs_planB1_portmanteau hits the tight cap in 32% of samples: AR(1) rho=+0.60 d=1 n=250 energy_q1.0
- CAP: rkhs_pw_raw hits the tight cap in 40% of samples: AR(1) rho=+0.85 d=1 n=250 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 81% of samples: AR(1) rho=+0.85 d=1 n=250 energy_q1.0
- CAP: rkhs_planB2_mfloor hits the tight cap in 40% of samples: AR(1) rho=+0.85 d=1 n=250 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 81% of samples: AR(1) rho=+0.85 d=1 n=250 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 81% of samples: AR(1) rho=+0.85 d=1 n=250 energy_q1.0
- CAP: rkhs_pw_raw hits the tight cap in 36% of samples: AR(1) rho=+0.85 d=1 n=250 gaussian
- CAP: rkhs_planB1_portmanteau hits the tight cap in 79% of samples: AR(1) rho=+0.85 d=1 n=250 gaussian
- CAP: rkhs_planB2_mfloor hits the tight cap in 37% of samples: AR(1) rho=+0.85 d=1 n=250 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 81% of samples: AR(1) rho=+0.85 d=1 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 81% of samples: AR(1) rho=+0.85 d=1 n=250 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 36% of samples: AR(1) rho=-0.50 d=1 n=250 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 36% of samples: AR(1) rho=-0.50 d=1 n=250 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 36% of samples: AR(1) rho=-0.50 d=1 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 36% of samples: AR(1) rho=-0.50 d=1 n=250 gaussian
- CAP: rkhs_pw_raw hits the tight cap in 34% of samples: AR(1) rho=+0.85 d=5 n=250 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 85% of samples: AR(1) rho=+0.85 d=5 n=250 energy_q1.0
- CAP: rkhs_planB2_mfloor hits the tight cap in 34% of samples: AR(1) rho=+0.85 d=5 n=250 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=250 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=250 energy_q1.0
- CAP: rkhs_pw_raw hits the tight cap in 91% of samples: AR(1) rho=+0.85 d=5 n=250 gaussian
- CAP: rkhs_planB1_portmanteau hits the tight cap in 86% of samples: AR(1) rho=+0.85 d=5 n=250 gaussian
- CAP: rkhs_planB2_mfloor hits the tight cap in 92% of samples: AR(1) rho=+0.85 d=5 n=250 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=250 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 87% of samples: AR(1) rho=-0.50 d=5 n=250 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 87% of samples: AR(1) rho=-0.50 d=5 n=250 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 87% of samples: AR(1) rho=-0.50 d=5 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 87% of samples: AR(1) rho=-0.50 d=5 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 40% of samples: GARCH(.20,.75) d=1 n=250 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 35% of samples: GARCH(.20,.75) d=1 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 40% of samples: GARCH(.20,.75) d=1 n=250 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 82% of samples: GARCH(.15,.80) d=5 indep-vol n=250 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 82% of samples: GARCH(.15,.80) d=5 indep-vol n=250 gaussian
- CAP: rkhs_pw_raw hits the tight cap in 33% of samples: AR(1) rho=+0.85 d=1 n=500 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 73% of samples: AR(1) rho=+0.85 d=1 n=500 energy_q1.0
- CAP: rkhs_planB2_mfloor hits the tight cap in 35% of samples: AR(1) rho=+0.85 d=1 n=500 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 71% of samples: AR(1) rho=+0.85 d=1 n=500 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 72% of samples: AR(1) rho=+0.85 d=1 n=500 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 70% of samples: AR(1) rho=+0.85 d=1 n=500 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 71% of samples: AR(1) rho=+0.85 d=1 n=500 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 72% of samples: AR(1) rho=+0.85 d=1 n=500 gaussian
- CAP: rkhs_planB1_portmanteau hits the tight cap in 74% of samples: AR(1) rho=+0.85 d=5 n=500 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=500 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=500 energy_q1.0
- CAP: rkhs_pw_raw hits the tight cap in 67% of samples: AR(1) rho=+0.85 d=5 n=500 gaussian
- CAP: rkhs_planB1_portmanteau hits the tight cap in 77% of samples: AR(1) rho=+0.85 d=5 n=500 gaussian
- CAP: rkhs_planB2_mfloor hits the tight cap in 80% of samples: AR(1) rho=+0.85 d=5 n=500 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=500 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 100% of samples: AR(1) rho=+0.85 d=5 n=500 gaussian
- CAP: ppw_coord_raw(max) hits the tight cap in 31% of samples: AR(1) rho=-0.50 d=5 n=500 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 31% of samples: AR(1) rho=-0.50 d=5 n=500 energy_q1.0
- CAP: ppw_coord_raw(max) hits the tight cap in 31% of samples: AR(1) rho=-0.50 d=5 n=500 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 31% of samples: AR(1) rho=-0.50 d=5 n=500 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 50% of samples: GARCH(.15,.80) d=1 n=500 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 37% of samples: GARCH(.15,.80) d=1 n=500 gaussian
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 50% of samples: GARCH(.15,.80) d=1 n=500 gaussian
- CAP: rkhs_planB1_portmanteau hits the tight cap in 31% of samples: GARCH(.20,.75) d=1 n=500 energy_q1.0
- CAP: ppw_steelman_x_x2(max) hits the tight cap in 57% of samples: GARCH(.20,.75) d=1 n=500 energy_q1.0
- CAP: rkhs_planB1_portmanteau hits the tight cap in 48% of samples: GARCH(.20,.75) d=1 n=500 gaussian

## 11. Files
- `checkpoints/stage_2a/summary_2a_cells.csv`, `per_dataset_fs_2a.csv`, `replicates_2a.parquet`, `manifest_stage2a.json`, `run_log.jsonl`
- `figures/stage_2a/fig1_garch_acf_vs_threshold | fig2_block_length_distributions | fig3_lrv_accuracy_and_per_dataset_fs` (.png 300 DPI + .pdf)
- `oracles/oracle_2a.csv`, `oracle_2a_acf.npz`; `reports/stage_2/stage2a_preregistration.json`, `stage2a_unit_checks.json`