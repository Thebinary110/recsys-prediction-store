# Trained model artifacts

Every saved model file is in [`models/`](models/), one folder per run (`runs/<run>/...` on the training machine = `models/<run>/...` here). This list gives each file with its size and MD5 checksum.

- **Saved:** LightGBM models (`model.txt`, one per run) and the ExcelFormer network of the cross-row blend (`runs/xf1f/model_full.pt`).
- **Not saved:** XGBoost, HistGBM, MLP, AutoGluon and re-ranker models. Their scripts wrote fold predictions (`runs/<run>/val_pred.npy`) and test predictions (`runs/<run>/test_pred.npy`, `subs/*.csv`) only. These members are reproduced by refitting with the scripts in `code/`; seeds and round counts are in each run's `log.txt`.
- Competition data is not in this repository. The only prediction file is `eb3.csv` (see the README).

| File | Size (MB) | MD5 |
|---|---|---|
| `runs/A_lgb3_s1/model.txt` | 1.56 | `403c7e94bdbd1498316c136c71f72155` |
| `runs/A_lgb3_s2/model.txt` | 1.75 | `07005909da40940aea8c69cbb914129d` |
| `runs/d75_lgb3/model.txt` | 3.58 | `04810c16ab5084cea0bd40e75eed0d62` |
| `runs/d75_lgb3_s1/model.txt` | 4.83 | `b40fbb288fe76144919d25a839ac4fac` |
| `runs/d75_lgb3_s2/model.txt` | 4.11 | `e6f5dfba8cdc00e0c36b396b455fb69a` |
| `runs/d_lgb/model.txt` | 23.26 | `9fa74e4e97437a0af350c9bdacfca963` |
| `runs/diag_crossrow/model.txt` | 2.88 | `9ca1a1f8f4c2f100d1919b265c35cfbd` |
| `runs/fc_lgb3_27/model.txt` | 3.27 | `4f493ba3fa8b10f26bfb089762729a40` |
| `runs/fc_lgb3_28/model.txt` | 3.58 | `1db23340c5afa54557b313248dad1c80` |
| `runs/fclgb_s1_27/model.txt` | 3.05 | `22469dd95879162671fd21920cfa0331` |
| `runs/fclgb_s1_28/model.txt` | 4.83 | `529aecb0863f023f3aaeb8571a59eb02` |
| `runs/fclgb_s2_27/model.txt` | 3.32 | `2e2a6f469382d8e50c7c79c7b011252c` |
| `runs/fclgb_s2_28/model.txt` | 4.11 | `304f95806eb4d611a659fa2d430c18da` |
| `runs/g_dlgb3_s0/model.txt` | 2.63 | `b31ccece4f53c68820bdaf2c998f0c43` |
| `runs/g_dlgb3_s1/model.txt` | 2.57 | `8969476e395e3991c3be7db0ac468dd3` |
| `runs/g_dlgb3_s2/model.txt` | 2.90 | `89d0d418a4580238968c5d7e0a6d50c9` |
| `runs/g_lgb3_s0/model.txt` | 1.45 | `3f1a16c40a42044d455b3abe85803a0d` |
| `runs/g_lgb3_s1/model.txt` | 1.03 | `5e60a283a4ce2ec300f4f395e4daf893` |
| `runs/g_lgb3_s2/model.txt` | 1.26 | `9f2adb4d7b4d7ada2a8a5dfb5d3c0da9` |
| `runs/lgb0/model.txt` | 2.78 | `0e476fad19604c04c9a7ee1ccf0bdaee` |
| `runs/lgb1/model.txt` | 3.85 | `cc232f04113ef0e4b78adbc466d1ec8d` |
| `runs/lgb1f/model.txt` | 3.85 | `327371586df678ba1dcf5f12954dad5a` |
| `runs/lgb2/model.txt` | 4.87 | `d91bd7351ec5581dd81aaf3974aec0ed` |
| `runs/lgb3/model.txt` | 2.68 | `9bc51218b3838e74208032de48332392` |
| `runs/lgb3_27/model.txt` | 0.88 | `0f9132f0f675e9bed0c5f60aa538bc16` |
| `runs/lgb3_s1_27/model.txt` | 1.03 | `78eb14dca30db47c65a0a133c0c59289` |
| `runs/lgb3_s1_28/model.txt` | 1.56 | `403c7e94bdbd1498316c136c71f72155` |
| `runs/lgb3_s2_27/model.txt` | 1.26 | `7867b742e9dbec35e7d46afb9d26a02e` |
| `runs/lgb3_s2_28/model.txt` | 1.75 | `07005909da40940aea8c69cbb914129d` |
| `runs/xr4/model.txt` | 9.08 | `3fab720794bf838cbd048d772cda20fb` |
| `runs/xf1f/model_full.pt` | 0.71 | `cde05301eb455aeb171af32e6554768e` |
