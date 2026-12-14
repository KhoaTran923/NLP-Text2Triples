**val_hard_eval, greedy** (mean ± sample std over runs; Δ against Pre-LN)

| Variant | Runs | P | R | F1 | Macro F1 | Exact-set | Unparseable | R triples not in train | ΔF1 per run | Mean ΔF1 | p (paired t) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pre-LN | 3 | 0.1091 ± 0.0056 | 0.0812 ± 0.0023 | 0.0930 ± 0.0017 | 0.0744 ± 0.0038 | 0.0020 ± 0.0004 | 0.0511 ± 0.0416 | 0.0024 ± 0.0005 | - | - | - |
| Pre-LN + EntitySwap | 1 | 0.0947 | 0.0795 | 0.0864 | 0.0722 | 0.0057 | 0.1353 | 0.0070 | - | - | - |
| Pre-LN + copy | 1 | 0.1149 | 0.0796 | 0.0941 | 0.0717 | 0.0020 | 0.1170 | 0.0029 | - | - | - |
| Pre-LN + copy + EntitySwap | 3 | 0.1696 ± 0.0126 | 0.1679 ± 0.0168 | 0.1687 ± 0.0146 | 0.1705 ± 0.0152 | 0.0602 ± 0.0072 | 0.0161 ± 0.0075 | 0.0982 ± 0.0164 | +0.0772 / +0.0880 / +0.0619 | +0.0757 | 0.010 |

**Training** (mean ± sample std over runs)

| Variant | Parameters | Best epoch | Epochs run | Train time per run (min) | Train s/epoch per run | Peak VRAM (MB) | Best F1 on the selection set (greedy) |
|---|---|---|---|---|---|---|---|
| Pre-LN | 48,244,544 | 11.7 ± 5.5 | 21.7 ± 5.5 | 5.0 / 5.0 / 7.4 | 13.5 / 14.2 / 13.9 | 4746 ± 2 | 0.1030 ± 0.0017 |
| Pre-LN + EntitySwap | 48,244,544 | 13.0 | 23.0 | 9.3 | 20.6 | 4746 | 0.0966 |
| Pre-LN + copy | 48,771,393 | 12.0 | 22.0 | 6.9 | 15.2 | 4898 | 0.1064 |
| Pre-LN + copy + EntitySwap | 48,771,393 | 49.7 ± 13.6 | 54.7 ± 9.2 | 24.4 / 24.7 / 18.5 | 22.3 / 22.4 / 22.2 | 4895 ± 3 | 0.1732 ± 0.0151 |
