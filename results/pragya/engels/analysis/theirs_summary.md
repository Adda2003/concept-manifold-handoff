Their setup, means over pre-hand-off blocks (patch_all top-1 >= 0.8 x max). EF = effect fraction of the space-token logit difference relative to whole-residual patching; EFns = no-space tokens (their code); EFok = clean-correct pairs only; top1 = argmax over class tokens = new answer.

| model | concept | acc | pre blocks | metric | pca5_replace | mean_ablate | engels | engels_code | engels_r2 | engels_k20 | circle_keep | probe_add | cplane_replace | ours_circle | ours_circle_a2 | ours_span | meandiff |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2b | days | 0.31 | 0-19 (17) | EF | 0.87 | 0.49 | 0.89 | 0.88 | 0.97 | 0.89 | 0.70 | 0.70 | 0.88 | 0.65 | 0.40 | 0.99 | 0.99 |
| 2b | days | 0.31 | 0-19 (17) | EFns | 0.86 | 0.49 | 0.87 | 0.86 | 0.95 | 0.87 | 0.67 | 0.68 | 0.87 | 0.63 | 0.39 | 0.99 | 0.99 |
| 2b | days | 0.31 | 0-19 (17) | EFok | 0.75 | 0.50 | 0.71 | 0.70 | 0.79 | 0.71 | 0.40 | 0.41 | 0.72 | 0.40 | 0.24 | 0.98 | 0.98 |
| 2b | days | 0.31 | 0-19 (17) | top1 | 0.25 | 0.14 | 0.22 | 0.23 | 0.22 | 0.20 | 0.19 | 0.19 | 0.22 | 0.20 | 0.13 | 0.29 | 0.29 |
| 2b | months | 0.42 | 0-17 (18) | EF | 0.82 | 0.49 | 0.90 | 0.88 | 0.94 | 0.90 | 0.61 | 0.62 | 0.90 | 0.61 | 0.32 | 1.00 | 1.00 |
| 2b | months | 0.42 | 0-17 (18) | EFns | 0.81 | 0.49 | 0.89 | 0.86 | 0.92 | 0.88 | 0.60 | 0.60 | 0.88 | 0.60 | 0.32 | 1.00 | 1.00 |
| 2b | months | 0.42 | 0-17 (18) | EFok | 0.78 | 0.48 | 0.87 | 0.85 | 0.90 | 0.86 | 0.54 | 0.55 | 0.86 | 0.54 | 0.29 | 1.00 | 1.00 |
| 2b | months | 0.42 | 0-17 (18) | top1 | 0.27 | 0.08 | 0.23 | 0.22 | 0.26 | 0.24 | 0.16 | 0.16 | 0.26 | 0.15 | 0.05 | 0.43 | 0.43 |
| 9b | days | 0.45 | 0-28 (15) | EF | 0.85 | 0.49 | 0.88 | 0.82 | 0.91 | 0.87 | 0.64 | 0.65 | 0.87 | 0.60 | 0.34 | 0.99 | 1.00 |
| 9b | days | 0.45 | 0-28 (15) | EFns | 0.84 | 0.49 | 0.86 | 0.82 | 0.91 | 0.86 | 0.63 | 0.64 | 0.85 | 0.59 | 0.34 | 0.99 | 1.00 |
| 9b | days | 0.45 | 0-28 (15) | EFok | 0.83 | 0.49 | 0.85 | 0.80 | 0.92 | 0.85 | 0.58 | 0.59 | 0.83 | 0.54 | 0.30 | 0.99 | 1.00 |
| 9b | days | 0.45 | 0-28 (15) | top1 | 0.39 | 0.14 | 0.33 | 0.31 | 0.38 | 0.33 | 0.25 | 0.25 | 0.29 | 0.25 | 0.08 | 0.46 | 0.47 |
| 9b | months | 0.99 | 0-28 (8) | EF | 0.68 | 0.46 | 0.83 | 0.80 | 0.87 | 0.82 | 0.38 | 0.39 | 0.81 | 0.37 | 0.20 | 1.00 | 1.00 |
| 9b | months | 0.99 | 0-28 (8) | EFns | 0.68 | 0.46 | 0.81 | 0.78 | 0.85 | 0.81 | 0.38 | 0.38 | 0.80 | 0.36 | 0.21 | 1.00 | 1.00 |
| 9b | months | 0.99 | 0-28 (8) | EFok | 0.68 | 0.46 | 0.83 | 0.80 | 0.86 | 0.82 | 0.38 | 0.39 | 0.81 | 0.37 | 0.20 | 1.00 | 1.00 |
| 9b | months | 0.99 | 0-28 (8) | top1 | 0.42 | 0.08 | 0.43 | 0.37 | 0.51 | 0.42 | 0.11 | 0.11 | 0.42 | 0.12 | 0.01 | 0.99 | 0.99 |
| llama | days | 0.51 | 0-15 (16) | EF | 0.88 | 0.52 | 0.92 | 0.93 | 0.99 | 0.92 | 0.77 | 0.79 | 0.89 | 0.72 | 0.48 | 1.00 | 1.00 |
| llama | days | 0.51 | 0-15 (16) | EFns | 0.88 | 0.52 | 0.92 | 0.93 | 0.98 | 0.91 | 0.77 | 0.78 | 0.89 | 0.71 | 0.47 | 1.00 | 1.00 |
| llama | days | 0.51 | 0-15 (16) | EFok | 0.83 | 0.52 | 0.88 | 0.89 | 0.95 | 0.86 | 0.69 | 0.70 | 0.85 | 0.63 | 0.43 | 1.00 | 1.00 |
| llama | days | 0.51 | 0-15 (16) | top1 | 0.38 | 0.14 | 0.36 | 0.42 | 0.44 | 0.39 | 0.30 | 0.31 | 0.33 | 0.27 | 0.10 | 0.51 | 0.51 |
| llama | months | 0.95 | 0-14 (8) | EF | 0.68 | 0.49 | 0.83 | 0.81 | 0.82 | 0.83 | 0.44 | 0.45 | 0.81 | 0.40 | 0.25 | 1.00 | 1.00 |
| llama | months | 0.95 | 0-14 (8) | EFns | 0.68 | 0.49 | 0.84 | 0.82 | 0.83 | 0.83 | 0.44 | 0.45 | 0.82 | 0.41 | 0.25 | 1.00 | 1.00 |
| llama | months | 0.95 | 0-14 (8) | EFok | 0.68 | 0.49 | 0.83 | 0.82 | 0.83 | 0.83 | 0.43 | 0.45 | 0.82 | 0.40 | 0.25 | 1.00 | 1.00 |
| llama | months | 0.95 | 0-14 (8) | top1 | 0.40 | 0.08 | 0.47 | 0.42 | 0.44 | 0.46 | 0.15 | 0.15 | 0.43 | 0.14 | 0.01 | 0.95 | 0.95 |

- 2b days: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: 20; probe5 R2 0.98; |code offset| / |t| 0.34
- 2b months: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: 23; probe5 R2 0.98; |code offset| / |t| 0.24
- 9b days: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: 40; probe5 R2 0.97; |code offset| / |t| 0.58
- 9b months: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: 36; probe5 R2 0.97; |code offset| / |t| 0.34
- llama days: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: None; probe5 R2 0.96; |code offset| / |t| 0.37
- llama months: engels EF >= 0.5 on 1.00 of pre blocks; first later block with engels EF < 0.5: 22; probe5 R2 0.95; |code offset| / |t| 0.33
