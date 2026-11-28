| model | concept | filler | distance | clean acc | n items | hand-off L | concept<0.5 at L | n blocks |
|---|---|---|---|---|---|---|---|---|
| gemma-2-2b | days | 0 | 5 | 0.76 | 87 | 20 | 20 | 26 |
| gemma-2-2b | days | 7 | 12 | 0.88 | 100 | 20 | 20 | 26 |
| gemma-2-2b | days | 15 | 20 | 0.83 | 93 | 20 | 20 | 26 |
| gemma-2-2b | days | 33 | 38 | 0.98 | 120 | 20 | 20 | 26 |
| gemma-2-2b | days | 62 | 67 | 0.98 | 120 | 20 | 20 | 26 |
| gemma-2-2b | months | 0 | 5 | 0.97 | 204 | 20 | 20 | 26 |
| gemma-2-2b | months | 7 | 12 | 1.00 | 216 | 20 | 20 | 26 |
| gemma-2-2b | months | 15 | 20 | 0.97 | 204 | 20 | 20 | 26 |
| gemma-2-2b | months | 33 | 38 | 0.99 | 210 | 20 | 20 | 26 |
| gemma-2-2b | months | 62 | 67 | 0.82 | 154 | 20 | 20 | 26 |
| gemma-2-9b | days | 0 | 10 | 1.00 | 126 | 37 | 37 | 42 |
| gemma-2-9b | days | 7 | 17 | 1.00 | 126 | 37 | 37 | 42 |
| gemma-2-9b | days | 15 | 25 | 1.00 | 126 | 37 | 37 | 42 |
| gemma-2-9b | days | 33 | 43 | 1.00 | 126 | 37 | 37 | 42 |
| gemma-2-9b | days | 62 | 72 | 1.00 | 126 | 34 | 34 | 42 |
| gemma-2-9b | months | 0 | 5 | 0.99 | 210 | 36 | 36 | 42 |
| gemma-2-9b | months | 7 | 12 | 0.82 | 161 | 36 | 36 | 42 |
| gemma-2-9b | months | 15 | 20 | 0.82 | 160 | 36 | 34 | 42 |
| gemma-2-9b | months | 33 | 38 | 0.82 | 159 | 36 | 35 | 42 |
| gemma-2-9b | months | 62 | 67 | 0.88 | 170 | 36 | 36 | 42 |
| llama-3.1-8b | days | 0 | 5 | 0.95 | 115 | 22 | 22 | 32 |
| llama-3.1-8b | days | 7 | 12 | 1.00 | 126 | 21 | 21 | 32 |
| llama-3.1-8b | days | 15 | 20 | 0.98 | 120 | 21 | 21 | 32 |
| llama-3.1-8b | days | 33 | 38 | 1.00 | 126 | 21 | 21 | 32 |
| llama-3.1-8b | days | 62 | 67 | 1.00 | 126 | 22 | 22 | 32 |
| llama-3.1-8b | months | 0 | 5 | 1.00 | 216 | 22 | 21 | 32 |
| llama-3.1-8b | months | 7 | 12 | 1.00 | 216 | 21 | 21 | 32 |
| llama-3.1-8b | months | 15 | 20 | 1.00 | 216 | 21 | 21 | 32 |
| llama-3.1-8b | months | 33 | 38 | 1.00 | 216 | 22 | 21 | 32 |
| llama-3.1-8b | months | 62 | 67 | 0.99 | 210 | 22 | 22 | 32 |

Verdict per model x concept (shift of the hand-off layer across bins; pre-registered rule in notes):
('gemma-2-2b', 'days') hand-off [20, 20, 20, 20, 20] drop [20, 20, 20, 20, 20] distances [5, 12, 20, 38, 67] range 0 monotone -> model property
('gemma-2-2b', 'months') hand-off [20, 20, 20, 20, 20] drop [20, 20, 20, 20, 20] distances [5, 12, 20, 38, 67] range 0 monotone -> model property
('gemma-2-9b', 'days') hand-off [37, 37, 37, 37, 34] drop [37, 37, 37, 37, 34] distances [10, 17, 25, 43, 72] range 3 monotone -> partly
('gemma-2-9b', 'months') hand-off [36, 36, 36, 36, 36] drop [36, 36, 34, 35, 36] distances [5, 12, 20, 38, 67] range 0 monotone -> model property
('llama-3.1-8b', 'days') hand-off [22, 21, 21, 21, 22] drop [22, 21, 21, 21, 22] distances [5, 12, 20, 38, 67] range 1 non-monotone -> model property
('llama-3.1-8b', 'months') hand-off [22, 21, 21, 22, 22] drop [21, 21, 21, 21, 22] distances [5, 12, 20, 38, 67] range 1 non-monotone -> model property

meandiff alpha 2, 2b_days.json bin 0 (distance 5): L: concept / last
  17: 0.99 / 0.01; 18: 0.92 / 0.26; 19: 0.91 / 0.39; 20: 0.02 / 0.99; 21: 0.02 / 0.99; 22: 0.00 / 1.00; 23: 0.00 / 0.99

meandiff alpha 2, 2b_days.json bin 60 (distance 67): L: concept / last
  17: 0.97 / 0.01; 18: 0.97 / 0.07; 19: 0.96 / 0.16; 20: 0.21 / 1.00; 21: 0.24 / 1.00; 22: 0.04 / 1.00; 23: 0.00 / 1.00

meandiff alpha 2, 2b_months.json bin 0 (distance 5): L: concept / last
  17: 0.98 / 0.00; 18: 0.95 / 0.32; 19: 0.94 / 0.56; 20: 0.49 / 1.00; 21: 0.50 / 1.00; 22: 0.00 / 1.00; 23: 0.00 / 1.00

meandiff alpha 2, 2b_months.json bin 60 (distance 67): L: concept / last
  17: 0.97 / 0.01; 18: 0.95 / 0.36; 19: 0.95 / 0.68; 20: 0.23 / 1.00; 21: 0.23 / 1.00; 22: 0.00 / 0.99; 23: 0.00 / 0.99

meandiff alpha 2, 9b_days.json bin 0 (distance 10): L: concept / last
  34: 1.00 / 0.27; 35: 0.98 / 0.39; 36: 0.98 / 0.49; 37: 0.01 / 1.00; 38: 0.02 / 1.00; 39: 0.02 / 1.00; 40: 0.00 / 1.00

meandiff alpha 2, 9b_days.json bin 60 (distance 72): L: concept / last
  31: 1.00 / 0.27; 32: 0.98 / 0.86; 33: 0.98 / 0.91; 34: 0.98 / 0.98; 35: 0.96 / 0.98; 36: 0.97 / 0.98; 37: 0.00 / 1.00

meandiff alpha 2, 9b_months.json bin 0 (distance 5): L: concept / last
  33: 0.95 / 0.28; 34: 0.97 / 0.32; 35: 0.98 / 0.36; 36: 0.12 / 0.99; 37: 0.02 / 1.00; 38: 0.04 / 1.00; 39: 0.04 / 1.00

meandiff alpha 2, 9b_months.json bin 60 (distance 67): L: concept / last
  33: 0.82 / 0.39; 34: 0.84 / 0.45; 35: 0.91 / 0.54; 36: 0.14 / 0.98; 37: 0.00 / 1.00; 38: 0.01 / 0.99; 39: 0.01 / 0.99

meandiff alpha 2, ll_days.json bin 0 (distance 5): L: concept / last
  19: 0.85 / 0.35; 20: 0.77 / 0.37; 21: 0.61 / 0.63; 22: 0.31 / 0.85; 23: 0.37 / 0.89; 24: 0.39 / 0.90; 25: 0.17 / 0.99

meandiff alpha 2, ll_days.json bin 60 (distance 67): L: concept / last
  19: 0.88 / 0.31; 20: 0.76 / 0.40; 21: 0.62 / 0.81; 22: 0.26 / 1.00; 23: 0.40 / 1.00; 24: 0.38 / 1.00; 25: 0.13 / 1.00

meandiff alpha 2, ll_months.json bin 0 (distance 5): L: concept / last
  19: 1.00 / 0.01; 20: 1.00 / 0.01; 21: 0.59 / 0.86; 22: 0.20 / 1.00; 23: 0.13 / 1.00; 24: 0.17 / 1.00; 25: 0.12 / 1.00

meandiff alpha 2, ll_months.json bin 60 (distance 67): L: concept / last
  19: 0.99 / 0.17; 20: 0.99 / 0.20; 21: 0.81 / 0.89; 22: 0.09 / 1.00; 23: 0.02 / 1.00; 24: 0.00 / 1.00; 25: 0.00 / 1.00
