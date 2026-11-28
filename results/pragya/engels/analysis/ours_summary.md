Our setup: best success = mean over seeds of each seed's max over the arm's grid (r or alpha); at the best grid point: EF (their LD metric, relative to patch_all), KL(cf||steer), and meandiff's KL at the same success (matched success).


### 2b days block 4 (3 seeds; probe5 R2 0.99, top-5 EVR 0.61, probe20 R2 1.00, overlap probe plane / centroid plane 0.93)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 1.00 | patch_all | 1.00 | 0.003 | nan |
| pca5_replace | 0.77 | pca5_replace | 0.84 | 0.011 | 0.021 |
| mean_ablate | 0.14 | mean_ablate | 0.48 | 0.062 | 0.033 |
| engels_code | 0.81 | engels_code | 0.88 | 0.020 | 0.020 |
| engels@1 | 0.90 | engels@1 | 0.87 | 0.020 | 0.015 |
| engels@ | 0.95 | engels@3 | 1.11 | 0.030 | 0.013 |
| engels_k20 | 0.96 | engels_k20@2 | 1.04 | 0.021 | 0.012 |
| circle_keep | 0.79 | circle_keep@3 | 0.97 | 0.027 | 0.021 |
| probe_add | 0.42 | probe_add@1 | 0.64 | 0.025 | 0.033 |
| cplane_replace@1 | 0.85 | cplane_replace@1 | 0.87 | 0.019 | 0.018 |
| cplane_replace | 0.92 | cplane_replace@2 | 1.04 | 0.021 | 0.014 |
| ours_circle@1 | 0.46 | ours_circle@1 | 0.65 | 0.022 | 0.033 |
| ours_circle | 0.46 | ours_circle@1 | 0.65 | 0.022 | 0.033 |
| ours_span | 1.00 | ours_span@1 | 1.00 | 0.005 | 0.008 |
| meandiff@1 | 1.00 | meandiff@1 | 0.99 | 0.005 | 0.005 |
| meandiff | 1.00 | meandiff@1 | 0.99 | 0.005 | 0.005 |

### 2b days block 8 (3 seeds; probe5 R2 0.90, top-5 EVR 0.54, probe20 R2 0.99, overlap probe plane / centroid plane 0.97)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.99 | patch_all | 1.00 | 0.009 | nan |
| pca5_replace | 0.59 | pca5_replace | 0.70 | 0.025 | 0.037 |
| mean_ablate | 0.13 | mean_ablate | 0.48 | 0.067 | 0.040 |
| engels_code | 0.71 | engels_code | 0.86 | 0.032 | 0.031 |
| engels@1 | 0.72 | engels@1 | 0.87 | 0.030 | 0.031 |
| engels@ | 0.75 | engels@1.5 | 0.98 | 0.031 | 0.029 |
| engels_k20 | 0.97 | engels_k20@2 | 1.03 | 0.031 | 0.018 |
| circle_keep | 0.61 | circle_keep@3 | 0.92 | 0.034 | 0.036 |
| probe_add | 0.39 | probe_add@2 | 0.95 | 0.037 | 0.040 |
| cplane_replace@1 | 0.74 | cplane_replace@1 | 0.86 | 0.030 | 0.029 |
| cplane_replace | 0.83 | cplane_replace@2 | 1.02 | 0.033 | 0.025 |
| ours_circle@1 | 0.45 | ours_circle@1 | 0.62 | 0.030 | 0.040 |
| ours_circle | 0.45 | ours_circle@1 | 0.62 | 0.030 | 0.040 |
| ours_span | 0.99 | ours_span@1 | 0.98 | 0.012 | nan |
| meandiff@1 | 0.99 | meandiff@1 | 0.98 | 0.012 | 0.012 |
| meandiff | 0.99 | meandiff@1 | 0.98 | 0.012 | 0.012 |

### 2b days block 12 (3 seeds; probe5 R2 0.53, top-5 EVR 0.52, probe20 R2 0.99, overlap probe plane / centroid plane 0.61)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 1.00 | patch_all | 1.00 | 0.010 | nan |
| pca5_replace | 0.26 | pca5_replace | 0.45 | 0.048 | 0.042 |
| mean_ablate | 0.13 | mean_ablate | 0.48 | 0.064 | 0.042 |
| engels_code | 0.52 | engels_code | 0.80 | 0.041 | 0.039 |
| engels@1 | 0.65 | engels@1 | 0.81 | 0.038 | 0.035 |
| engels@ | 0.70 | engels@1.5 | 0.87 | 0.044 | 0.035 |
| engels_k20 | 0.95 | engels_k20@2 | 1.02 | 0.029 | 0.021 |
| circle_keep | 0.54 | circle_keep@2 | 0.73 | 0.048 | 0.039 |
| probe_add | 0.35 | probe_add@2 | 0.83 | 0.058 | 0.042 |
| cplane_replace@1 | 0.75 | cplane_replace@1 | 0.84 | 0.029 | 0.031 |
| cplane_replace | 0.86 | cplane_replace@2 | 1.00 | 0.027 | 0.025 |
| ours_circle@1 | 0.42 | ours_circle@1 | 0.60 | 0.034 | 0.042 |
| ours_circle | 0.42 | ours_circle@1 | 0.60 | 0.034 | 0.042 |
| ours_span | 0.98 | ours_span@1 | 0.97 | 0.015 | 0.016 |
| meandiff@1 | 0.99 | meandiff@1 | 0.97 | 0.014 | 0.014 |
| meandiff | 0.99 | meandiff@1 | 0.97 | 0.014 | 0.014 |

### 2b days block 16 (3 seeds; probe5 R2 0.93, top-5 EVR 0.56, probe20 R2 0.99, overlap probe plane / centroid plane 0.99)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.98 | patch_all | 1.00 | 0.023 | nan |
| pca5_replace | 0.42 | pca5_replace | 0.61 | 0.040 | 0.049 |
| mean_ablate | 0.12 | mean_ablate | 0.47 | 0.067 | 0.051 |
| engels_code | 0.63 | engels_code | 0.83 | 0.036 | 0.041 |
| engels@1 | 0.66 | engels@1 | 0.83 | 0.035 | 0.040 |
| engels@ | 0.79 | engels@3 | 1.09 | 0.037 | 0.034 |
| engels_k20 | 0.86 | engels_k20@2 | 1.03 | 0.035 | 0.031 |
| circle_keep | 0.70 | circle_keep@3 | 0.99 | 0.037 | 0.038 |
| probe_add | 0.41 | probe_add@3 | 1.04 | 0.046 | 0.050 |
| cplane_replace@1 | 0.69 | cplane_replace@1 | 0.82 | 0.035 | 0.039 |
| cplane_replace | 0.83 | cplane_replace@2 | 1.03 | 0.033 | 0.032 |
| ours_circle@1 | 0.40 | ours_circle@1 | 0.61 | 0.041 | 0.050 |
| ours_circle | 0.40 | ours_circle@1 | 0.61 | 0.041 | 0.050 |
| ours_span | 0.97 | ours_span@1 | 0.98 | 0.024 | 0.024 |
| meandiff@1 | 0.96 | meandiff@1 | 0.97 | 0.024 | 0.024 |
| meandiff | 0.98 | meandiff@1.25 | 1.16 | 0.023 | 0.023 |

### 2b days block 18 (3 seeds; probe5 R2 0.84, top-5 EVR 0.56, probe20 R2 0.99, overlap probe plane / centroid plane 0.93)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.88 | patch_all | 1.00 | 0.027 | 0.027 |
| pca5_replace | 0.22 | pca5_replace | 0.50 | 0.055 | 0.055 |
| mean_ablate | 0.05 | mean_ablate | 0.46 | 0.070 | 0.057 |
| engels_code | 0.48 | engels_code | 0.79 | 0.040 | 0.047 |
| engels@1 | 0.49 | engels@1 | 0.79 | 0.040 | 0.046 |
| engels@ | 0.58 | engels@1.5 | 0.89 | 0.037 | 0.044 |
| engels_k20 | 0.71 | engels_k20@2 | 1.04 | 0.034 | 0.038 |
| circle_keep | 0.49 | circle_keep@3 | 0.92 | 0.043 | 0.047 |
| probe_add | 0.26 | probe_add@2 | 0.93 | 0.046 | 0.054 |
| cplane_replace@1 | 0.51 | cplane_replace@1 | 0.80 | 0.038 | 0.046 |
| cplane_replace | 0.69 | cplane_replace@2 | 1.04 | 0.032 | 0.039 |
| ours_circle@1 | 0.32 | ours_circle@1 | 0.60 | 0.045 | 0.052 |
| ours_circle | 0.32 | ours_circle@1 | 0.60 | 0.045 | 0.052 |
| ours_span | 0.86 | ours_span@1 | 0.98 | 0.028 | 0.028 |
| meandiff@1 | 0.86 | meandiff@1 | 0.97 | 0.029 | 0.029 |
| meandiff | 0.92 | meandiff@1.5 | 1.32 | 0.024 | 0.024 |

### 2b months block 12 (3 seeds; probe5 R2 0.44, top-5 EVR 0.48, probe20 R2 0.98, overlap probe plane / centroid plane 0.47)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 1.00 | patch_all | 1.00 | 0.016 | nan |
| pca5_replace | 0.04 | pca5_replace | 0.15 | 0.238 | 0.093 |
| mean_ablate | 0.08 | mean_ablate | 0.50 | 0.159 | 0.093 |
| engels_code | 0.39 | engels_code | 0.69 | 0.138 | 0.090 |
| engels@1 | 0.43 | engels@1 | 0.72 | 0.130 | 0.091 |
| engels@ | 0.48 | engels@0.75 | 0.70 | 0.124 | 0.091 |
| engels_k20 | 0.76 | engels_k20@2 | 0.93 | 0.055 | 0.057 |
| circle_keep | 0.35 | circle_keep@3 | 0.62 | 0.180 | 0.093 |
| probe_add | 0.24 | probe_add@1 | 0.53 | 0.147 | 0.093 |
| cplane_replace@1 | 0.63 | cplane_replace@1 | 0.82 | 0.067 | 0.072 |
| cplane_replace | 0.75 | cplane_replace@2 | 0.92 | 0.056 | 0.058 |
| ours_circle@1 | 0.31 | ours_circle@1 | 0.53 | 0.102 | 0.091 |
| ours_circle | 0.31 | ours_circle@1 | 0.53 | 0.102 | 0.091 |
| ours_span | 1.00 | ours_span@1 | 0.97 | 0.025 | 0.024 |
| meandiff@1 | 1.00 | meandiff@1 | 0.98 | 0.024 | 0.024 |
| meandiff | 1.00 | meandiff@1 | 0.98 | 0.024 | 0.024 |

### 2b months block 18 (3 seeds; probe5 R2 0.53, top-5 EVR 0.50, probe20 R2 0.98, overlap probe plane / centroid plane 0.58)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.94 | patch_all | 1.00 | 0.046 | 0.047 |
| pca5_replace | 0.09 | pca5_replace | 0.38 | 0.177 | 0.138 |
| mean_ablate | 0.04 | mean_ablate | 0.46 | 0.181 | 0.138 |
| engels_code | 0.32 | engels_code | 0.79 | 0.100 | 0.119 |
| engels@1 | 0.36 | engels@1 | 0.78 | 0.096 | 0.115 |
| engels@ | 0.44 | engels@2 | 0.93 | 0.085 | 0.105 |
| engels_k20 | 0.48 | engels_k20@2 | 0.96 | 0.077 | 0.101 |
| circle_keep | 0.34 | circle_keep@3 | 0.79 | 0.104 | 0.117 |
| probe_add | 0.25 | probe_add@2 | 0.79 | 0.115 | 0.128 |
| cplane_replace@1 | 0.30 | cplane_replace@1 | 0.76 | 0.101 | 0.121 |
| cplane_replace | 0.45 | cplane_replace@2 | 0.93 | 0.082 | 0.105 |
| ours_circle@1 | 0.13 | ours_circle@1 | 0.47 | 0.148 | 0.136 |
| ours_circle | 0.13 | ours_circle@1 | 0.47 | 0.148 | 0.136 |
| ours_span | 0.91 | ours_span@1 | 0.98 | 0.053 | 0.053 |
| meandiff@1 | 0.91 | meandiff@1 | 0.99 | 0.052 | 0.052 |
| meandiff | 0.97 | meandiff@1.5 | 1.23 | 0.040 | 0.042 |

### 9b days block 20 (3 seeds; probe5 R2 0.43, top-5 EVR 0.53, probe20 R2 0.99, overlap probe plane / centroid plane 0.51)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 1.00 | patch_all | 1.00 | 0.013 | 0.014 |
| pca5_replace | 0.16 | pca5_replace | 0.38 | 0.024 | 0.019 |
| mean_ablate | 0.14 | mean_ablate | 0.50 | 0.023 | 0.019 |
| engels_code | 0.56 | engels_code | 0.83 | 0.018 | 0.018 |
| engels@1 | 0.66 | engels@1 | 0.86 | 0.017 | 0.017 |
| engels@ | 0.71 | engels@1.5 | 0.91 | 0.017 | 0.016 |
| engels_k20 | 0.66 | engels_k20@2 | 0.97 | 0.016 | 0.017 |
| circle_keep | 0.51 | circle_keep@3 | 0.77 | 0.020 | 0.018 |
| probe_add | 0.39 | probe_add@2 | 0.83 | 0.021 | 0.019 |
| cplane_replace@1 | 0.70 | cplane_replace@1 | 0.86 | 0.016 | 0.016 |
| cplane_replace | 0.77 | cplane_replace@2 | 0.97 | 0.015 | 0.016 |
| ours_circle@1 | 0.35 | ours_circle@1 | 0.61 | 0.020 | 0.019 |
| ours_circle | 0.35 | ours_circle@1 | 0.61 | 0.020 | 0.019 |
| ours_span | 0.97 | ours_span@1 | 0.98 | 0.014 | 0.014 |
| meandiff@1 | 0.99 | meandiff@1 | 1.00 | 0.014 | 0.014 |
| meandiff | 1.00 | meandiff@1.25 | 1.08 | 0.014 | 0.014 |

### 9b days block 31 (3 seeds; probe5 R2 0.90, top-5 EVR 0.54, probe20 R2 0.99, overlap probe plane / centroid plane 0.99)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.87 | patch_all | 1.00 | 0.016 | 0.016 |
| pca5_replace | 0.22 | pca5_replace | 0.58 | 0.022 | 0.022 |
| mean_ablate | 0.10 | mean_ablate | 0.47 | 0.026 | 0.022 |
| engels_code | 0.23 | engels_code | 0.81 | 0.021 | 0.022 |
| engels@1 | 0.45 | engels@1 | 0.83 | 0.020 | 0.020 |
| engels@ | 0.66 | engels@3 | 1.11 | 0.019 | 0.018 |
| engels_k20 | 0.54 | engels_k20@2 | 1.03 | 0.019 | 0.019 |
| circle_keep | 0.58 | circle_keep@3 | 0.95 | 0.019 | 0.018 |
| probe_add | 0.35 | probe_add@2 | 0.94 | 0.020 | 0.021 |
| cplane_replace@1 | 0.42 | cplane_replace@1 | 0.82 | 0.020 | 0.020 |
| cplane_replace | 0.60 | cplane_replace@2 | 1.03 | 0.019 | 0.018 |
| ours_circle@1 | 0.23 | ours_circle@1 | 0.58 | 0.022 | 0.022 |
| ours_circle | 0.23 | ours_circle@1 | 0.58 | 0.022 | 0.022 |
| ours_span | 0.85 | ours_span@1 | 0.98 | 0.016 | 0.016 |
| meandiff@1 | 0.86 | meandiff@1 | 0.99 | 0.016 | 0.016 |
| meandiff | 0.99 | meandiff@1.5 | 1.29 | 0.015 | 0.015 |

### llama days block 4 (3 seeds; probe5 R2 0.86, top-5 EVR 0.55, probe20 R2 0.99, overlap probe plane / centroid plane 0.97)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 1.00 | patch_all | 1.00 | 0.004 | 0.005 |
| pca5_replace | 0.46 | pca5_replace | 0.62 | 0.028 | 0.030 |
| mean_ablate | 0.14 | mean_ablate | 0.50 | 0.056 | 0.032 |
| engels_code | 0.70 | engels_code | 0.86 | 0.021 | 0.020 |
| engels@1 | 0.73 | engels@1 | 0.86 | 0.020 | 0.019 |
| engels@ | 0.74 | engels@0.75 | 0.83 | 0.021 | 0.019 |
| engels_k20 | 0.89 | engels_k20@2 | 0.90 | 0.020 | 0.012 |
| circle_keep | 0.61 | circle_keep@3 | 0.84 | 0.030 | 0.024 |
| probe_add | 0.44 | probe_add@2 | 0.87 | 0.031 | 0.031 |
| cplane_replace@1 | 0.77 | cplane_replace@1 | 0.85 | 0.021 | 0.018 |
| cplane_replace | 0.84 | cplane_replace@2 | 0.91 | 0.020 | 0.014 |
| ours_circle@1 | 0.44 | ours_circle@1 | 0.60 | 0.030 | 0.031 |
| ours_circle | 0.44 | ours_circle@1 | 0.60 | 0.030 | 0.031 |
| ours_span | 1.00 | ours_span@1 | 0.99 | 0.005 | nan |
| meandiff@1 | 1.00 | meandiff@1 | 1.00 | 0.005 | 0.005 |
| meandiff | 1.00 | meandiff@1 | 1.00 | 0.005 | 0.005 |

### llama days block 8 (3 seeds; probe5 R2 0.42, top-5 EVR 0.52, probe20 R2 0.97, overlap probe plane / centroid plane 0.50)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.99 | patch_all | 1.00 | 0.008 | 0.010 |
| pca5_replace | 0.20 | pca5_replace | 0.36 | 0.056 | 0.036 |
| mean_ablate | 0.14 | mean_ablate | 0.50 | 0.059 | 0.036 |
| engels_code | 0.63 | engels_code | 0.80 | 0.045 | 0.027 |
| engels@1 | 0.63 | engels@1 | 0.81 | 0.044 | 0.028 |
| engels@ | 0.66 | engels@1 | 0.81 | 0.044 | 0.028 |
| engels_k20 | 0.78 | engels_k20@2 | 0.89 | 0.026 | 0.021 |
| circle_keep | 0.52 | circle_keep@2 | 0.66 | 0.062 | 0.034 |
| probe_add | 0.38 | probe_add@1 | 0.61 | 0.056 | 0.036 |
| cplane_replace@1 | 0.73 | cplane_replace@1 | 0.84 | 0.026 | 0.023 |
| cplane_replace | 0.82 | cplane_replace@2 | 0.91 | 0.023 | 0.020 |
| ours_circle@1 | 0.40 | ours_circle@1 | 0.58 | 0.036 | 0.035 |
| ours_circle | 0.40 | ours_circle@1 | 0.58 | 0.036 | 0.035 |
| ours_span | 0.98 | ours_span@1 | 0.97 | 0.011 | 0.012 |
| meandiff@1 | 0.99 | meandiff@1 | 1.00 | 0.010 | 0.010 |
| meandiff | 0.99 | meandiff@1 | 1.00 | 0.010 | 0.010 |

### llama days block 12 (3 seeds; probe5 R2 0.42, top-5 EVR 0.51, probe20 R2 0.98, overlap probe plane / centroid plane 0.49)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.99 | patch_all | 1.00 | 0.011 | nan |
| pca5_replace | 0.17 | pca5_replace | 0.31 | 0.060 | 0.035 |
| mean_ablate | 0.14 | mean_ablate | 0.50 | 0.056 | 0.035 |
| engels_code | 0.52 | engels_code | 0.70 | 0.045 | 0.030 |
| engels@1 | 0.51 | engels@1 | 0.71 | 0.044 | 0.030 |
| engels@ | 0.56 | engels@0.5 | 0.68 | 0.041 | 0.032 |
| engels_k20 | 0.87 | engels_k20@2 | 0.89 | 0.024 | 0.019 |
| circle_keep | 0.41 | circle_keep@1.5 | 0.58 | 0.053 | 0.034 |
| probe_add | 0.34 | probe_add@1 | 0.59 | 0.053 | 0.035 |
| cplane_replace@1 | 0.75 | cplane_replace@1 | 0.84 | 0.025 | 0.023 |
| cplane_replace | 0.83 | cplane_replace@2 | 0.91 | 0.023 | 0.021 |
| ours_circle@1 | 0.40 | ours_circle@1 | 0.58 | 0.036 | 0.035 |
| ours_circle | 0.40 | ours_circle@1 | 0.58 | 0.036 | 0.035 |
| ours_span | 0.98 | ours_span@1 | 0.97 | 0.014 | 0.013 |
| meandiff@1 | 0.98 | meandiff@1 | 0.99 | 0.013 | 0.013 |
| meandiff | 0.98 | meandiff@1 | 0.99 | 0.013 | 0.013 |

### llama days block 16 (3 seeds; probe5 R2 0.88, top-5 EVR 0.51, probe20 R2 0.99, overlap probe plane / centroid plane 0.99)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.95 | patch_all | 1.00 | 0.016 | nan |
| pca5_replace | 0.38 | pca5_replace | 0.55 | 0.039 | 0.039 |
| mean_ablate | 0.13 | mean_ablate | 0.49 | 0.057 | 0.040 |
| engels_code | 0.52 | engels_code | 0.81 | 0.031 | 0.035 |
| engels@1 | 0.58 | engels@1 | 0.82 | 0.029 | 0.032 |
| engels@ | 0.65 | engels@1.5 | 0.89 | 0.027 | 0.030 |
| engels_k20 | 0.76 | engels_k20@2 | 0.92 | 0.026 | 0.026 |
| circle_keep | 0.59 | circle_keep@3 | 0.83 | 0.028 | 0.032 |
| probe_add | 0.41 | probe_add@2 | 0.86 | 0.033 | 0.038 |
| cplane_replace@1 | 0.66 | cplane_replace@1 | 0.81 | 0.029 | 0.029 |
| cplane_replace | 0.77 | cplane_replace@2 | 0.91 | 0.025 | 0.025 |
| ours_circle@1 | 0.38 | ours_circle@1 | 0.56 | 0.039 | 0.039 |
| ours_circle | 0.38 | ours_circle@1 | 0.56 | 0.039 | 0.039 |
| ours_span | 0.94 | ours_span@1 | 0.98 | 0.017 | 0.017 |
| meandiff@1 | 0.94 | meandiff@1 | 1.00 | 0.017 | 0.017 |
| meandiff | 0.95 | meandiff@1.25 | 1.08 | 0.016 | 0.016 |

### llama days block 20 (3 seeds; probe5 R2 0.97, top-5 EVR 0.56, probe20 R2 0.99, overlap probe plane / centroid plane 0.99)

| arm | best success | at | EF | KL | meandiff KL @ same success |
|---|---|---|---|---|---|
| patch_all | 0.82 | patch_all | 1.00 | 0.025 | 0.024 |
| pca5_replace | 0.25 | pca5_replace | 0.62 | 0.043 | 0.047 |
| mean_ablate | 0.08 | mean_ablate | 0.50 | 0.062 | 0.049 |
| engels_code | 0.47 | engels_code | 0.84 | 0.037 | 0.037 |
| engels@1 | 0.47 | engels@1 | 0.84 | 0.037 | 0.037 |
| engels@ | 0.53 | engels@1.5 | 0.92 | 0.034 | 0.034 |
| engels_k20 | 0.55 | engels_k20@2 | 0.94 | 0.034 | 0.034 |
| circle_keep | 0.49 | circle_keep@3 | 0.85 | 0.034 | 0.036 |
| probe_add | 0.37 | probe_add@2 | 0.90 | 0.035 | 0.041 |
| cplane_replace@1 | 0.47 | cplane_replace@1 | 0.84 | 0.037 | 0.037 |
| cplane_replace | 0.55 | cplane_replace@2 | 0.94 | 0.033 | 0.034 |
| ours_circle@1 | 0.24 | ours_circle@1 | 0.63 | 0.043 | 0.047 |
| ours_circle | 0.24 | ours_circle@1 | 0.63 | 0.043 | 0.047 |
| ours_span | 0.82 | ours_span@1.25 | 1.06 | 0.026 | 0.024 |
| meandiff@1 | 0.80 | meandiff@1 | 1.01 | 0.025 | 0.025 |
| meandiff | 0.86 | meandiff@1.5 | 1.15 | 0.023 | 0.023 |
