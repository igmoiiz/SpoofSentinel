# Results summary

| Exp | Model | Front-end | Train frac | Dev EER % | Eval EER % | ITW EER % | Gap eval pp | Gap ITW pp | Dev loss | Best ep | Min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E01 | simple_cnn | logspec | 1.0 | 0.16 | 7.65 | 22.46 | 7.49 | 22.31 | 0.0120 | 18 | 38.8 |
| E02 | simple_cnn | mel | 1.0 | 0.85 | 5.16 | 42.48 | 4.31 | 41.64 | 0.0170 | 11 | 11.1 |
| E03 | simple_cnn | lfcc | 1.0 | 3.02 | 8.31 | 38.55 | 5.29 | 35.53 | 0.2189 | 10 | 9.0 |
| E05 | lcnn | logspec | 1.0 | 0.04 | 9.91 | 54.97 | 9.87 | 54.93 | 0.0032 | 7 | 58.8 |
| E06 | simple_cnn | logspec | 1.0 | 1.05 | 19.50 | 30.19 | 18.46 | 29.14 | 0.0533 | 23 | 35.9 |
| E07a | simple_cnn | logspec | 1.0 | 0.20 | 7.41 | 26.24 | 7.22 | 26.04 | 0.0114 | 18 | 42.8 |
| E07b | simple_cnn | logspec | 1.0 | 0.20 | 7.97 | 20.53 | 7.77 | 20.33 | 0.0116 | 18 | 32.0 |
| E08a | simple_cnn | logspec | 1.0 | 0.16 | 7.68 | 22.43 | 7.53 | 22.27 | 0.0122 | 18 | 33.2 |
| E08b | simple_cnn | logspec | 1.0 | 0.16 | 7.67 | 22.39 | 7.51 | 22.23 | 0.0121 | 18 | 33.5 |
| E09a | simple_cnn | logspec | 1.0 | 0.20 | 22.66 | 12.84 | 22.47 | 12.65 | 0.0101 | 20 | 38.3 |
| E09b | simple_cnn | logspec | 1.0 | 2.92 | 26.60 | 24.95 | 23.68 | 22.03 | eval-only | eval-only | eval-only |
| E10_lr1e-3 | resnet18 | logspec | 0.5 | 0.04 | 12.10 | 48.76 | 12.06 | 48.72 | 0.0009 | 12 | 36.7 |
| E10_lr1e-4 | resnet18 | logspec | 0.5 | 0.04 | 10.15 | 38.70 | 10.11 | 38.66 | 0.0008 | 6 | 25.0 |
| E10_lr3e-4 | resnet18 | logspec | 0.5 | 0.04 | 16.59 | 49.89 | 16.55 | 49.86 | 0.0011 | 12 | 37.0 |
| E10_lr3e-5 | resnet18 | logspec | 0.5 | 0.08 | 13.11 | 42.04 | 13.03 | 41.96 | 0.0086 | 19 | 50.3 |
| E11_sgd | resnet18 | logspec | 0.5 | 0.16 | 15.86 | 21.80 | 15.71 | 21.64 | 0.0054 | 10 | 34.7 |
| E12_bs16 | resnet18 | logspec | 0.5 | 0.08 | 10.10 | 46.59 | 10.02 | 46.51 | 0.0014 | 9 | 33.5 |
| E12_bs64 | resnet18 | logspec | 0.5 | 0.06 | 11.81 | 37.66 | 11.76 | 37.60 | 0.0023 | 8 | 30.1 |
| E13 | resnet18 | logspec | 1.0 | 0.01 | 10.09 | 53.09 | 10.08 | 53.08 | 0.0003 | 14 | 68.6 |
| E14 | rawnet_lite | raw | 1.0 | 0.63 | 8.24 | 44.84 | 7.61 | 44.22 | 0.0197 | 12 | 68.0 |
| E17 | resnet18 | logspec | 1.0 | 0.01 | 8.99 | 57.47 | 8.97 | 57.46 | 0.0011 | 10 | 53.6 |
| E18 | resnet18 | logspec | 1.0 | 0.04 | 5.70 | 43.67 | 5.66 | 43.63 | 0.0012 | 19 | 84.8 |
| E19 | resnet18 | logspec | 1.0 | 0.19 | 9.18 | 43.62 | 8.99 | 43.43 | 0.0085 | 6 | 39.8 |
| E20 | ssl_head | none | 1.0 | 0.56 | 1.61 | 22.45 | 1.06 | 21.89 | 0.0111 | 26 | 3.8 |
| FINAL_s1 | resnet18 | logspec | 1.0 | 0.08 | 12.00 | 43.27 | 11.92 | 43.19 | 0.0009 | 7 | 44.3 |
| FINAL_s7 | resnet18 | logspec | 1.0 | 0.00 | 14.80 | 45.19 | 14.80 | 45.19 | 0.0001 | 16 | 71.0 |

EER at the run's own EER threshold; gaps = split EER − dev EER. Eval-only rows re-score a trained checkpoint with an override (no training of their own).
