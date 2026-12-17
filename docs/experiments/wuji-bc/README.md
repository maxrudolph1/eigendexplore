# Wuji BC evaluation by demonstration count

Diffusion completed more poses at 1 budgets, Gaussian at 6, with 0 ties.

The vanilla Wuji PPO teacher completed 98,773 poses across 3,072 full episodes (32.153 per episode). Diffusion BC completed the most poses at 10,000,000 training pairs (89,986 total, 29.292 per episode). Gaussian BC completed the most poses at 10,000,000 training pairs (94,801 total, 30.860 per episode). 0 of the 14 BC policies exceeded the teacher total.

![Completed poses, return and action error across all seven Wuji data budgets](comparison.png)

Each total counts all poses completed across 3,072 episodes on seeds 303, 404 and 505. Both gaps are student minus teacher in completed poses. MAE measures normalized action error on held-out demonstrations.

| Pairs | Diffusion total | Gaussian total | Diffusion gap | Gaussian gap | Diffusion return | Gaussian return | Diffusion poses/episode | Gaussian poses/episode | Diffusion MAE | Gaussian MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25,000 | 159 | 262 | -98,614 | -98,511 | 84.60 | 99.39 | 0.052 | 0.085 | 0.2104 | 0.2013 |
| 50,000 | 622 | 970 | -98,151 | -97,803 | 171.93 | 223.05 | 0.202 | 0.316 | 0.1555 | 0.1470 |
| 100,000 | 5,141 | 5,900 | -93,632 | -92,873 | 713.02 | 811.29 | 1.674 | 1.921 | 0.1246 | 0.1194 |
| 500,000 | 56,670 | 55,839 | -42,103 | -42,934 | 5728.98 | 5640.76 | 18.447 | 18.177 | 0.0738 | 0.0744 |
| 1,000,000 | 77,928 | 82,907 | -20,845 | -15,866 | 7755.14 | 8244.07 | 25.367 | 26.988 | 0.0615 | 0.0600 |
| 5,000,000 | 85,422 | 88,688 | -13,351 | -10,085 | 8471.10 | 8778.40 | 27.807 | 28.870 | 0.0536 | 0.0494 |
| 10,000,000 | 89,986 | 94,801 | -8,787 | -3,972 | 8887.68 | 9344.59 | 29.292 | 30.860 | 0.0546 | 0.0501 |

Each policy trained once with seed 101. The three evaluation seeds measure simulator variation only. The nested training sets share demonstrations, and smaller sets receive more passes at the same update budget.

[Protocol and reproduction](../../wuji-bc-data.md) · [Summary CSV](comparison.csv) · [Student seeds](per-seed.csv) · [Teacher seeds and total](teacher.csv) · [Sample counts](subsets.json) · [Collection audit](audit.json)
