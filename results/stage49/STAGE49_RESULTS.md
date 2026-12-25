# Stage 49 results (auto-generated; prespecified in STAGE49_PROTOCOL.md)

P3-best on Burgers = P3 variant F1 (inverse roots recomputed every step), damping 0.3, other settings at the 47A base.

## Replay of the archived 47A lr = 1e-2 tuning runs (reproducibility check)

|   seed |   archived |   replay | status   | device   |   rel_diff | verdict   |
|-------:|-----------:|---------:|:---------|:---------|-----------:|:----------|
|    600 |  0.126874  | 0.138391 | OK       | Tesla T4 |  0.0907776 | DIFFERENT |
|    601 |  0.0482961 | 0.524525 | OK       | Tesla T4 |  9.86059   | DIFFERENT |
|    602 |  0.284307  | 0.317522 | OK       | Tesla T4 |  0.11683   | DIFFERENT |


## Tuning (seeds 600-602), Stage 40 rule: max #finite, then min median log10 error, then smaller lr

|     lr |   n |   finite |   median_rel_l2 |   median_log10 |   max_rel_l2 | source      |
|-------:|----:|---------:|----------------:|---------------:|-------------:|:------------|
| 0.0003 |   3 |        3 |          0.3717 |        -0.4298 |       0.4121 | 47A archive |
| 0.001  |   3 |        3 |          0.3372 |        -0.4722 |       0.3654 | 47A archive |
| 0.003  |   3 |        3 |          0.2907 |        -0.5366 |       0.2922 | 47A archive |
| 0.01   |   3 |        3 |          0.1269 |        -0.8966 |       0.2843 | 47A archive |
| 0.02   |   3 |        3 |          0.1173 |        -0.9305 |       0.3649 | Stage 49    |
| 0.03   |   3 |        3 |          0.4486 |        -0.3481 |       0.4607 | Stage 49    |
| 0.05   |   3 |        3 |          0.195  |        -0.7099 |       0.2979 | Stage 49    |
| 0.1    |   3 |        3 |          0.4484 |        -0.3484 |       0.5147 | Stage 49    |


Failed / non-finite tuning runs:

none


**Selected lr: 0.02** (higher than 47A: confirmation on seeds 610-619)


## Confirmation (seeds 610-619): P3:F1 at lr 0.02

runs 10, finite 10, median rel-L2 0.252; failures: none

| comparison                                   |   median_first |   median_second |   n |   wins |   geo_ratio |        p |   p_holm | verdict     |
|:---------------------------------------------|---------------:|----------------:|----:|-------:|------------:|---------:|---------:|:------------|
| P3:F1@new lr vs Adam (archived 47A)          |         0.2506 |         0.2395  |  10 |      4 |      0.8384 | 0.9219   | 0.9219   | n.s.        |
| P3:F1@new lr vs standard SOAP (archived 47A) |         0.2506 |         0.01666 |  10 |      0 |     13.56   | 0.001953 | 0.003906 | first worse |


**D2: not significantly different from Adam.**  **E1: still significantly worse than standard SOAP.**

Descriptive (not in Holm): new lr vs archived 47A P3:F1 at 1e-2, n=10, wins 3, geo ratio 1.09, p 0.625
