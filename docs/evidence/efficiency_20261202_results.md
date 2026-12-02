# KL720 microscopy performance and host resource measurements

Frozen schedule `d43a70678f1a4b2b51da17062133d9c78011619b0aa5f02cd43403e82b0e5f20`. Public block table SHA256 `e5dfc9dfc299a4ccf98daff699d9a3a8b2ef9b4d7933c541cd6b7fa232114e68`. Energy was unmeasured.

## Paired primary outcomes

Each technical block contributes one CPU–KL720 pair. Ratios divide KL720 by CPU. Differences subtract CPU from KL720. Intervals use exact sign-based order statistics when a finite interval achieves at least 95% coverage. Small groups show their observed range. Sign counts give positive, tied and negative paired differences.

| Route | Boundary | Size | Outcome | Pairs | CPU median | KL720 median | Median ratio | Ratio interval | Median difference | Difference interval | Signs +/=/- |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DNAi | fresh | 1 | valid/s | 8/8 | 0.04865 | 0.04243 | 0.8761 | 0.8356 to 0.911 (99.22%) | -0.006032 | -0.008155 to -0.003834 (99.22%) | 0/0/8 |
| DNAi | fresh | 1 | core-s/valid | 8/8 | 34.65 | 22.34 | 0.6406 | 0.582 to 0.6696 (99.22%) | -12.54 | -16.61 to -11.11 (99.22%) | 0/0/8 |
| DNAi | resident | 2 | valid/s | 8/8 | 0.1153 | 0.0887 | 0.7733 | 0.7455 to 0.7933 (99.22%) | -0.026 | -0.02998 to -0.02288 (99.22%) | 0/0/8 |
| DNAi | resident | 2 | core-s/valid | 8/8 | 22.35 | 12.91 | 0.5667 | 0.5225 to 0.5885 (99.22%) | -9.672 | -12.27 to -9.141 (99.22%) | 0/0/8 |
| NASA R1 | fresh | 1 | valid/s | 8/8 | 1.723 | 0.3942 | 0.2323 | 0.2187 to 0.5328 (99.22%) | -1.319 | -1.375 to -0.3294 (99.22%) | 0/0/8 |
| NASA R1 | fresh | 1 | core-s/valid | 8/8 | 0.5156 | 0.9766 | 1.87 | 1.556 to 2.125 (99.22%) | 0.4531 | 0.3125 to 0.5625 (99.22%) | 8/0/0 |
| NASA R1 | resident | 8 | valid/s | 8/8 | 24.67 | 12.63 | 0.5424 | 0.3799 to 1.18 (99.22%) | -11.6 | -16.4 to 2.171 (99.22%) | 1/0/7 |
| NASA R1 | resident | 8 | core-s/valid | 8/8 | 0.05664 | 0.05078 | 0.8877 | 0.7241 to 1 (99.22%) | -0.006836 | -0.01562 to 0 (99.22%) | 0/1/7 |
| NASA ResNet18 | fresh | 1 | valid/s | 8/8 | 1.173 | 0.29 | 0.2415 | 0.2372 to 0.2755 (99.22%) | -0.8913 | -0.9181 to -0.7811 (99.22%) | 0/0/8 |
| NASA ResNet18 | fresh | 1 | core-s/valid | 8/8 | 0.7734 | 1.508 | 1.911 | 1.769 to 2.125 (99.22%) | 0.7109 | 0.625 to 0.8438 (99.22%) | 8/0/0 |
| NASA ResNet18 | resident | 8 | valid/s | 8/8 | 17.25 | 5.736 | 0.3313 | 0.2415 to 0.3937 (99.22%) | -11.81 | -12.49 to -8.499 (99.22%) | 0/0/8 |
| NASA ResNet18 | resident | 8 | core-s/valid | 8/8 | 0.09375 | 0.06348 | 0.7064 | 0.4808 to 0.74 (99.22%) | -0.02734 | -0.05273 to -0.02539 (99.22%) | 0/0/8 |
| Spotiflow | fresh | 1 | valid/s | 8/8 | 0.1143 | 0.1269 | 1.118 | 1.078 to 1.223 (99.22%) | 0.01359 | 0.009107 to 0.02279 (99.22%) | 8/0/0 |
| Spotiflow | fresh | 1 | core-s/valid | 8/8 | 8.875 | 7.57 | 0.854 | 0.8259 to 0.8681 (99.22%) | -1.297 | -1.531 to -1.156 (99.22%) | 0/0/8 |
| Spotiflow | resident | 8 | valid/s | 8/8 | 2.47 | 1.446 | 0.5883 | 0.5556 to 0.6303 (99.22%) | -1.012 | -1.1 to -0.8402 (99.22%) | 0/0/8 |
| Spotiflow | resident | 8 | core-s/valid | 8/8 | 1.373 | 2.643 | 1.941 | 1.899 to 2.091 (99.22%) | 1.291 | 1.229 to 1.453 (99.22%) | 8/0/0 |

## Primary acquisition and process boundaries

Values are arm medians across completed trials, except counts. Fresh qualified wall and CPU include the common independent verifier. Resident wall and CPU span service after model initialization. Job wall, job CPU and peak committed memory cover the whole launched process tree. Prepared CPU time measures the forward call and prepared KL720 time measures PLUS send through receive. DNAi uses nine calls per field. NASA and Spotiflow use one call per crop.

| Route | Boundary | Backend | Valid/assigned | Qualified wall s | Job wall s | Qualified core-s | Job core-s | Peak job commit MiB | Prepared ms/acquisition | Prepared ms/call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DNAi | fresh | cpu | 8/8 | 20.56 | 20.48 | 34.65 | 34.56 | 2858 | 1085 | 120.6 |
| DNAi | fresh | kl720 | 8/8 | 23.57 | 23.46 | 22.34 | 22.23 | 3108 | 1013 | 112.6 |
| DNAi | resident | cpu | 16/16 | 17.35 | 22.53 | 44.7 | 50.08 | 2943 | 975.1 | 108.3 |
| DNAi | resident | kl720 | 16/16 | 22.55 | 26.51 | 25.81 | 27.95 | 3296 | 1014 | 112.6 |
| NASA R1 | fresh | cpu | 8/8 | 0.5805 | 0.5683 | 0.5156 | 0.5156 | 653.9 | 1.327 | 1.327 |
| NASA R1 | fresh | kl720 | 8/8 | 2.537 | 2.522 | 0.9766 | 0.9688 | 1272 | 4.139 | 4.139 |
| NASA R1 | resident | cpu | 64/64 | 0.3244 | 0.8614 | 0.4531 | 0.8984 | 654.5 | 0.8322 | 0.8322 |
| NASA R1 | resident | kl720 | 64/64 | 0.6337 | 3.128 | 0.4062 | 1.258 | 1271 | 3.782 | 3.782 |
| NASA ResNet18 | fresh | cpu | 8/8 | 0.8524 | 0.8357 | 0.7734 | 0.7656 | 756 | 19.11 | 19.11 |
| NASA ResNet18 | fresh | kl720 | 8/8 | 3.449 | 3.436 | 1.508 | 1.508 | 1365 | 90.35 | 90.35 |
| NASA ResNet18 | resident | cpu | 64/64 | 0.4639 | 1.297 | 0.75 | 1.461 | 754 | 18.94 | 18.94 |
| NASA ResNet18 | resident | kl720 | 64/64 | 1.395 | 4.575 | 0.5078 | 1.773 | 1360 | 89.25 | 89.25 |
| Spotiflow | fresh | cpu | 8/8 | 8.748 | 8.734 | 8.875 | 8.859 | 1687 | 37.57 | 37.57 |
| Spotiflow | fresh | kl720 | 8/8 | 7.88 | 7.867 | 7.57 | 7.555 | 2293 | 58.72 | 58.72 |
| Spotiflow | resident | cpu | 64/64 | 3.239 | 9.887 | 10.98 | 17.13 | 1704 | 43.63 | 43.63 |
| Spotiflow | resident | kl720 | 64/64 | 5.534 | 9.112 | 21.14 | 24.4 | 2295 | 57.44 | 57.44 |

## Measured workload sizes

Each ratio uses within-block valid acquisitions/s at the specified workload size. Values above one favor KL720 throughput. Compare sizes within one route and boundary. Only the measured sizes support a crossover assessment.

| Route | Boundary | Size | Condition | Paired blocks | Median rate ratio | Interval or range |
| --- | --- | --- | --- | --- | --- | --- |
| DNAi | fresh | 1 | primary | 8 | 0.8761 | 0.8356 to 0.911 (99.22%) |
| DNAi | resident | 2 | primary | 8 | 0.7733 | 0.7455 to 0.7933 (99.22%) |
| DNAi | resident | 1 | resident_n1 | 3 | 0.7879 | 0.7797 to 0.8058 (range) |
| DNAi | resident | 4 | resident_n4 | 3 | 0.7154 | 0.6047 to 0.7633 (range) |
| NASA R1 | fresh | 8 | fresh_n8 | 3 | 0.2667 | 0.238 to 0.2669 (range) |
| NASA R1 | fresh | 1 | primary | 8 | 0.2323 | 0.2187 to 0.5328 (99.22%) |
| NASA R1 | resident | 8 | primary | 8 | 0.5424 | 0.3799 to 1.18 (99.22%) |
| NASA R1 | resident | 1 | resident_n1 | 3 | 0.6039 | 0.5659 to 0.652 (range) |
| NASA R1 | resident | 32 | resident_n32 | 3 | 0.4937 | 0.3934 to 1.125 (range) |
| NASA ResNet18 | fresh | 8 | fresh_n8 | 3 | 0.2743 | 0.2564 to 0.2765 (range) |
| NASA ResNet18 | fresh | 1 | primary | 8 | 0.2415 | 0.2372 to 0.2755 (99.22%) |
| NASA ResNet18 | resident | 8 | primary | 8 | 0.3313 | 0.2415 to 0.3937 (99.22%) |
| NASA ResNet18 | resident | 1 | resident_n1 | 3 | 0.4535 | 0.3678 to 0.462 (range) |
| NASA ResNet18 | resident | 32 | resident_n32 | 3 | 0.2809 | 0.2452 to 0.293 (range) |
| Spotiflow | fresh | 8 | fresh_n8 | 3 | 1.042 | 1.023 to 1.101 (range) |
| Spotiflow | fresh | 1 | primary | 8 | 1.118 | 1.078 to 1.223 (99.22%) |
| Spotiflow | resident | 8 | primary | 8 | 0.5883 | 0.5556 to 0.6303 (99.22%) |
| Spotiflow | resident | 1 | resident_n1 | 3 | 0.5815 | 0.5458 to 0.6059 (range) |
| Spotiflow | resident | 32 | resident_n32 | 3 | 0.5779 | 0.5585 to 0.6165 (range) |

| Route | Boundary | Observed sizes | Change in direction of median paired rate ratio |
| --- | --- | --- | --- |
| DNAi | fresh | 1 | No reversal between available adjacent sizes |
| DNAi | resident | 1, 2, 4 | No reversal between available adjacent sizes |
| NASA R1 | fresh | 1, 8 | No reversal between available adjacent sizes |
| NASA R1 | resident | 1, 8, 32 | No reversal between available adjacent sizes |
| NASA ResNet18 | fresh | 1, 8 | No reversal between available adjacent sizes |
| NASA ResNet18 | resident | 1, 8, 32 | No reversal between available adjacent sizes |
| Spotiflow | fresh | 1, 8 | No reversal between available adjacent sizes |
| Spotiflow | resident | 1, 8, 32 | No reversal between available adjacent sizes |

## Spotiflow and concurrent TIFF processing

Rates use the observed service window. Latency values are medians of block-specific 95th percentiles from scheduled availability, with at least 20 observed events per block. Companion thread CPU is part of whole-job service CPU. The standalone companion runs on the host.

| Condition | Backend | Complete arms | Inference valid/expected | Previews valid/expected | Inference/s | Previews/s | Tree core-s | Companion thread core-s | Inference p95 s | Preview p95 s | Inference missed/observed | Preview missed/observed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| companion_alone | cpu | 3 | 0/0 | 72/72 | — | 2.084 | 0.1719 | 0.1562 | — | 0.2643 | 0/0 | 3/72 |
| inference_alone | cpu | 3 | 72/72 | 0/0 | 2.067 | — | 31.33 | — | 2.041 | — | 17/72 | 0/0 |
| inference_alone | kl720 | 3 | 72/72 | 0/0 | 2.054 | — | 61.05 | — | 3.959 | — | 37/72 | 0/0 |
| inference_plus_companion | cpu | 3 | 72/72 | 72/72 | 2.066 | 2.066 | 32.2 | 0.2031 | 2.082 | 0.05086 | 19/72 | 1/72 |
| inference_plus_companion | kl720 | 3 | 72/72 | 72/72 | 2.05 | 2.05 | 62.8 | 0.2969 | 4.024 | 0.1852 | 41/72 | 2/72 |
| sustained_plus_companion | cpu | 2 | 120/120 | 120/120 | 0.05 | 0.05 | 80.35 | 0.375 | 0.1454 | 0.04978 | 1/120 | 0/120 |
| sustained_plus_companion | kl720 | 2 | 120/120 | 120/120 | 0.05 | 0.05 | 163.4 | 0.3359 | 0.2534 | 0.03556 | 0/120 | 0/120 |

## Individual sustained sessions

Each engineering scenario scheduled 60 crops and 60 preview tasks over 1,200 s. Working sets were sampled at verified acquisitions and can count shared pages more than once. Job commit records the launch-to-exit high-water mark. The final verified time measures availability of the last inference result.

| Block | Backend | Status | Crops | Service wall s | Last verified s | Tree core-s | Queue p95 s | Max enqueue backlog | First working set MiB | Last working set MiB | Max sampled MiB | Peak job commit MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | cpu | complete | 60 | 1200 | 1180 | 80.41 | 0.0001138 | 0.0 | 407 | 413.6 | 417.8 | 1705 |
| 2 | cpu | complete | 60 | 1200 | 1180 | 80.3 | 9.303e-05 | 0.0 | 408.3 | 414.8 | 419.4 | 1707 |
| 1 | kl720 | complete | 60 | 1200 | 1180 | 163.6 | 0.0001133 | 0.0 | 340.9 | 337.6 | 342.1 | 2297 |
| 2 | kl720 | complete | 60 | 1200 | 1180 | 163.2 | 9.671e-05 | 0.0 | 341.7 | 339.3 | 343.1 | 2299 |

## All scheduled arms

| Disposition | Failure category | Arms |
| --- | --- | --- |
| complete | — | 213 |
