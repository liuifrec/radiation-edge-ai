# DNAi host cost at a shared valid-fiber endpoint

On the single training field, both qualified workflows recovered the same eleven valid FP512 fibers. Across six paired blocks the physical KL720 used fewer host core-seconds per field and delivered fields more slowly than the restricted CPU in every block. Its whole-job peak committed memory was higher in all six. The endpoint-matched result applies to counts and identities. KL720 changed mask pixels and tract lengths. The original four-route comparison and historical CPU admission decision remain separately recorded.

## Complete allocation

The [protocol](DNAI_SENSITIVITY_PROTOCOL.md) and machine schedule were frozen before both qualification acquisitions. All 14 assigned arms completed, including both one-field qualifications. Six two-field timing arms per backend followed. Each field comprised nine windows. All 26 field products passed their backend-specific scientific witnesses and retained the admitted fiber-file digest. The device and CPU shared one count-and-identity rule against registered FP512. The physical receipts identified KL720 0xAA06244C at port 81, firmware 2.2.0-build.615, PLUS 3.2.0 and the v3 NEF. One model load per arm produced seven uploads and 117 physical submissions/receives including qualification. Physical-arm charge was 191.611 s, including host work; the sum of all arm charges was 380.720 s. No assigned arms failed, were interrupted, replaced or excluded. No optimization used the remaining allowance.

The controller initially stopped **after** the first successful CPU qualification because the receipt included the local graph filename in addition to the sealed CPU configuration. The corrected reader authenticated that file against the same graph digest and rechecked the completed receipt offline before the next arm. The run retained its first qualification, trial ledger, schedule and acceptance rule. A subsequent offline pass revalidated all 14 scientific receipts.

## Paired measurements

The ratios below divide KL720 by restricted CPU. Differences subtract CPU from KL720. The qualification arms appear in the [arm data](dnai_sensitivity_arms.csv) and are excluded from the timing estimates as registered.

| Resident or job measure | CPU median | KL720 median | Median paired ratio (interval) | Median paired difference (interval) |
| --- | ---: | ---: | ---: | ---: |
| Verified fields/s, resident | 0.093792 | 0.085891 | 0.915752 (0.898053–0.947589) | −0.007901 (−0.009883 to −0.004953) |
| Tree core-s/field, resident | 15.55859 | 12.99609 | 0.845651 (0.816478–0.868354) | −2.42188 (−2.90625 to −2.03125) |
| Peak job commit, MiB | 2937.895 | 3296.197 | 1.121931 (1.120348–1.122679) | +358.229 (+353.906 to +360.234) |

For each metric, extrema of the six within-block effects form the prespecified 96.875% median sign interval under independent continuous block effects. These are sequential technical blocks on one workstation. A paired median difference can differ from subtracting the displayed arm medians. Job commit covers launch to exit. Resident service includes acquisition delivery, reconstruction, writes and scientific verification, following model initialization.

| Block | First backend | Rate ratio | Difference in fields/s | Core-s/field ratio | Difference in core-s/field |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | kl720 | 0.89805 | -0.009500 | 0.85948 | -2.21875 |
| 2 | cpu | 0.89823 | -0.009883 | 0.85863 | -2.11719 |
| 3 | cpu | 0.94759 | -0.004953 | 0.82598 | -2.67969 |
| 4 | kl720 | 0.91113 | -0.008312 | 0.86835 | -2.03125 |
| 5 | kl720 | 0.92846 | -0.006524 | 0.83267 | -2.62500 |
| 6 | cpu | 0.92037 | -0.007489 | 0.81648 | -2.90625 |

The original eight-block DNAi resident benchmark used the registered default CPU. Its median KL720/CPU rate ratio was 0.7733, its core-s/field ratio 0.5667 and its median paired host saving 9.672 core-s/field. With the restricted comparator, the saving was 2.422 core-s/field. The direction persisted and its magnitude depended substantially on CPU configuration. The two experiments took place in separate sessions and are reported separately. Neither yields an energy estimate or a biological equivalence margin.

## Recheck

```sh
python scripts/analysis/summarize_dnai_sensitivity.py docs/reviewer_revision/dnai_sensitivity_arms.csv
```

The released arm data SHA256 is `351361f80aa247d165914615841bbbf4b1676d1fefbea51d6161cc141f743013`. Each row includes its raw trial SHA256, counters, assigned and completed field totals and the full-job high-water mark. Custodians can recheck the sealed local schedule and raw references with `run_dnai_count_sensitivity.py --schedule SCHEDULE --sha256 bff40e1aea95e2d04c94586ff455fb729157d7258d66f789e55f273bce69cbcc --out NEW_CSV`. The default performs offline receipt verification.
