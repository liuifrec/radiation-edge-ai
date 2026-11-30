# ResNet18 full-neural INT16 scalar ceiling on the known development panel

Three of 2,400 native predictions (0.125%) reached signed 15-bit code 16,383 at radix 12, or 3.0286591053009033 foci/nucleus. The three original FP32 predictions were the only ones above that representable ceiling. All three came from BALBCF1. Together their observed signed residuals contributed −0.000092906 foci/nucleus to the overall mean and 0.694% of the sum of absolute per-nucleus residuals.

The external receipt retains the per-nucleus and per-bag measurements. One case was Fe-exposed at 24 hours. The other two occurred in X-ray sham wells at 24 and 48 hours. Each affected bag had 99 other nuclei. Substituting the larger FP32 scores for the two sham values decreases their corresponding exposed-minus-sham contrasts.

| Aggregate, foci/nucleus | Frozen observed readout | Hypothetical FP32 substitution for exactly three nuclei |
| --- | ---: | ---: |
| Mean absolute bag shift from FP32 | 0.013385841 | 0.013292935 |
| Maximum absolute bag shift from FP32 | 0.025160391 | 0.025160391 |
| Mean absolute matched-contrast shift from FP32 | 0.007054496 | 0.007206699 |
| Maximum absolute matched-contrast shift from FP32 | 0.012602302 | 0.012602302 |
| Bag MAE against NASA sample reference | 0.697979784 | 0.698055886 |

All four four-hour effects are unaffected. The residual at the output ceiling is observable. The pre-quantizer scalar on these exact nuclei and individual biological reference counts are unavailable. Upstream quantization can change the value entering the scalar operation. Replacing the three final values by FP32 is an arithmetic sensitivity calculation, so it cannot predict the result of a scale change. The signed contribution from the other 2,397 nuclei remains −0.013292935 foci/nucleus with the full panel denominator. [Original readout and frozen gates](NASA_RESNET18_NEURAL16_DEVELOPMENT_RESULTS.md)

The command rehashes four development tables against the sealed campaign, joins by nucleus and array identity and reproduces the original bag and contrast residuals. Choose a new external output filename for each invocation. The milestone report `saturation.json` has SHA256 `5ab719b682a035e4861fad691c32da9b50e3de7b337819f7b717861963d63e90`.

```powershell
$campaign = 'D:\radiation-edge-ai-data\scratch\nasa_resnet_neural16_dev_20261127_v1'
$out = Join-Path $env:TEMP ('resnet18_saturation_' + [guid]::NewGuid() + '.json')
python -B scripts/analysis/analyze_resnet_neural16_saturation.py --campaign $campaign --out $out
```
