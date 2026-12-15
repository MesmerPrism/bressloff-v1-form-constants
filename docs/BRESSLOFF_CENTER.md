# Do the contours organize around the image center?

Yes, on average in both archived tasks. The model images show a larger effect. A similar preference for the center is also present in the 80 Hz comparison images. A centered drawing or a centered interface can produce this geometry without identifying a cortical mechanism.

## A test with a fixed prediction

We recorded a [local analysis plan](BRESSLOFF_CENTER_PROTOCOL.md) and computed the prediction on 16 fixed masks before computing this statistic on the observations. These are the independent, unregistered versions of the illustrations in the [registration report](../reports/bressloff-registration.json). They represent a chosen collection of forms. Equal weights have no interpretation as probabilities of seeing each form. Fifteen masks show a positive difference and one shows a small negative difference. The mean is **+0.1824**, with a range of −0.005 to +0.648.

The [preprint by Hewitt, Grove, Seth and Schwartzman](https://doi.org/10.31234/osf.io/2gtsy_v1) describes two image recreation methods. See the [author overview](https://www.trevorhewitt.com/projects/research-paper-image-recreations-of-visual-hallucinations) and [study data](https://osf.io/md4bs/). We performed a new exploratory measurement on their archived images. The researchers did not report this comparison. Earlier work here used the same images for other endpoints, so this is not an independent holdout.

For each image we estimate how consistently edges follow a common direction relative to a candidate center. A ring and a spiral can both score highly. The centered score minus the average at eight displaced origins gives the advantage in dimensionless score units. All origins use the same pixels. We calculate one participant mean from three trials each at 11 and 40 Hz, and keep the single 80 Hz trial separate. Intervals use the 2.5th and 97.5th percentiles of 10,000 resampled participant means within each task.

| Statistic | Freehand, 55 people | Generative interface, 54 people |
|---|---:|---:|
| Centered alignment | 0.3321 | 0.4997 |
| Displaced alignment | 0.2328 | 0.3658 |
| Primary advantage | +0.0994 [0.0821, 0.1175] | +0.1339 [0.1125, 0.1561] |
| Phase-randomized advantage | +0.0003 [−0.0011, 0.0017] | −0.0004 [−0.0035, 0.0029] |
| Paired difference from randomized | +0.0991 [0.0821, 0.1169] | +0.1343 [0.1127, 0.1568] |
| Displacement 15% of radius | +0.0322 | +0.0412 |
| Displacement 45% of radius | +0.1584 | +0.2324 |
| Twice the smoothing | +0.0971 | +0.1329 |
| Flat images omitted | +0.1000 | +0.1359 |
| 80 Hz only | +0.0777 [0.0481, 0.1127] | +0.1694 [0.1357, 0.2052] |

All four required lower bounds exceed zero. This meets the directional test. The model mean lies above both primary intervals. The intervals quantify uncertainty among participants, excluding model selection and any differences in the reporting tools. Phase randomization preserves global spatial power while removing spatial arrangement, including any systematic placement by participants. The 80 Hz observations further limit specificity. The unforced model makes no frequency prediction. Inferring a perceptual mechanism would require a comparison against alternative centered patterns and evidence independent of how images are made.

As an arithmetic check, we recomputed both primary means on all 654 images at 11 and 40 Hz using explicit gradient angles, sines and cosines in place of complex products. The largest absolute difference was below 3 × 10⁻¹⁷. The same image decoding and smoothing conventions were used throughout.

## Reproduction

The [aggregate report](../reports/bressloff-center.json) includes the normalized protocol hash, the prediction, archive digests and intervals. Recompute the prediction using the [script](../tools/bressloff_center.py) with Python 3.11+, NumPy, SciPy and Pillow. For the second command supply the two original archives as drawings.zip and interface.zip in the input folder. The script checks their SHA-256 digests and rejects incomplete or duplicated trial sets. No participant images or identifiers are distributed.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python tools/bressloff_center.py --prediction "$env:TEMP/center-prediction.json"
python tools/bressloff_center.py --prediction "$env:TEMP/center-prediction.json" --folder private/empirical --out "$env:TEMP/bressloff-center.json"
```
