# Flicker hallucinations in 2026

The [new benchmark and questionnaire comparison](COUPLED_LAB.md) follow
this review with tests of image detail and spatial growth rates.

Literature check on 12 December 2026. Searches covered Trevor Hewitt's research pages, Crossref and OpenAlex author records, journal pages, PubMed, OSF and related web results for stroboscopic light, Ganzflicker, visual geometry and neural fields. This is a targeted update to the [coverage review](SOURCE_COVERAGE_REVIEW.md). Indexing delays and preprint revisions may leave gaps.

## Which Hewitt paper is new?

The latest directly relevant peer-reviewed article I could verify with Trevor Hewitt as an author is the **14 October 2026** [PLOS One paper by Schwartzman, Hewitt and colleagues](https://doi.org/10.1371/journal.pone.0359958). It discusses screening, monitoring and reported adverse events. The authors warn that passive reporting and heterogeneous methods prevent estimates of incidence or screening effectiveness. The project keeps its empirical probes computational and its results viewer static.

The recent **first-author** paper is [Hewitt, Seth and Schwartzman, Royal Society Open Science, 2 September 2026](https://doi.org/10.1098/rsos.260647). This supersedes the [February 6D-VHQ preprint](https://doi.org/10.31234/osf.io/qv5hz_v1). The questionnaire separates geometric and semantic content, level of detail, vividness, entropy and focality. The three studies contributed 962 responses across images, stroboscopic experiences and retrospective psychedelic reports. The initial validation also found redundancy among items. These are subjective dimensions. Image entropy or Fourier power cannot be substituted for an answer to a questionnaire. See the [supplement](https://doi.org/10.6084/m9.figshare.33058577).

The most useful paper for evaluating the renderer is [Hewitt, Grove, Seth and Schwartzman, 19 February 2026](https://doi.org/10.31234/osf.io/2gtsy_v1). I found a preprint and its [public study files](https://osf.io/md4bs/), with no separate journal version verified. The [author's overview](https://www.trevorhewitt.com/projects/research-paper-image-recreations-of-visual-hallucinations) points to strong experiences at 11 Hz. The [interactive collection](https://www.trevorhewitt.com/projects/interactive-visualisations-of-participant-drawn-visual-hallucinations) lets readers explore both tasks. This study measures geometry under controlled conditions. The [Grove et al. preprint of 18 February](https://doi.org/10.64898/2026.02.18.705710) instead maps a large Dreamachine drawing collection and highlights concentric squares, crosses and hyperbolic motifs. Those classes are useful tests for omissions in a catalogue organized around classical planforms. We do not redistribute the drawings.

## What other work changes the interpretation?

- [Beauté et al., MOSAIC](https://doi.org/10.1093/nc/niag008) analyze open-ended accounts of Dreamachine experiences. Their topics cover complex imagery and changes in state as well as simple patterns. A closed list of V1 shapes would miss much of this material.
- [From dots to faces](https://doi.org/10.1093/nc/niag016) links imagery capacity to the content reported under Ganzflicker. It gives a reason to preserve variation between people and to avoid treating semantic imagery as an error in the shape model.
- [Amaya et al. on thalamocortical interactions](https://pubmed.ncbi.nlm.nih.gov/40161990/) provide a physiological comparison for intensity. The E/I ring lacks these connections. Differences between cortical activity and reported intensity are informative even if numerical integration is correct.
- [Hewitt et al.'s 2025 review](https://doi.org/10.1093/nc/niaf020) situates these approaches. The project contributes transparent forward simulations, condition-specific controls and equation checks. The independent datasets test how far that explanation carries.

## Direct check of the image-recreation data

The [independent analysis](../tools/recreations.py) reads the two public archives in memory, ignoring practice and image-copying tasks. The study's data-inspection notebook maps labels 1, 4 and 8 to 11, 40 and 80 Hz. Each participant contributes three trials at each of 11 and 40 Hz, and one trial at 80 Hz. An extra filename suffix on one generative trial is accepted explicitly. The importer rejects duplicate trials and unbalanced records. We average repeats by participant before computing means, SEM and paired 11 minus 40 Hz differences. No person identifiers, participant images or individual scores enter the [report](../reports/recreation-checks.json).

The following are new descriptive measures, independent of the authors' feature normalization. For each square image, consider the centered annulus from 15% to 90% of the half-width. Contrast is the standard deviation of grayscale intensity in [0,1]. For orientation, smooth with a Gaussian of standard deviation one pixel per 192 pixels of image width. Resolve the gradient into radial and tangential components, then divide the difference of their mean squared magnitudes by their sum. Rings give positive scores, rays give negative scores and flat inputs receive zero. A near-zero group mean can reflect mixed forms or weak orientation. Both the assumed image center and interface-specific constraints affect this diagnostic.

### Results across 763 reconstructions

| Method and measure | 11 Hz | 40 Hz | 80 Hz control | Paired 11 − 40 Hz, mean ± SEM |
|---|---:|---:|---:|---:|
| Freehand, contrast | 0.418 | 0.383 | 0.174 | +0.035 ± 0.010 |
| Freehand, orientation | −0.096 | +0.161 | +0.273 | −0.257 ± 0.048 |
| Generative, contrast | 0.097 | 0.058 | 0.044 | +0.039 ± 0.007 |
| Generative, orientation | −0.095 | +0.272 | +0.708 | −0.368 ± 0.065 |

Both interfaces show more contrast at 11 Hz and a shift from a slight ray bias at 11 Hz toward a ring bias at 40 Hz. There were 55 freehand participants and 54 generative participants. Compare frequencies within an interface. The 80 Hz condition contains many flat responses (35% and 19% respectively), and a strong orientation score can come from a faint pattern. These are exploratory descriptive measurements with no correction for multiple comparisons.

The 16 generated stills span −0.977 to +0.526. That range covers the 11 and 40 Hz group means but misses the 80 Hz generative mean. A range check is weak evidence. A stronger test would fix the stimulus-to-model mapping first, then predict the direction and magnitude of the 11-to-40 Hz shift.

Reducing the outer radius from 90% to 65% of half-width gives paired 11 minus 40 Hz orientation differences of −0.269 ± 0.048 for freehand and −0.375 ± 0.066 for the generative tool. The shift survives this control for the image boundary. Off-center imagery and the available controls in each tool remain potential sources of bias.

## Reproduce

From the [OSF study](https://osf.io/md4bs/), store the two original archives from `000_raw_data` as `private/empirical/drawings.zip` and `private/empirical/interface.zip`. Use NumPy, SciPy and Pillow. No notebook execution or image export is required.

```powershell
python tools/recreations.py --out "$env:TEMP/recreation-checks.json"
python -m unittest discover -s tools -p test_recreations.py
```

The report records archive hashes. Generated Bressloff images are measured with the same operator as the reconstructions. They have no prescribed frequency, so the comparison concerns coverage of a geometric descriptor. It cannot establish that the models predict which forms people will experience at a given frequency.
