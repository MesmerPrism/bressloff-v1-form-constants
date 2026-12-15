# Can visual geometry distinguish models of cortical connectivity?

Proposed second paper, 13 December 2026. This is a study design. No human-data comparison has been run here.

## 1. Question and competing explanations

Which features of the visual field distinguish directional coupling from a scalar pattern generator once the cortical wavelength, observation window and rendering method are matched? A second question asks whether those differences are large enough to survive the variability of drawings or trained image recreations.

A map from cortex to visual field can give distinct cortical mechanisms similar visual signatures. [Ermentrout and Cowan (1979)](https://pubmed.ncbi.nlm.nih.gov/486593/) and [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769) supply the historical starting points. [Butler et al. (2012), *Evolutionary constraints on visual cortex architecture from the dynamics of hallucinations*](https://pubmed.ncbi.nlm.nih.gov/22203969/) motivate testing sensitivity to inhibitory connectivity. Establish what is identifiable from synthetic images before attempting a perceptual interpretation.

## 2. Compare mechanisms under matched conditions

| Model or control | Change | Diagnostic |
|---|---|---|
| Spontaneous orientation hypercolumn | Start from the [specified even kernel](../docs/BRESSLOFF_EXCHANGE.md). Vary directional spread at matched overall coupling, then vary coupling strength at fixed spread. Include an alternative angular periodization. | Track critical wave number, even–odd eigenvalue separation, cubic gap, both transverse rates and simulated pattern frequencies across initial conditions. |
| Isotropic orientation coupling | Remove direction dependence while retaining the orientation variable. | Check for degenerate orientation modes and recompute the critical space. A reduced even-sector model can fail here, as suggested by [Golubitsky, Shiau and Török (2003)](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/40988.pdf). |
| Scalar spatial control | Eliminate orientation dependence and retain the spatial mechanism. Match critical wavelength and normalized onset where possible. | Quantify visual structure explained by the spatial spectrum and map alone. Document any condition where matching requires changing another parameter. |
| Forced excitatory–inhibitory field | Treat [Rule, Stoffregen and Ermentrout (2011), *A Model for the Origin and Properties of Flicker-Induced Geometric Phosphenes*](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1002158) as a separate comparator for stroboscopic data. | Use temporal locking and Floquet stability for this family. Compare rendered spatial descriptors across families. The spontaneous model supplies no stimulus-frequency prediction. |

Specify the control family and parameters before seeing held-out observations. Match the field extent in critical wavelengths, sample count, initial noise spectrum and random seeds. Record onset, detuning, domain symmetry, integration time and stopping rule. Repeat with a larger domain and a second spatial and angular discretization. Treat solver failures, unresolved rates, mixed states and near-degeneracies as separate outcomes. Numerical branch counts alone cannot estimate how often a pattern is observed.

## 3. Separate cortical dynamics from drawing conventions

1. Measure the cortical spectrum and orientation order before applying a retino-cortical map. Record an explicit coordinate convention, including the direction of the map and the treatment of the foveal center.
2. Apply one common rendering procedure to comparable scalar observables. Analyze orientation glyphs separately. Repeat with matched trace width, image resolution, contrast, peripheral crop and masked central region. Use the [edition-sensitive stroke example](../docs/BRESSLOFF_RETINAL.md) as a test of the orientation transform.
3. Include a phase-randomized spectrum control and a shuffled-orientation control. Verify that any classifier cannot recover the model from background, line thickness, missing pixels, file naming or repeated renderings of one state.
4. Prespecify a compact feature vector, for example radial versus tangential alignment, angular periodicity, junction density and variation in local spatial scale. Use axial orientation statistics modulo π. Define event thresholds and missing-data rules on synthetic or development data alone.

## 4. Test discriminability before comparing observations

First compare directional and isotropic hypercolumn outputs using held-out simulation seeds and parameter neighborhoods, grouping all views of a state together. Use balanced accuracy with a grouped permutation baseline. Report uncertainty across independent simulation runs. Repeat after changing rendering, removing orientation glyphs and matching the spatial spectrum. Loss of discrimination under those controls is evidence of ambiguity in the chosen visual representation.

For an observational test, freeze the feature extraction and simulation distributions before opening the test set. As a candidate primary endpoint, compute the difference in multivariate energy distance to the held-out human feature distribution between the directional and scalar models. Smaller distance indicates a closer distributional match. Estimate uncertainty by separately resampling participants and simulation seeds, retaining all observations from each cluster. Report the isotropic and forced comparators and feature-specific diagnostics as secondary analyses. Use the same parameter-fitting budget across comparators. Evaluate any refitting in nested training folds.

## 5. Candidate observation sources

- [Hewitt, Grove, Seth and Schwartzman (2026), *Image Recreation Methods Enable Quantitative Characterization of Geometric Visual Hallucinations*](https://doi.org/10.31234/osf.io/2gtsy_v1) · [author overview](https://www.trevorhewitt.com/projects/research-paper-image-recreations-of-visual-hallucinations). Trained recreations could support a measurement-error analysis where calibration trials and suitable features are available.
- [Grove et al. (2026), *A Large-Scale Computer-Vision Mapping of the Geometric Structures of Stroboscopically-Induced Visual Hallucinations*](https://www.biorxiv.org/content/10.64898/2026.02.18.705710v1). A candidate independent assessment using drawings. Drawing style and reconstruction constraints may shift the feature distributions.

These references identify preprint versions. Verify subsequent versions, permission for secondary analysis, access to features and metadata, participant overlap and trial structure before committing to an empirical endpoint. Analyze the two acquisition methods separately. Reserve a whole study for external validation only if independence and compatible measures can be established. If only published summaries are usable, compare a priori aggregate predictions descriptively and omit individual-level inference. The design requires no new stimulation or participant recruitment.

## 6. Proposed figures and decision rules

1. Parameter map showing critical parity, competing modes and regions where one-mode predictions are reliable.
2. Matched synthetic states in cortical and visual coordinates, with identical observation windows and rendering controls.
3. Held-out model discrimination before and after the spectrum, orientation and rendering controls.
4. Conditional on suitable data, a study-specific comparison of observed and predicted feature distributions with participant-level uncertainty.

A model difference that survives numerical refinement and rendering controls supports a distinguishable prediction. A difference that disappears after matching the spectrum or suppressing glyphs narrows what the images can identify. An empirical match would show compatibility under a specified observation model. It would leave the underlying human circuitry, the origin of the experience and transfer between spontaneous and driven conditions unresolved.
