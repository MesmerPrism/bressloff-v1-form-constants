# Center-sensitive geometry test

12 December 2026. Analysis plan fixed locally before computing this statistic on the observations. The same images were used in earlier analyses of contrast, alignment with rings and spatial frequency. This is exploratory secondary analysis without external preregistration.

## What we can test

The classical log-polar construction predicts that some forms organize local contour directions around a center. We ask whether centering at the image origin improves that organization over displaced centers. We expect a positive advantage on average across the 16 fixed-convention model images. Compare this prediction to both image recreation methods from [Hewitt and colleagues](https://doi.org/10.31234/osf.io/2gtsy_v1). The [public study files](https://osf.io/md4bs/) are the same inputs as the earlier recreation analysis. These images represent reports of experiences, with possible drawing and interface biases.

## Measurement

Convert each image to grayscale, resize to 192 × 192 by Lanczos filtering, smooth at one pixel standard deviation and take centered spatial differences. All candidate origins use the same pixels in the annulus from 15% to 90% of the image radius. Weight the gradient angle by squared gradient magnitude. Take the magnitude of the mean complex exponential of twice the difference between gradient angle and the bearing from a candidate origin. Also compute the fourth harmonic, which treats perpendicular directions as equivalent. Use the larger of these two magnitudes for each origin. This statistic is invariant to contrast reversal. Give a flat image a score of zero at all origins.

The primary statistic is the centered score minus the mean over eight evenly spaced origins at 30% of image radius. Report each component as well. Controls use 15% and 45% displacements, a two-pixel smoothing scale at 30%, and exclusion of flat images with equal weighting of people retaining data. Compare deterministic randomized Fourier phases of the same images at the primary setting. Match Fourier magnitudes and independently shuffle phases using a real noise field. This breaks spatial arrangement while preserving the power spectrum. Simple concentric rings and parallel bars are positive and specificity checks.

## Decision and scope

Use the 16 existing fixed masks, with no fitting to the human images. Preserve all predicted model statistics and the protocol digest before accessing the archives. For each task average trials within person and frequency, then give equal weight to the 11 and 40 Hz conditions. Use 10,000 participant bootstrap draws with seed 20261212. Keep the 80 Hz results separate. No frequency effect is predicted.

Count directional agreement only if the model mean is positive and both methods have a positive lower 95% confidence bound for the primary advantage and for its difference from phase randomization. Report all four intervals, with no multiplicity correction. A positive result is shared geometry. It cannot identify a cortical mechanism, validate relative motif frequencies, establish a calibrated prediction of appearance or measure neural activity. A failed comparison rules out none of the individual patterns.
