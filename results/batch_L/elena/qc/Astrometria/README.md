# (25000) Astrometria - Photometric quality control

**Observation:** 0793581001  
**Frame:** OMS006  
**FITS file:** P0793581001OMS006FSIMAGL000.FTZ  
**Filter:** UVW1  
**Taxonomic class:** P  
**QC date:** 2026-12-08

## Motivation

Astrometria is the weakest photometric detection in the scientific catalogue. The original extraction yielded a net S/N of 2.53, motivating an additional assessment of the sensitivity of the extracted flux to the local background estimation.

The asteroid trail was visually identified at the predicted position. However, the presence of a nearby stellar source limits the extent of the background region that can be used without introducing additional contamination.

## Method

The standard aperture height of 13 pixels was retained throughout the analysis, avoiding the need for the geometrical correction C1.

Several background-region configurations were tested, with semi-out values of 6, 7, 11 and 12 pixels. The aperture placement was adjusted between trials to mitigate contamination from the nearby stellar source. Consequently, small variations in the effective source aperture area occurred.

An additional blank-aperture measurement was performed in an apparently source-free region of the same image, using a comparable aperture geometry.

## Photometric trials

| Semi-out (pix) | Background (ct/pix) | Background RMS | Net S/N | AB magnitude |
|---:|---:|---:|---:|---:|
| 6 | 16.3341 | 2.4427 | 2.56 | 21.648 ± 0.426 |
| 7 | 16.4001 | 2.5240 | 2.53 | 21.713 ± 0.431 |
| 11 | 16.2351 | 2.6556 | 3.31 | 21.461 ± 0.330 |
| 12 (adopted) | 16.3117 | 2.6369 | 2.92 | 21.591 ± 0.374 |

All tested configurations yielded positive background-subtracted count rates. The resulting magnitudes span approximately 0.25 mag, which is smaller than the formal photometric uncertainty of each individual extraction.

These measurements are correlated because they originate from the same image and use overlapping aperture and background regions.

## Adopted extraction

- Exposure time: 5000 s
- Aperture height: 13 pixels
- Background semi-out: 12 pixels
- C1: 1.0
- Background level: 16.311714 counts/pixel
- Background RMS: 2.636913 counts/pixel
- Effective source aperture area: 376.914063 pixels²
- Effective background area: 1583.872070 pixels²
- Total aperture counts: 6392.690864
- Estimated background counts: 6148.114319
- Net counts: 244.576544 ± 83.763731
- Net S/N: 2.920
- Net count rate (Rh): 0.048915309 ± 0.016752746 counts/s
- Final count rate (Rf): 0.061689142 ± 0.021227195 counts/s
- AB magnitude: 21.590678 ± 0.373601 mag
- Predicted V magnitude: 18.48 mag
- UVW1 − Vpred colour: 3.110678 mag
- Solar-normalised relative reflectance: approximately 0.784

## Blank-aperture control

- Aperture height: 13 pixels
- Background semi-out: 11 pixels
- Effective source aperture area: 381.498047 pixels²
- Effective background area: 1415.652344 pixels²
- Background level: 16.910327 counts/pixel
- Background RMS: 2.798801 counts/pixel
- Net counts: 4.599334 ± 85.212573
- Net count rate: 0.000919867 ± 0.017042515 counts/s
- Net S/N: 0.054
- Final count rate: 0.001160558 ± 0.021501963 counts/s

The residual signal in the blank aperture is consistent with zero. Its net-count uncertainty is comparable to that obtained for the asteroid, consistent with background-dominated photometry.

The pipeline returned a formal AB magnitude of 25.904533 ± 20.115710 mag for the blank aperture. This value is not physically meaningful because the net flux is consistent with zero and the linear propagation of uncertainties into logarithmic magnitudes is not valid at such low S/N.

The blank-aperture result is therefore evaluated exclusively in count space.

A single control aperture does not provide a statistical characterisation of the background residuals or the false-positive probability.

## Selection rationale

The extraction with a background semi-out of 12 pixels was adopted as a compromise between local background representativeness, contamination avoidance and photometric precision.

The configuration yielding the highest S/N was not automatically selected. In particular, the extraction with a semi-out of 11 pixels yielded a higher S/N of 3.31 but was not preferred solely on that basis.

The adopted extraction improves the formal photometric precision relative to the original measurement while retaining the standard source aperture height and avoiding additional aperture-height corrections.

## Scientific limitations

Astrometria remains a marginal photometric detection, with a net S/N below 3.

The visual identification of the asteroid trail, the persistence of a positive net signal across different extraction configurations and the blank-aperture control provide complementary evidence supporting its retention in the catalogue. Nevertheless, they do not establish a high-significance photometric detection.

Residual contamination from the nearby stellar source and spatial variations in the background remain potential sources of systematic uncertainty that are not necessarily captured by the formal photometric errors.

The sensitivity of the catalogue-level scientific results to the inclusion of Astrometria is assessed separately by applying a minimum S/N threshold of 3.

## Data preservation

All alternative photometric extractions and the blank-aperture measurement are retained separately from the scientific photometric catalogue.

Only the adopted asteroid extraction is used in the scientific analysis.

**QC status: ADOPTED - LOW S/N.**