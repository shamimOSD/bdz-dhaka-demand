# Zone-level daily electricity demand in Dhaka: residential vs commercial

Explainable machine-learning analysis of daily electricity demand in two DESCO
zones of Dhaka, Bangladesh - Mirpur (residential) and Gulshan (commercial).

## Data

Mendeley Data, DOI 10.17632/3crvdfyvvp.1. 597 daily records per zone,
2024-01-01 to 2025-08-19. Weather and calendar covariates are identical across the two
zones by construction, which makes the pair a controlled design for isolating
differences in demand response rather than in exposure.

## Protocol

Expanding-window rolling-origin backtest, 10 folds of 28 days, one-step-ahead.
Folds 0-4 are used for hyperparameter tuning; folds 5-9 are never seen during
tuning and all reported accuracy comes from those. Primary metric: MASE with the
Hyndman in-sample seasonal-naive (m = 7) denominator. Seeds fixed at 42.

## Headline results

- Naive floor is persistence, not seasonal naive. All three naive baselines are
  eliminated from the Model Confidence Set in both zones.
- A tuned ridge on 65 features is in the MCS of both zones and nothing beats it
  significantly. It is not the unique best model - 14 to 17 of 26 models are
  statistically indistinguishable - so the claim is parsimony, not superiority.
- Prophet with yearly seasonality is statistically inferior on under two years of
  data (p = 0.019 / 0.066), and a ProphX-style stacking hybrid is eliminated
  (p = 0.016 / 0.008). Prophet without yearly seasonality survives in both zones.
- The dominant zone asymmetry is calendar and occupancy, not weather. Friday
  demand sits -11.9% below the zone mean in Gulshan against -4.3% in
  Mirpur, and the calendar block carries 31.6% of exogenous forecast skill
  in Gulshan against 15.7% in Mirpur.
- Heat response is occupancy-gated in the commercial zone: confirmed in four
  independent channels, including a design-based spread model with p = 0.006 to
  0.012 at every balance point from 18 to 22 degrees C.
- The weather-response asymmetry is real but small and opposite in sign for heat
  and humidity (+3.6% and -4.1%), which is why a composite apparent-temperature
  index shows no asymmetry at all (p = 0.43).
- Models do not transfer across zones: penalties of +53.4% and +61.8%. A
  Gulshan-trained model applied to Mirpur is worse than persistence (0.5816
  against a floor of 0.5295).
- Methodological: mean absolute TreeSHAP over-credits the weather block by 1.9 to
  3.7x and under-credits interactions by 0.20 to 0.31x relative to an exact
  block-level Shapley decomposition of out-of-sample skill, inverting the driver
  ranking in Gulshan.

## Retracted during analysis

Two claims were tested and withdrawn, and are reported as withdrawn:

1. A weather-sensitivity asymmetry read off the ablation (1.53x) did not survive
   re-tuning the ridge penalty within each configuration (0.94x).
2. The pre-registered prediction that Gulshan-to-Mirpur would be the better
   transfer direction matched in sign but its 95% bootstrap CI includes zero,
   [-41.9, +27.0] pp.

## Repository layout

    notebooks/       P0 ... P11, one per phase, run in order
    src/             bdz_harness.py - folds, metrics, backtest
    data/            pointer to the Mendeley DOI; raw data not redistributed
    artifacts/       intermediate parquet, csv and json from each phase
    figures/         publication figures, pdf and png at 300 dpi
    tables/          main tables, csv and LaTeX
    manifest.json    artifact inventory with sha256 prefixes
    requirements.txt

## Reproducing

Run notebooks P0 through P11 in order; each consumes the previous notebook's
output. Environment: python 3.13.18, see requirements.txt.

## License and citation

Code: MIT. Please cite the dataset DOI above alongside this repository.
