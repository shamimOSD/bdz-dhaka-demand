# Data

The raw data is **not redistributed here**. Download it from the source and place
the two CSV files in this folder.

## Source

Mendeley Data, DOI **10.17632/3crvdfyvvp.1**

Two files are needed, unchanged:

    data/MirpurDataset.csv
    data/GulshanDataset.csv

Each holds 597 daily records, 1 January 2024 to 19 August 2025, in 13 columns.

## Two things that will silently corrupt your results

Read this before running anything. Both were found during the analysis and both
produce wrong answers rather than errors.

### 1. The date column is month-first, despite its label

The column is labelled `Date month year`, which reads as day-first. It is not.
It is encoded `%m/%d/%Y`.

How to verify rather than trust this note: parse the column both ways and compare
against the dataset's own `Day_of_Week` column. Month-first gives zero mismatches.
Day-first fails to parse at all.

Every calendar-derived feature depends on this. Parsed the wrong way, all Ramadan,
Eid, holiday and disruption flags land on the wrong dates and the models still
train and still report plausible errors.

### 2. The Holiday flag includes weekends

`Holiday = 1` is set on 84 of 85 Fridays and on 84 of 85 Saturdays, as well as on
genuine public holidays. In Bangladesh the weekend is Friday and Saturday, so a
public-holiday indicator built straight from this flag is almost a duplicate of the
weekend dummies, and the two become collinear.

Restrict it:

    is_public_holiday = (Holiday == 1) & ~day_of_week.isin(["Friday", "Saturday"])

That leaves 42 genuine public holidays out of the 126 flagged days.

## A note on one missing value

16 August 2025 has no demand value in either zone. It is kept as a row and excluded
from error metrics rather than imputed. Code that pivots on date must pass
`dropna=False`, or the row vanishes and downstream shapes stop matching.

## External covariates

Relative humidity, dew point, cloud cover and apparent temperature are not in the
source dataset. They come from Open-Meteo reanalysis for the same coordinates and
dates, fetched by notebook P3, which needs internet access enabled.