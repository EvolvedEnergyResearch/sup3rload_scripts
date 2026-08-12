# Data center cooling load shapes

Paper reference: Methods Section 3.4 (Data Center Load).

Data center cooling load varies with outdoor temperature through a linear chiller COP model. The
COP parameters referenced in Section 3.4.2 are in `AC_vs_temperature_sup3rcc.py`:

    cop = clip(4.2854 - 0.0497 * (dry_temp - 12.7778), 1, 7)
    cooling load index = (1 / cop) * 1.59988 - 0.15482

This model sets only the hourly distribution of cooling load across the year; annual totals come
from the PUE trajectory applied in EnergyPATHWAYS.

## Scripts, in run order

1. `AC_vs_temperature_sup3rcc.py`. Apply the COP model to hourly Sup3rCC dry-bulb temperature at
   each county's matched station coordinates and average within state by climate zone regions,
   for all 5 climate models and 60 weather years.
2. `compile_shapes_sup3rcc.py`. Write the regional profiles as EnergyPATHWAYS shape files
   (`.csvd` folder of gzipped yearly CSVs) per climate model.

## Data files included

- `ep_climate_state_geographies.csv`. The state by climate zone regions used for aggregation.

## Inputs not included

Sup3rCC weather CSVs and the ResStock spatial lookup table used to map counties to weather
stations. Paths are declared as `PATH_TO` placeholders at the top of each script.
