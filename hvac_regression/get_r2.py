# -*- coding: utf-8 -*-
import pdb
import pandas as pd
import os
from train_res import HVACRegressionTrainer

# ---------------- Global Settings and Directory Setup ----------------

# Site-specific data root (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'

directory1 = os.path.join(data_root, 'noaa weather data')
building_weather_locations = pd.read_csv(os.path.join(directory1, 'matched_weather_locations.csv'))
weather_file_to_city = building_weather_locations[['In.Weather File 2018', 'In.Weather File City', 'In.Weather File Latitude', 'In.Weather File Longitude']].drop_duplicates()
weather_file_to_city = weather_file_to_city.set_index('In.Weather File 2018')
weather_file_to_city_dict = weather_file_to_city.squeeze().to_dict()
building_weather_locations = building_weather_locations[['In.Weather File 2018', 'matches']].drop_duplicates()
building_weather_locations = building_weather_locations.set_index('In.Weather File 2018')

directory2 = os.path.join(data_root, 'nrel_building_simulations')
spatial_tract_lookup_table = pd.read_csv(os.path.join(directory2, 'spatial_tract_lookup_table_res.csv'))
spatial_tract_lookup_table = spatial_tract_lookup_table[['nhgis_2010_county_gisjoin', 'state_name', 'weather_file_2018', 'iecc_2012_climate_zone']].drop_duplicates()
spatial_tract_lookup_table['In.Weather File City'] = [weather_file_to_city_dict.get(weather_file, 'No weather file') for weather_file in spatial_tract_lookup_table['weather_file_2018'].values]
spatial_tract_lookup_table['state_climate_zone'] = spatial_tract_lookup_table[['state_name', 'iecc_2012_climate_zone']].agg(', '.join, axis=1)

# ---------------- Prediction Function (Using Saved Models) ----------------


def load_model(read_geo, building_type):
    """
    Load the model for the given county and building type.
    """
    model_file = os.path.join(model_dir, 'model_{}_{}.pkl.gz'.format(building_type, read_geo))
    if not os.path.isfile(model_file):
        print("Model file for {} not found.".format(model_file))
        return None
    model = HVACRegressionTrainer.load_model(model_file, load_keras=False)
    return model


def get_r2(county, building_type, delete_bad_models=False):
    """
    For a given county (from spatial_tract_lookup_table row), load its predictor weather data,
    run predictions using the loaded model, and compute utility factors (including heat pump adjustments).
    """
    model = load_model(county, building_type)
    if model is None or model.features is None:
        return None
    r2 = pd.DataFrame([list(model.r2_score.values())], columns=list(model.r2_score.keys()))
    r2['county'] = county
    r2['building_type'] = building_type

    if delete_bad_models:
        if (r2[model.r2_score.keys()]<bad_model_threshold).any().any():
            print(f"Deleting model for {county} and {building_type} due to low R2")
            os.remove(os.path.join(model_dir, 'model_{}_{}.pkl.gz'.format(building_type, county)))
    return r2

# ---------------- Global Variables (as in original script) ----------------

residential_building_types = [
    "single-family_detached",
    "mobile_home",
    "multi-family_with_2_-_4_units",
    "multi-family_with_5plus_units",
    "single-family_attached",
]

commercial_building_types = [
    'FullServiceRestaurant',
    'Hospital',
    'LargeHotel',
    'LargeOffice',
    'MediumOffice',
    'Outpatient',
    'PrimarySchool',
    'QuickServiceRestaurant',
    'RetailStandalone',
    'RetailStripmall',
    'SecondarySchool',
    'SmallHotel',
    'SmallOffice',
    'Warehouse',
]


# ---------------- Main Script (Training or Prediction Mode) ----------------
if __name__ == '__main__':
    sector = 'com'
    bad_model_threshold = 0.7
    delete_bad_models = False

    model_type = 'NN'
    model_dir = os.path.join(data_root, 'regression', 'saved_models', sector, model_type)

    counties = spatial_tract_lookup_table['nhgis_2010_county_gisjoin'].unique()

    r2s = []
    for county in counties:
        for building_type in (residential_building_types if sector=='res' else commercial_building_types):
            r2 = get_r2(county, building_type, delete_bad_models=delete_bad_models)
            if r2 is not None:
                r2s.append(r2)

    r2s = pd.concat(r2s)
    r2s.to_csv(os.path.join(model_dir, 'r2_scores.csv'), index=False)


