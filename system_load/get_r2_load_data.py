# -*- coding: utf-8 -*-
import pdb
import pandas as pd
import os
from train_system_load_data import format_training_data, add_calendar_attributes, LoadRegressionTrainer

# ---------------- Global Settings and Directory Setup ----------------

# Site-specific data roots (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'
system_load_root = r'PATH_TO\system_load_data'
ep_db_root = r'PATH_TO\ep_db_us_2023'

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


def load_model(gau):
    """
    Load the model for the given county and building type.
    """
    model_file = os.path.join(model_dir, 'model_{}.pkl.gz'.format(gau))
    if not os.path.isfile(model_file):
        print("Model file for {} not found.".format(model_file))
        return None
    model = LoadRegressionTrainer.load_model(model_file)
    return model


def get_r2(gau, delete_bad_models=False):
    """
    For a given county (from spatial_tract_lookup_table row), load its predictor weather data,
    run predictions using the loaded model, and compute utility factors (including heat pump adjustments).
    """
    model = load_model(gau)
    if model is None or model.features is None:
        return None
    r2 = pd.DataFrame([list(model.r2_score.values())], columns=list(model.r2_score.keys()))
    r2['gau'] = gau

    if delete_bad_models:
        if (r2[model.r2_score.keys()]<bad_model_threshold).any().any():
            print(f"Deleting model for {gau} due to low R2")
            os.remove(os.path.join(model_dir, 'model_{}.pkl.gz'.format(gau)))
    return r2

# ---------------- Global Variables (as in original script) ----------------

multiprocess = False

directory1 = os.path.join(data_root, 'noaa weather data')
weather_locations = pd.read_csv(os.path.join(directory1, 'matched_weather_locations_2016_2023.csv'))
weather_locations = weather_locations[['matches', 'In.Weather File Latitude', 'In.Weather File Longitude']].drop_duplicates()
weather_locations = weather_locations.set_index('matches')
weather_locations_dict = weather_locations.squeeze().to_dict()

sup3rcc_location = r'PATH_TO\EER_Sup3rCC_Weather'
climate_model_folders = [folder for folder in os.listdir(sup3rcc_location) if os.path.isdir(os.path.join(sup3rcc_location, folder))]

reeds_load_data_path = os.path.join(ep_db_root, 'database', 'ShapeData', 'ReEDS_load_data_2007-2023_detrended.csv.gz')
reeds_load = pd.read_csv(reeds_load_data_path)
reeds_load['weather_datetime'] = pd.to_datetime(reeds_load['weather_datetime'])
reeds_load = reeds_load.set_index(['gau', 'weather_datetime'])
gaus = reeds_load.index.get_level_values('gau').unique().tolist()


# ---------------- Main Script (Training or Prediction Mode) ----------------
if __name__ == '__main__':
    bad_model_threshold = 0.85
    delete_bad_models = True

    model_type = 'NN'
    model_dir = os.path.join(system_load_root, model_type)

    counties = spatial_tract_lookup_table['nhgis_2010_county_gisjoin'].unique()

    r2s = []
    for i, gau in enumerate(gaus):
        r2 = get_r2(gau, delete_bad_models=delete_bad_models)
        if r2 is not None:
            r2s.append(r2)

    r2s = pd.concat(r2s)
    r2s.to_csv(os.path.join(model_dir, 'r2_scores.csv'), index=False)


