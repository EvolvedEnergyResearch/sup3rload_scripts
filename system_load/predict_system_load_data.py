# -*- coding: utf-8 -*-
import pdb
import pandas as pd
import polars as pl
import numpy as np
import os
from train_system_load_data import format_training_data, add_calendar_attributes, LoadRegressionTrainer

# ---------------- Global Settings and Directory Setup ----------------
weather_column_mapping = {
    'date_time': 'DATE',
    'Dry Bulb Temperature [°C]': 'dry_temp',
    'Relative Humidity [%]': 'relative_humidity',
    'Wind Speed [m/s]': 'wind_speed',
    'Wind Direction [Deg]': 'wind_direction',
    'Global Horizontal Radiation [W/m2]': 'GHI',
    'Direct Normal Radiation [W/m2]': 'DNI',
    'Diffuse Horizontal Radiation [W/m2]': 'DHI',
}

# ---------------- Prediction Function (Using Saved Models) ----------------


def read_climate_weather_data(climate_model_folder, lat, lon):
    inside_path = climate_model_folder.replace(r'eer_weather_files_', '')
    path = os.path.join(sup3rcc_location, climate_model_folder, 'files_' + inside_path, f'{inside_path}_{lat}_{lon}.csv')
    df = pl.read_csv(path).to_pandas()
    df['DATE'] = pd.to_datetime(df['DATE'])

    # put the df in eastern standard time (comes in UTC)
    df = df.set_index('DATE')
    df = df.shift(-5)
    df = df.fillna(df.shift(-24)).fillna(df.shift(24))
    df = df.reset_index()

    df = format_training_data(df)
    return df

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

def predict_for_gau(gau, climate_model_folder):
    """
    For a given county (from spatial_tract_lookup_table row), load its predictor weather data,
    run predictions using the loaded model, and compute utility factors (including heat pump adjustments).
    """
    model = load_model(gau)
    if model is None or model.features is None:
        return None
    print('Loaded model for {}'.format(gau))

    dfs = []
    for match in model.matches:
        # use this for climate model data
        lat = weather_locations_dict['In.Weather File Latitude'][match]
        lon = weather_locations_dict['In.Weather File Longitude'][match]
        climate_data = read_climate_weather_data(climate_model_folder, lat, lon)
        climate_data.columns = [col + '__' + str(match) for col in climate_data.columns]
        dfs.append(climate_data)
    x_hat = pd.concat(dfs, axis=1)
    x_hat = add_calendar_attributes(x_hat, x_hat.index)

    # Subset x_hat to the features used in training
    x_hat = x_hat[model.features]

    result_df = pd.DataFrame(index=x_hat.index)
    # For each target variable, predict and construct result DataFrame
    for col in model.models:
        y_hat = model.predict(x_hat, col)
        result_df[col] = y_hat

    return result_df

# ---------------- Global Variables (as in original script) ----------------
multiprocess = False

# Site-specific data roots (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'
system_load_root = r'PATH_TO\system_load_data'
ep_db_root = r'PATH_TO\ep_db_us_2023'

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
reeds_load = reeds_load[reeds_load['weather_datetime'].dt.year.isin([2016, 2017, 2018, 2019, 2022, 2023])]
reeds_load = reeds_load.set_index(['gau', 'weather_datetime'])
gaus = reeds_load.index.get_level_values('gau').unique().tolist()

output_path = os.path.join(system_load_root, 'energypathways_database', 'system_load_sup3rcc.csvd')
if not os.path.exists(output_path):
    os.makedirs(output_path)

# ---------------- Main Script (Training or Prediction Mode) ----------------
if __name__ == '__main__':
    model_type = 'NN'
    model_dir = os.path.join(system_load_root, model_type)

    for climate_model_folder in climate_model_folders:
        sensitivity_name = climate_model_folder.replace(r'eer_weather_files_', '')
        dfs = []
        for i, gau in enumerate(gaus):
            result_df = predict_for_gau(gau, climate_model_folder)
            if result_df is None:
                continue
            print(f'Finished predictions for {gau} under {sensitivity_name}')
            result_df['gau'] = gau
            result_df['sensitivity'] = sensitivity_name
            result_df = result_df.set_index(['gau', 'sensitivity'], append=True)
            result_df.index.names = ['weather_datetime', 'gau', 'sensitivity']
            save_location = os.path.join(output_path, f'{gau}_{sensitivity_name}.csv.gz')
            result_df.round(1).to_csv(save_location, compression='gzip')
            dfs.append(result_df)
        results = pd.concat(dfs)
        save_location = os.path.join(output_path, f'reeds_load_{sensitivity_name}.csv.gz')
        results.round(1).to_csv(save_location, compression='gzip')

