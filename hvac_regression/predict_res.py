# -*- coding: utf-8 -*-
import pdb
import pandas as pd
import polars as pl
import numpy as np
import time
import os
from functools import reduce
from sympy.core.random import shuffle
from get_time_zone import get_time_zone
from train_res import format_training_data, add_calendar_attributes, HVACRegressionTrainer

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

# Site-specific data roots (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'

directory1 = os.path.join(data_root, 'noaa weather data')
building_weather_locations = pd.read_csv(os.path.join(directory1, 'matched_weather_locations.csv'))
weather_file_to_city = building_weather_locations[['In.Weather File 2018', 'In.Weather File City', 'In.Weather File Latitude', 'In.Weather File Longitude']].drop_duplicates()
weather_file_to_city = weather_file_to_city.set_index('In.Weather File 2018')
weather_file_to_city_dict = weather_file_to_city.squeeze().to_dict()
building_weather_locations = building_weather_locations[['In.Weather File 2018', 'matches']].drop_duplicates()
building_weather_locations = building_weather_locations.set_index('In.Weather File 2018')

sup3rcc_location = r'PATH_TO\EER_Sup3rCC_Weather'
climate_model_folders = [folder for folder in os.listdir(sup3rcc_location) if os.path.isdir(os.path.join(sup3rcc_location, folder))]

directory2 = os.path.join(data_root, 'nrel_building_simulations')
spatial_tract_lookup_table = pd.read_csv(os.path.join(directory2, 'spatial_tract_lookup_table_res.csv'))
spatial_tract_lookup_table = spatial_tract_lookup_table[['nhgis_2010_county_gisjoin', 'state_name', 'weather_file_2018', 'iecc_2012_climate_zone']].drop_duplicates()
spatial_tract_lookup_table['In.Weather File City'] = [weather_file_to_city_dict.get(weather_file, 'No weather file') for weather_file in spatial_tract_lookup_table['weather_file_2018'].values]
spatial_tract_lookup_table['state_climate_zone'] = spatial_tract_lookup_table[['state_name', 'iecc_2012_climate_zone']].agg(', '.join, axis=1)

output_path = os.path.join(data_root, 'regression', 'outputs')

cop_dir = os.path.join(data_root, 'regression')
heat_pump_cop_f = pd.read_csv(os.path.join(cop_dir, '2025-04_heat_pump_cop_curve.csv'), skiprows=1)  # comes in in F
heat_pump_cop = heat_pump_cop_f.copy()
heat_pump_cop['drybulb'] = ((heat_pump_cop['drybulb'] - 32) * 5 / 9. * 10).round(0).astype(int)
heat_pump_cop = heat_pump_cop.set_index('drybulb')
reindex_range = range(min(heat_pump_cop.index), max(heat_pump_cop.index) + 1)
heat_pump_cop = heat_pump_cop.reindex(reindex_range).interpolate(method='linear')

# ---------------- Prediction Function (Using Saved Models) ----------------

def read_climate_weather_data(climate_model_folder, lat, lon):
    inside_path = climate_model_folder.replace(r'eer_weather_files_', '')
    path = os.path.join(sup3rcc_location, climate_model_folder, 'files_' + inside_path, f'{inside_path}_{lat}_{lon}.csv')
    df = pl.read_csv(path).to_pandas()
    df['DATE'] = pd.to_datetime(df['DATE'])

    # put the df in local time (comes in UTC)
    df = df.set_index('DATE')
    df = df.shift(get_time_zone(lat, lon))
    df = df.fillna(df.shift(-24)).fillna(df.shift(24))
    df = df.reset_index()

    df = format_training_data(df)
    df = add_calendar_attributes(df, df.index)
    return df

def load_model(read_geo, building_type):
    """
    Load the model for the given county and building type.
    """
    model_file = os.path.join(model_dir, 'model_{}_{}.pkl.gz'.format(building_type, read_geo))
    if not os.path.isfile(model_file):
        print("Model file for {} not found.".format(model_file))
        return None
    model = HVACRegressionTrainer.load_model(model_file)
    return model

def add_utility_factor_rows(utility_factor, county_row, building_type, col, weighting, tech_name='NA', temp_threshold_c='NA', values=0):
    utility_factor.append(['mean_service', building_type, weighting, col, tech_name, temp_threshold_c, county_row['state_name'], county_row['weather_file_2018'], county_row['nhgis_2010_county_gisjoin'], np.mean(values)])
    utility_factor.append(['max_service', building_type, weighting, col, tech_name, temp_threshold_c, county_row['state_name'], county_row['weather_file_2018'], county_row['nhgis_2010_county_gisjoin'], np.max(values)])
    utility_factor.append(['99.5_percentile_service', building_type, weighting, col, tech_name, temp_threshold_c, county_row['state_name'], county_row['weather_file_2018'], county_row['nhgis_2010_county_gisjoin'], np.percentile(values, 99.5)])
    return utility_factor

def add_weighted_average_cop(utility_factor, county_row, building_type, col, weighting, tech_name, temp_threshold_c, weighted_average_cop):
    utility_factor.append(['weighted COP', building_type, weighting, col, tech_name, temp_threshold_c, county_row['state_name'], county_row['weather_file_2018'], county_row['nhgis_2010_county_gisjoin'], weighted_average_cop])
    return utility_factor

def predict_for_county(county_row, building_type, heat_pump_cop, climate_model_folder):
    """
    For a given county (from spatial_tract_lookup_table row), load its predictor weather data,
    run predictions using the loaded model, and compute utility factors (including heat pump adjustments).
    """
    if county_row['weather_file_2018'] == 'No weather file':
        return None, None
    model = load_model(county_row[model_geography], building_type)
    if model is None or model.features is None:
        return None, None

    # use this for climate model data
    lat = weather_file_to_city_dict['In.Weather File Latitude'][county_row['weather_file_2018']]
    lon = weather_file_to_city_dict['In.Weather File Longitude'][county_row['weather_file_2018']]
    x_hat = read_climate_weather_data(climate_model_folder, lat, lon)

    # Subset x_hat to the features used in training
    x_hat = x_hat[model.features]
    weighting = county_weights.get(('2018', county_row['nhgis_2010_county_gisjoin'], residential_building_types_lookup[building_type]), 10)
    result_df = pd.DataFrame(index=x_hat.index)
    result_df['building_type'] = building_type
    result_df = result_df.set_index(['building_type'], append=True)
    utility_factor = []
    # For each target variable, predict and construct result DataFrame
    for col in model.models:
        y_hat = model.predict(x_hat.values, col) * weighting
        result_df[col] = y_hat
        utility_factor = add_utility_factor_rows(utility_factor, county_row, building_type, col, weighting, tech_name='NA', temp_threshold_c='NA', values=result_df[col].values)

        # For heating, compute heat pump adjustments
        if col == 'out.load.heating.energy_delivered.kbtu':
            dry_temp_adjusted = [int(np.round(temp * 10, 0)) for temp in x_hat['dry_temp'].values]
            heat_values = result_df[col].values
            for hp_sens in heat_pump_cop.columns:
                if hp_sens == 'low tech':
                    temp_threshold_f = 32
                elif hp_sens == 'standard tech [d]':
                    temp_threshold_f = 5
                elif hp_sens == 'advanced tech':
                    temp_threshold_f = -13
                else:
                    raise ValueError('unknown heat pump type {}'.format(hp_sens))
                temp_threshold_c = (temp_threshold_f - 32) * 5 / 9

                hourly_cop = np.array([heat_pump_cop.loc[temp, hp_sens] for temp in dry_temp_adjusted])
                tech_type = 'heat_pump {}'.format(hp_sens)
                result_df[tech_type] = heat_values / hourly_cop
                utility_factor = add_weighted_average_cop(utility_factor, county_row, building_type, col, weighting, tech_type, temp_threshold_c, np.sum(hourly_cop * heat_values) / np.sum(heat_values))

                elect_temp_screen = np.array([1 if temp >= temp_threshold_c else 0 for temp in x_hat['dry_temp'].values])
                fuel_temp_screen = np.array([1 if temp < temp_threshold_c else 0 for temp in x_hat['dry_temp'].values])
                hybrid_elect_name = '{} {}f electric [d]'.format(tech_type.replace('[d]', '').rstrip(), temp_threshold_f) if '[d]' in tech_type else '{} {}f electric'.format(tech_type, temp_threshold_f)
                fuel_elect_name = '{} {}f fuel [d]'.format(tech_type.replace('[d]', '').rstrip(), temp_threshold_f) if '[d]' in tech_type else '{} {}f fuel'.format(tech_type, temp_threshold_f)
                utility_factor = add_utility_factor_rows(utility_factor, county_row, building_type, col, weighting, tech_name=hybrid_elect_name, temp_threshold_c=temp_threshold_c, values=heat_values * elect_temp_screen)
                utility_factor = add_utility_factor_rows(utility_factor, county_row, building_type, col, weighting, tech_name=fuel_elect_name, temp_threshold_c=temp_threshold_c, values=heat_values * fuel_temp_screen)
                result_df[hybrid_elect_name] = result_df[tech_type].values * elect_temp_screen
                result_df[fuel_elect_name] = heat_values * fuel_temp_screen
                utility_factor = add_weighted_average_cop(utility_factor, county_row, building_type, col, weighting, hybrid_elect_name, temp_threshold_c, np.sum(hourly_cop * heat_values * elect_temp_screen) / np.sum(heat_values * elect_temp_screen))

    return result_df, utility_factor

def is_processed(group, building_output_dir):
    return os.path.isfile(os.path.join(building_output_dir, group + '.csv.gz'))

# ---------------- Global Variables (as in original script) ----------------
multiprocess = False
training_weather_years = ['2018', 'tmy3']

residential_building_types = [
    "single-family_detached",
    "mobile_home",
    "multi-family_with_2_-_4_units",
    "multi-family_with_5plus_units",
    "single-family_attached",
]

residential_building_types_lookup = {
    "mobile_home": "Mobile Home",
    "multi-family_with_2_-_4_units": "Multi-Family with 2 - 4 Units",
    "multi-family_with_5plus_units": "Multi-Family with 5+ Units",
    "single-family_attached": "Single-Family Attached",
    "single-family_detached": "Single-Family Detached",
}

county_weights = []
for training_weather_year in training_weather_years:
    folder = 'resstock_amy2018_release_2' if training_weather_year == '2018' else 'resstock_tmy3_release_2'
    path_load = os.path.join(directory2, 'processed_data', 'county', f"{folder}-county_weights.csv")
    df = pl.read_csv(path_load).to_pandas()
    df['training_weather_year'] = training_weather_year
    county_weights.append(df)
county_weights = pd.concat(county_weights)
county_weights = county_weights.set_index(['training_weather_year', 'in.county', 'in.geometry_building_type_recs']).sort_index()
county_weights = county_weights.squeeze().to_dict()

# ---------------- Main Script (Training or Prediction Mode) ----------------
if __name__ == '__main__':
    model_type = 'NN'
    model_dir = os.path.join(data_root, 'regression', 'saved_models', 'res', model_type)
    model_geography = 'nhgis_2010_county_gisjoin'
    groups = spatial_tract_lookup_table['state_climate_zone'].unique()
    shuffle(groups)
    shuffle(climate_model_folders)
    shuffle(residential_building_types)
    for climate_model_folder in climate_model_folders:
        sensitivity_name = climate_model_folder.replace(r'eer_weather_files_', '')
        for group in groups:
            for building_type in residential_building_types:
                building_output_dir = os.path.join(output_path, 'res', model_geography, building_type, sensitivity_name)
                os.makedirs(building_output_dir, exist_ok=True)
                if is_processed(group, building_output_dir):
                    print("Already processed group: {}, {}, {}".format(building_type, group, sensitivity_name))
                    continue
                print("Processing group: {}, {}, {}".format(building_type, group, sensitivity_name))
                btst = time.time()
                spatial_slice = spatial_tract_lookup_table[spatial_tract_lookup_table['state_climate_zone'] == group].copy()
                spatial_slice = spatial_slice.sort_values(model_geography)
                spatial_slice['building_type'] = building_type

                result_dfs_list = []
                utility_factors = []
                # Process each county in the group
                for idx, row in spatial_slice.iterrows():
                    result_df, utility_factor = predict_for_county(row, building_type, heat_pump_cop, climate_model_folder)
                    if result_df is not None:
                        result_dfs_list.append(result_df)
                        utility_factors.append(pd.DataFrame(utility_factor, columns=['calculation_type', 'building_type', 'weight', 'profile_type', 'tech', 'temp_c', 'state', 'weather_file_2018', 'county', 'value']))
                if result_dfs_list:
                    # sum all the result_dfs_list together
                    combined_df = reduce(lambda x, y: x.add(y, fill_value=0), result_dfs_list)
                    combined_df['sensitivity'] = sensitivity_name
                    save_location = os.path.join(building_output_dir, group + '.csv.gz')
                    combined_df.round(1).to_csv(save_location, compression='gzip')
                    pd.concat(utility_factors).to_csv(os.path.join(building_output_dir, f'{group}_utility_factors.csv'), index=False)
                print("Group processing time:", time.time() - btst)

