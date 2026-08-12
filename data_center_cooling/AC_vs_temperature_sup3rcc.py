# -*- coding: utf-8 -*-
"""
Created on Fri Apr 14 10:45:46 2017

@author: ryandrewjones
"""

import pandas as pd
import polars as pl
import datetime as DT
import numpy as np
import time
import pdb
import os
import csv
import random
import geopy.distance
from functools import lru_cache
from pandas.tseries.holiday import get_calendar
from sklearn.linear_model import LinearRegression
import scipy.interpolate as interpolate
from sklearn import ensemble
import pathos
from functools import reduce
import time
import RIO.util
from get_time_zone import get_time_zone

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
spatial_tract_lookup_table = spatial_tract_lookup_table[['nhgis_2010_county_gisjoin', 'county_name', 'state_name', 'weather_file_2018', 'iecc_2012_climate_zone']].drop_duplicates()
spatial_tract_lookup_table['In.Weather File City'] = [weather_file_to_city_dict.get(weather_file, 'No weather file') for weather_file in spatial_tract_lookup_table['weather_file_2018'].values]
spatial_tract_lookup_table['state_climate_zone'] = spatial_tract_lookup_table[['state_name', 'iecc_2012_climate_zone']].agg(', '.join, axis=1)
groups = spatial_tract_lookup_table.groupby('state_climate_zone').groups

output_path = 'intermediate_outputs_sup3rcc'

def read_climate_weather_data(climate_model_folder, lat, lon):
    inside_path = climate_model_folder.replace(r'eer_weather_files_', '')
    path = os.path.join(sup3rcc_location, climate_model_folder, 'files_' + inside_path, f'{inside_path}_{lat}_{lon}.csv')
    df = pl.read_csv(path).to_pandas()
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.set_index('DATE')
    df = df.shift(get_time_zone(lat, lon))
    df = df.fillna(df.shift(-24)).fillna(df.shift(24))
    return df[['dry_temp']]

start_date, end_date = DT.datetime(2000, 1, 1), DT.datetime(2059, 12, 31, 23)
active_dates_index = pd.date_range(start_date, end_date, freq='H')

group_means = {}
for climate_model_folder in climate_model_folders:
    sensitivity_name = climate_model_folder.replace(r'eer_weather_files_', '')
    for group in list(groups.keys()):
        save_location = os.path.join(output_path, climate_model_folder, group+'.csv')
        print('')
        print(climate_model_folder, group)
        btst = time.time()
        spatial_tract_lookup_table_slice = spatial_tract_lookup_table[spatial_tract_lookup_table['state_climate_zone']==group].copy()
        group_total = None
        for i, row in spatial_tract_lookup_table_slice.iterrows():
            county = row['nhgis_2010_county_gisjoin']
            print('    {}'.format(county))
            if pd.isnull(row['weather_file_2018']) or row['weather_file_2018']=='No weather file':
                continue

            # use this for climate model data
            lat = weather_file_to_city_dict['In.Weather File Latitude'][row['weather_file_2018']]
            lon = weather_file_to_city_dict['In.Weather File Longitude'][row['weather_file_2018']]
            try:
                temp = read_climate_weather_data(climate_model_folder, lat, lon)
            except FileNotFoundError:
                print(f'No climate data found for {county} at {lat}, {lon} in {climate_model_folder} - skipping')
                continue

            # this cop curve is based on the heating curve and the temperature lift required.
            temp['cop'] = (4.2854 - 0.0497 * (temp['dry_temp'] - 12.7778)).clip(1, 7)
            temp['value'] = (1 / temp['cop'])*1.59988 - 0.15482
            temp = temp[['value']]

            if group_total is None:
                group_total = temp
            else:
                group_total += temp

        if group_total is None:
            print ('No data for group:', group)
            continue
        group_total = group_total / len(spatial_tract_lookup_table_slice) * 10000
        group_total = group_total.round()
        group_total = group_total.astype(int)
        group_means[(group, climate_model_folder)] = group_total.mean().mean()
        group_total = group_total.reindex(active_dates_index)
        # replace missing leap year days with the day prior
        group_total = group_total.fillna(group_total.shift(24))
        group_total.index.name = 'weather_datetime'
        if not os.path.isdir(os.path.join(output_path, climate_model_folder)):
            os.makedirs(os.path.join(output_path, climate_model_folder))
        group_total.to_csv(save_location)

group_means = pd.DataFrame(list(group_means.values()), index=list(group_means.keys()), columns=['value'])
group_means.to_csv('group_means.csv')