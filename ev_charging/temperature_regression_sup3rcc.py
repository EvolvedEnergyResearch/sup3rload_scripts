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

county_households = pd.read_csv('county_households.csv')
county_households = county_households.set_index('resstock_county_id')
county_households = county_households.squeeze().to_dict()

ev_behavior = 'immediate_slow_as_possible'

output_path = os.path.join('regression_outputs_sup3rcc', ev_behavior)

def flatten_list(list_to_flatten):
    """Returns a list with sublists removed"""
    return [item for sublist in list_to_flatten for item in sublist]

def read_climate_weather_data(climate_model_folder, lat, lon):
    inside_path = climate_model_folder.replace(r'eer_weather_files_', '')
    path = os.path.join(sup3rcc_location, climate_model_folder, 'files_' + inside_path, f'{inside_path}_{lat}_{lon}.csv')
    df = pl.read_csv(path).to_pandas()
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.set_index('DATE')
    df = df.shift(get_time_zone(lat, lon))
    df = df.fillna(df.shift(-24)).fillna(df.shift(24))
    return df[['dry_temp']]

groups = spatial_tract_lookup_table.groupby('state_climate_zone').groups

ev_charging_downloads = os.path.join('ev_profile_downloads', ev_behavior)
ev_charge_profile = []
temperatures = []
for ev_charging_file in os.listdir(ev_charging_downloads):
    ev_charge = pd.read_csv(os.path.join(ev_charging_downloads, ev_charging_file))
    values = ev_charge.values
    temperatures.append(float(values[2][0].split(',')[-4]))
    hours = flatten_list([[h]*4 for h in range(24)])
    weekday = [[float(item) for item in row[0].split(',')] for row in values[5:16:2]]
    weekday_labels = [row[0] for row in values[4:15:2]]
    weekday_df = pd.DataFrame(weekday, columns=hours, index=weekday_labels)
    weekend = [[float(item) for item in row[0].split(',')] for row in values[18::2]]
    weekend_labels = [row[0] for row in values[17::2]]
    weekend_df = pd.DataFrame(weekend, columns=hours, index=weekend_labels)
    df = pd.concat((weekday_df, weekend_df), keys=['workday', 'non-workday'], names=['day_type'])
    df = df.stack()
    df.index.names = ['day_type', 'charge_type', 'hour']
    df = df.groupby(level=df.index.names).mean().to_frame()
    df.columns = ['value']
    ev_charge_profile.append(df)

ev_charge_profile = pd.concat(ev_charge_profile, keys=temperatures, names=['temperature']).sort_index()

Residential = RIO.util.remove_df_levels(ev_charge_profile.loc[RIO.util.level_specific_indexer(ev_charge_profile, ['charge_type'], [['home_l1', 'home_l2']])], 'charge_type')
Commercial = RIO.util.remove_df_levels(ev_charge_profile.loc[RIO.util.level_specific_indexer(ev_charge_profile, ['charge_type'], [['public_l2', 'public_l3', 'work_l1', 'work_l2']])], 'charge_type')
Productive = RIO.util.remove_df_levels(ev_charge_profile.loc[RIO.util.level_specific_indexer(ev_charge_profile, ['charge_type'], [['work_l1', 'work_l2']])], 'charge_type')

ev_charge_profile = pd.concat([Residential, Commercial, Productive], keys=['Residential', 'Commercial', 'Productive'], names=['dispatch_feeder']).sort_index()

ev_charge_profile = ev_charge_profile.squeeze().unstack(['dispatch_feeder', 'hour']) / 100000.

ev_charge_profile_workday = ev_charge_profile.xs('workday', level='day_type')
ev_charge_profile_nonworkday = ev_charge_profile.xs('non-workday', level='day_type')

def interpolator(x, y, z):
    x_tile = np.tile(x, len(y)).flatten()
    y_tile = np.array([[y_] * len(x) for y_ in y]).flatten()
    points = list(zip(x_tile, y_tile))
    f = interpolate.LinearNDInterpolator(points, z.flatten())
    return f

column_range = range(len(ev_charge_profile_workday.columns))
f_workday = interpolator(column_range, ev_charge_profile_workday.index.values, ev_charge_profile_workday.values)
f_nonworkday = interpolator(column_range, ev_charge_profile_nonworkday.index.values, ev_charge_profile_nonworkday.values)

start_date, end_date = DT.datetime(2000, 1, 1), DT.datetime(2059, 12, 31, 23)
active_dates_index = pd.date_range(start_date, end_date, freq='H')
business_days = pd.bdate_range(min(active_dates_index).date(), max(active_dates_index).date())
day_types = np.array(['workday' if str(date.date()) in business_days else 'non-workday' for date in active_dates_index])

monthly_travel_adjustments = {
1: 0.9096,
2: 0.8589,
3: 1.0134,
4: 1.0231,
5: 1.0588,
6: 1.0514,
7: 1.0741,
8: 1.066,
9: 0.9777,
10: 1.0355,
11: 0.9544,
12: 0.977,
}

county_means = {}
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
            county = row['county_name']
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

            if len(temp) != len(active_dates_index):
                temp = temp.reindex(active_dates_index)
                # replace missing leap year days with the day prior
                temp = temp.fillna(temp.shift(24))

            temp['date'] = temp.index.date
            temp['day_type'] = day_types
            mean_temp = temp.groupby(['date', 'day_type']).mean()

            county_charging = []
            for i, day in mean_temp.iterrows():
                fun = f_workday if day.name[-1] == 'workday' else f_nonworkday
                mta = monthly_travel_adjustments[day.name[0].month]
                temperature = max(min(day.values[0], 40), -20)
                county_charging.append(fun(column_range, temperature))
            county_charging = pd.DataFrame(county_charging, columns=ev_charge_profile_workday.columns, index=mean_temp.index.get_level_values('date'))
            county_means[row['nhgis_2010_county_gisjoin']] = county_charging.loc[:,'Residential'].mean().mean()
            county_charging *= county_households.get(county, 5000)
            if group_total is None:
                group_total = county_charging
            else:
                group_total += county_charging

        if group_total is None:
            continue

        group_total = group_total.round()
        group_total = group_total.astype(int)
        group_total = group_total.stack('hour').sort_index()
        group_total['weather_datetime'] = active_dates_index
        group_total = group_total.reset_index()[['Commercial', 'Productive', 'Residential', 'weather_datetime']]
        group_total = group_total.set_index('weather_datetime')
        if not os.path.isdir(os.path.join(output_path, climate_model_folder)):
            os.makedirs(os.path.join(output_path, climate_model_folder))
        group_total.to_csv(save_location)

county_means = pd.DataFrame(list(county_means.values()), index=list(county_means.keys()), columns=['value'])
county_means.to_csv('county_means.csv')