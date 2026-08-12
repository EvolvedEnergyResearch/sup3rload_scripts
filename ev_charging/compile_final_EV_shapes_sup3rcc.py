# -*- coding: utf-8 -*-
"""
Created on Fri Apr 14 10:45:46 2017

@author: ryandrewjones
"""

import pandas as pd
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
from sklearn import ensemble
import pathos
from functools import reduce
import time

def adjust_read_gau(read_gau):
    if read_gau == 'Alaska, 7B':
        read_gau = 'North Dakota, 7A'
    elif read_gau == 'Alaska, 8B':
        read_gau = 'North Dakota, 7A'
    elif read_gau == 'Hawaii, 1A':
        read_gau = 'Florida, 1A'
    elif read_gau == 'Puerto Rico, 1A':
        read_gau = 'Florida, 1A'
    elif read_gau == 'quebec, 7A':
        read_gau = 'Maine, 7A'
    elif read_gau == 'Texas, 4A':
        read_gau = 'Texas, 4B'
    elif read_gau == 'Wyoming, 7A':
        read_gau = 'Wyoming, 7B'
    return read_gau

path = os.getcwd()
state_climate_geographies = pd.read_csv('ep_climate_state_geographies.csv')
gaus = state_climate_geographies['gau'].values

ev_behavior = 'immediate_slow_as_possible'

sup3rcc_location = r'PATH_TO\EER_Sup3rCC_Weather'
climate_model_folders = [folder for folder in os.listdir(sup3rcc_location) if os.path.isdir(os.path.join(sup3rcc_location, folder))]


for climate_model_folder in climate_model_folders:
    sensitivity_name = climate_model_folder.replace(r'eer_weather_files_', '')

    dfs_gaus = []
    for gau in gaus:
        print(gau)
        read_gau = adjust_read_gau(gau[:-3] + ',' + gau[-3:])
        read_path = os.path.join(path, 'regression_outputs_sup3rcc', ev_behavior, climate_model_folder, read_gau + '.csv')
        if os.path.isfile(read_path):
            df = pd.read_csv(read_path)
            df['weather_datetime'] = pd.to_datetime(df['weather_datetime'])
            df = df.set_index('weather_datetime')
            dfs_gaus.append(df)
        else:
            print(read_path)

    dfs_gaus = pd.concat(dfs_gaus, keys=gaus, names=['gau'])
    dfs_gaus = dfs_gaus.groupby(level='gau').transform(lambda x: x / x.sum()) * 15 * 1e8
    dfs_gaus = dfs_gaus.round(0)
    dfs_gaus = dfs_gaus.astype(int)


    for year in range(2000, 2060):
        print(year)
        slice = dfs_gaus[dfs_gaus.index.get_level_values('weather_datetime').year==year].copy()
        slice.columns.name = 'dispatch_feeder'

        slice = slice.stack().to_frame()
        slice.columns = ['value']
        slice = slice.reorder_levels(['gau', 'dispatch_feeder', 'weather_datetime']).sort_index()
        slice['sensitivity'] = sensitivity_name

        temp_path = os.path.join(path, 'final_for_ep_database_sup3rcc', f'EV_{ev_behavior}.csvd')
        if not os.path.exists(temp_path):
            os.makedirs(temp_path)

        slice.to_csv(os.path.join(temp_path, '{}_{}.csv.gz'.format(year, sensitivity_name)), compression='gzip')

