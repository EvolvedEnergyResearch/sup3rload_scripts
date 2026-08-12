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
from sklearn import ensemble
import pathos
from functools import reduce
import time

def adjust_read_gau(read_gau, sector):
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

# Site-specific data root (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'

directory2 = os.path.join(data_root, 'nrel_building_simulations')
spatial_tract_lookup_table = pd.read_csv(os.path.join(directory2, 'spatial_tract_lookup_table_res.csv'))
spatial_tract_lookup_table = spatial_tract_lookup_table[['nhgis_2010_county_gisjoin', 'state_name', 'weather_file_2018', 'iecc_2012_climate_zone']].drop_duplicates()
spatial_tract_lookup_table['state_climate_zone'] = spatial_tract_lookup_table[['state_name', 'iecc_2012_climate_zone']].agg(', '.join, axis=1)
groups = spatial_tract_lookup_table.groupby('state_climate_zone').groups

output_path = os.path.join(data_root, 'regression')

state_climate_geographies = pd.read_csv('ep_climate_state_geographies.csv')
gaus = state_climate_geographies['gau'].values

profiles_to_save = {
'out.load.cooling.energy_delivered.kbtu': {'master_folder':'general_space_cooling', 'sensitivity':None, 'final_energy':None},
'out.load.heating.energy_delivered.kbtu': {'master_folder':'general_space_heating', 'sensitivity':None, 'final_energy':None},
'heat_pump low tech': {'master_folder':'heatpump', 'sensitivity':'lowtech', 'final_energy':None},
'heat_pump low tech 32f electric': {'master_folder':'hybrid_heatpump_lowtech32f', 'sensitivity':None, 'final_energy':'electricity'},
'heat_pump low tech 32f fuel': {'master_folder':'hybrid_heatpump_lowtech32f', 'sensitivity':None, 'final_energy':'rest'},
'heat_pump standard tech [d]': {'master_folder':'heatpump', 'sensitivity':'standard [d]', 'final_energy':None},
'heat_pump standard tech 5f electric [d]': {'master_folder':'hybrid_heatpump_standard5f', 'sensitivity':None, 'final_energy':'electricity'},
'heat_pump standard tech 5f fuel [d]': {'master_folder':'hybrid_heatpump_standard5f', 'sensitivity':None, 'final_energy':'rest'},
'heat_pump advanced tech': {'master_folder':'heatpump', 'sensitivity':'hightech', 'final_energy':None},
'heat_pump advanced tech -13f electric': {'master_folder':'hybrid_heatpump_hightech-13f', 'sensitivity':None, 'final_energy':'electricity'},
'heat_pump advanced tech -13f fuel': {'master_folder':'hybrid_heatpump_hightech-13f', 'sensitivity':None, 'final_energy':'rest'},
}


for sector in ['com']:
    model_geo = 'nhgis_county_gisjoin' if sector == 'com' else 'nhgis_2010_county_gisjoin'
    building_types = [folder for folder in os.listdir(os.path.join(output_path, 'outputs', sector, model_geo)) if not folder.endswith('.csv')]
    dfs_gaus, utility_factors = [], []
    for gau in gaus:
        print ('Processing:', gau)
        read_gau = adjust_read_gau(gau[:-3] + ',' + gau[-3:], sector)
        dfs = []
        for building_type in building_types:
            climate_models = [folder for folder in os.listdir(os.path.join(output_path, 'outputs', sector, model_geo, building_type)) if not folder.endswith('.csv')]
            for climate_model in climate_models:
                read_path = os.path.join(output_path, 'outputs', sector, model_geo, building_type, climate_model, read_gau+'.csv.gz')
                if not os.path.isfile(read_path):
                    print('File not found:', read_path)
                    continue
                try:
                    df = pl.read_csv(read_path).to_pandas()
                except:
                    os.remove(read_path)
                    print('Error reading:', read_path)
                    continue
                if len(df) == 0:
                    continue
                df = df.rename(columns={'DATE': 'weather_datetime'})
                df['weather_datetime'] = pd.to_datetime(df['weather_datetime'])
                df = df.set_index(['weather_datetime', 'sensitivity'])
                del df['building_type']
                dfs.append(df)
        dfs = reduce(lambda x, y: x.add(y, fill_value=0), dfs)
        dfs_gaus.append(dfs)
    dfs_gaus = pd.concat(dfs_gaus, keys=gaus, names=['gau'])
    dfs_gaus = dfs_gaus.round(0)
    dfs_gaus = dfs_gaus.astype(int)

    temp_path = os.path.join(output_path, 'final_for_ep_database_sup3rcc')
    os.makedirs(temp_path, exist_ok=True)

    for year in range(2000, 2060):
        print ('Outputting:', year)
        slice = dfs_gaus[dfs_gaus.index.get_level_values('weather_datetime').year==year]

        for column in slice.columns:
            df = slice[column].to_frame().copy()
            df.columns = ['value']
            try:
                master_folder = sector + '_' + profiles_to_save[column]['master_folder']
            except:
                pdb.set_trace()
            file_name = str(year)
            if profiles_to_save[column]['final_energy']:
                df['final_energy'] = profiles_to_save[column]['final_energy']
                file_name += '_'+profiles_to_save[column]['final_energy']
            if profiles_to_save[column]['sensitivity']:
                df = df.reset_index('sensitivity')
                df['sensitivity'] = df['sensitivity'] + '-' + profiles_to_save[column]['sensitivity']
                file_name += '_' + profiles_to_save[column]['sensitivity'].replace(' [d]', '')

            temp_path = os.path.join(output_path, 'final_for_ep_database_sup3rcc', master_folder+'.csvd')
            if not os.path.exists(temp_path):
                os.makedirs(temp_path)

            df.to_csv(os.path.join(temp_path, file_name+'.csv.gz'), compression='gzip')

