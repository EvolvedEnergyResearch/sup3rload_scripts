# -*- coding: utf-8 -*-
"""
Refactored HVAC regression script
"""
import pdb
from scipy.special import erfc
import pandas as pd
import polars as pl
import numpy as np
import os
import ml_models
import pickle
import gzip
import keras
from sklearn.metrics import r2_score
from sympy.core.random import shuffle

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

# Site-specific data root (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'

directory1 = os.path.join(data_root, 'noaa weather data')
building_weather_locations = pd.read_csv(os.path.join(directory1, 'matched_weather_locations.csv'))
weather_file_to_city = building_weather_locations[['In.Weather File 2018', 'In.Weather File City']].drop_duplicates()
weather_file_to_city = weather_file_to_city.set_index('In.Weather File 2018')
weather_file_to_city_dict = weather_file_to_city.squeeze().to_dict()
building_weather_locations = building_weather_locations[['In.Weather File 2018', 'matches']].drop_duplicates()
building_weather_locations = building_weather_locations.set_index('In.Weather File 2018')

directory2 = os.path.join(data_root, 'nrel_building_simulations')
spatial_tract_lookup_table = pd.read_csv(os.path.join(directory2, 'spatial_tract_lookup_table_com.csv'))
spatial_tract_lookup_table = spatial_tract_lookup_table[['nhgis_county_gisjoin', 'state_name', 'weather_file_2018', 'climate_zone_ashrae_2006']].drop_duplicates()
spatial_tract_lookup_table['In.Weather File City'] = [weather_file_to_city_dict.get(weather_file, 'No weather file') for weather_file in spatial_tract_lookup_table['weather_file_2018'].values]
spatial_tract_lookup_table['state_climate_zone'] = spatial_tract_lookup_table[['state_name', 'climate_zone_ashrae_2006']].agg(', '.join, axis=1)

output_path = os.path.join(data_root, 'regression', 'outputs')

# ---------------- Data Processing Functions ----------------

# Pre‑compute weights once
def hourly_weights(z=0.3,               # depth [m]  (2 ft ≈ 0.61 m)
                   alpha=5.8e-7,         # thermal diffusivity [m² s⁻¹]
                   N=150,                # number of trailing hours
                   dt=3600.0):           # time step [s] (1 h)
    """
    Return a length‑N array of non‑negative weights w_n such that
    T_ground(t) = Σ_{n=0}^{N‑1} w_n · T_air(t‑n)
    """
    n = np.arange(N, dtype=float)                   # 0 … 199
    with np.errstate(divide='ignore', invalid='ignore'):
        a = z / (2.0 * np.sqrt(alpha * n * dt))         # erfc arguments at n
    b = z / (2.0 * np.sqrt(alpha * (n + 1.0) * dt)) #   and n+1
    # erfc(∞)=0, but for n=0 we need erfc(a)→erfc(∞)=0 → weight→erfc(b)
    w = erfc(a, where=n > 0, out=np.zeros_like(a)) - erfc(b)
    # normalise tiny numerical residue so that Σw == 1
    w /= w.sum()
    return w


def format_training_data(df):
    df = df.set_index('DATE')
    df = df[[col for col in df.columns if col not in ['wind_direction']]]
    x = df.copy()
    lag_columns = ['dry_temp']
    x[[col + ' -1' for col in lag_columns]] = df[lag_columns].shift(1).copy()
    x[[col + ' -2' for col in lag_columns]] = df[lag_columns].shift(2).copy()
    x[[col + ' -3' for col in lag_columns]] = df[lag_columns].shift(3).copy()
    x[[col + ' -4' for col in lag_columns]] = df[lag_columns].shift(4).copy()
    soil_w = hourly_weights(z=0.3, alpha=5.8e-7, N=150)  # soil/ground
    building_w = hourly_weights(z=0.1, alpha=5.0e-7, N=75)  # building
    x['weighted_soil_temp'] = x['dry_temp'].rolling(150).apply(lambda x: np.dot(x, soil_w), raw=True)
    x['weighted_build_temp'] = x['dry_temp'].rolling(75).apply(lambda x: np.dot(x, building_w), raw=True)
    x = x.ffill().bfill()
    x['cdd_trail5hrs'] = (x['dry_temp'] - 18.3333).clip(0, None).rolling(window=5, min_periods=1).mean()
    x['hdd_trail5hrs'] = (18.3333 - x['dry_temp']).clip(0, None).rolling(window=5, min_periods=1).mean()
    x['cdd_trail24hrs'] = (x['dry_temp'] - 18.3333).clip(0, None).rolling(window=24, min_periods=1).mean()
    x['hdd_trail24hrs'] = (18.3333 - x['dry_temp']).clip(0, None).rolling(window=24, min_periods=1).mean()
    return x

def add_calendar_attributes(df, index):
    df['hour_sin'] = np.sin(index.hour / 24 * (np.pi))
    df['hour_cos'] = np.cos(index.hour / 24 * (np.pi))
    df['dayofyear_sin'] = np.sin((index.dayofyear-1) / 365 * (np.pi))
    df['dayofyear_cos'] = np.cos((index.dayofyear-1) / 365 * (np.pi))
    for i in range(7):
        df['dow_{}'.format(i)] = (index.dayofweek == i).astype(int)
    df['weekend'] = index.day_of_week.isin([5, 6]).astype(int)
    return df

def read_training_weather_data(county_weather_years):
    # here, all the data is saved by county, so we need to grab the first county and use that as a representation for the weather station
    dfs = []
    for county, training_weather_year in county_weather_years:
        folder = 'comstock_amy2018_release_2'
        file_path = os.path.join(os.path.split(directory2)[0], 'nrel_building_weather_data', 'downloads', folder, "{}_{}.csv".format(county.upper(), training_weather_year.upper()))
        df = pl.read_csv(file_path).to_pandas()
        df['date_time'] = pd.to_datetime(df['date_time']) - pd.DateOffset(minutes=60)
        df = df.rename(columns=weather_column_mapping)
        print('read weather data {}_{}.csv'.format(county, training_weather_year))
        df = format_training_data(df)
        dfs.append(df)
    training_weather_data = pd.concat(dfs)
    return training_weather_data

def read_load_data(counties, building_type, normalize=True):
    dfs, county_weather_years = [], []
    for county in counties:
        for training_weather_year in training_weather_years:
            folder = 'comstock_amy2018_release_2'
            path_load = os.path.join(directory2, 'processed_data', 'county', folder, "up34-{}-{}.parquet".format(county, building_type))
            if os.path.isfile(path_load):
                df = pl.read_parquet(path_load).to_pandas()
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.set_index('timestamp')
                if normalize:
                    df /= county_weights.loc[(training_weather_year, county, building_type), 'weight']
                county_weather_years.append((county, training_weather_year))
                df.iloc[0] = df.iloc[1]  # first hour of the year is screwed up
                dfs.append(df)
    if len(dfs):
        load_data = pd.concat(dfs)
        load_data['out.load.heating.energy_delivered.kbtu'] = load_data[['out.electricity.heating.energy_consumption.kwh',
                                                                     'out.natural_gas.heating.energy_consumption.kwh',
                                                                     'out.district_heating.heating.energy_consumption.kwh',
                                                                     'out.other_fuel.heating.energy_consumption.kwh',
                                                                     ]].sum(axis=1) * 3.412141633
        load_data['out.load.cooling.energy_delivered.kbtu'] = load_data[['out.electricity.cooling.energy_consumption.kwh',
                                                                             'out.district_cooling.cooling.energy_consumption.kwh',
                                                                             ]].sum(axis=1) * 3.412141633
        return load_data, tuple(county_weather_years)
    else:
        return None, None


# ---------------- HVACRegressionTrainer Class (Training Mode) ----------------
class HVACRegressionTrainer:
    """
    This class aggregates training data across all counties for a given building type,
    trains a RandomForest regression for each target variable, and saves the trained models.
    """
    def __init__(self, building_type, training_weather_years, spatial_lookup, model_type, filters=None):
        self.building_type = building_type
        self.training_weather_years = training_weather_years
        self.filters = filters
        self.spatial_lookup = self.apply_filters(spatial_lookup)  # Expected to be a DataFrame (e.g. spatial_tract_lookup_table with building_type added)
        self.models = {}  # Will map target variable (profile) to trained model
        self.y_yhat = {}
        self.y_scale = {}
        self.r2_score = {}
        self.features = None  # To store the feature columns from training
        self.model_type = model_type

    def apply_filters(self, spatial_lookup):
        # Apply filters to the spatial lookup table
        if self.filters:
            for key, value in self.filters.items():
                spatial_lookup = spatial_lookup[spatial_lookup[key] == value]
        return spatial_lookup

    def train(self):
        # Aggregate counties from the spatial lookup for this building type
        counties = self.spatial_lookup['nhgis_county_gisjoin'].unique().tolist()
        self.counties = counties
        # Read load data (aggregated across all counties)
        load_data, county_weather_years = read_load_data(tuple(counties), self.building_type)
        if load_data is None:
            print("No load data found for building type:", self.building_type)
            return
        # Read training weather data (aggregated)
        try:
            x = read_training_weather_data(county_weather_years)
        except FileNotFoundError:
            print("Weather data not found for building type:", self.building_type)
            return
        # Add calendar attributes using the index from load_data
        x = add_calendar_attributes(x, load_data.index)
        self.features = x.columns
        # Prepare target variables (cooling and heating)
        y = load_data[['out.load.heating.energy_delivered.kbtu']].copy()
        y['out.load.cooling.energy_delivered.kbtu'] = load_data['out.load.cooling.energy_delivered.kbtu']
        # Train a RandomForest model for each target variable
        for col in y.columns:
            print("Training model for building type {} target {}".format(self.building_type, col))
            if self.model_type == 'NN':
                self.y_scale[col] = y[col].quantile(.998)
                if self.y_scale[col] == 0:
                    self.y_scale[col] = 1
                self.models[col] = ml_models.tune_neural_network(x.values, y[col].values/self.y_scale[col], epochs = 50, validation_split = 0.1, verbose = 0)
                predictions = pd.DataFrame(self.predict(x, col), columns=['predictions'])
                predictions['actual'] = y[col].values
                self.y_yhat[col] = predictions
                self.r2_score[col] = r2_score(predictions['actual'], predictions['predictions'])
                print("R2 score for {}: {:.4f}".format(col, self.r2_score[col]))
            else:
                raise ValueError("Unknown model type: {}".format(self.model_type))

            print ('')

    def already_trained(self, save_dir):
        file_path = os.path.join(save_dir, self.get_model_file_name())
        return os.path.isfile(file_path)

    def get_model_file_name(self):
        if self.filters:
            filter_values = '_'.join([f"{value}" for key, value in self.filters.items()])
            file_name = "model_{}_{}.pkl.gz".format(self.building_type, filter_values)
        else:
            file_name = "model_{}.pkl.gz".format(self.building_type)
        return file_name

    def save_models(self, save_dir):
        # Save the trained model, feature set, and fit scores to disk using pickle.
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'keras'), exist_ok=True)
        model_name = self.get_model_file_name()

        for col, keras_model in self.models.items():
            keras_name = model_name.split('.')[0] + ('.cooling.keras' if 'cooling' in col else '.heating.keras')
            keras_model.save(os.path.join(save_dir, 'keras', keras_name))
            self.models[col] = None  # Remove keras model for safe pickle serialization

        file_path = os.path.join(save_dir, model_name)
        with gzip.open(file_path, 'wb', compresslevel=9) as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("Saved model for building type {} to {}".format(self.building_type, file_path))

    @staticmethod
    def load_model(file_path, load_keras=True):
        # reload the model and load the keras models, adding them back into the self.models dictionary
        with gzip.open(file_path, 'rb') as f:
            trainer = pickle.load(f)
        # Re-load keras models
        if load_keras:
            for col in trainer.models:
                part1, part2 = os.path.split(file_path)
                keras_name = os.path.join(part1, 'keras', part2.split('.')[0] + ('.cooling.keras' if 'cooling' in col else '.heating.keras'))
                try:
                    trainer.models[col] = keras.models.load_model(keras_name, custom_objects={'custom_leaky_relu': ml_models.custom_leaky_relu})
                except:
                    print(file_path)
                    pdb.set_trace()
        return trainer

    def predict(self, x_hat, column):
        return np.clip(self.models[column].predict(x_hat) * self.y_scale[column], 0, None)

    def predict_all(self, x_hat):
        # Given predictor weather data (DataFrame x_hat), subset to the training features and predict for each target.
        x_hat = x_hat[self.features]
        predictions = {}
        for col in self.models:
            predictions[col] = self.predict(x_hat, col)
        return predictions


# ---------------- Global Variables (as in original script) ----------------
training_weather_years = ['2018']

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

county_weights = []
for training_weather_year in training_weather_years:
    folder = 'comstock_amy2018_release_2'
    path_load = os.path.join(directory2, 'processed_data', 'county', f"{folder}-county_weights.csv")
    df = pl.read_csv(path_load).to_pandas()
    df['training_weather_year'] = training_weather_year
    county_weights.append(df)
county_weights = pd.concat(county_weights)
county_weights = county_weights.set_index(['training_weather_year', 'in.as_simulated_nhgis_county_gisjoin', 'in.comstock_building_type']).sort_index()

# ---------------- Main Script (Training) ----------------
if __name__ == '__main__':
    model_type = 'NN'
    model_dir = os.path.join(data_root, 'regression', 'saved_models', 'com', model_type)
    counties = list(county_weights.index.get_level_values('in.as_simulated_nhgis_county_gisjoin').unique())
    shuffle(counties)
    shuffle(commercial_building_types)
    # Training mode: loop over each building type, aggregate training data, and train models.
    for county in counties:
        for building_type in commercial_building_types:
            trainer = HVACRegressionTrainer(building_type, training_weather_years, spatial_tract_lookup_table.copy(), model_type, filters={'nhgis_county_gisjoin': county})
            if trainer.already_trained(model_dir):
                print(f"Model for {building_type} in {county} already trained. Skipping...")
                continue
            trainer.train()
            trainer.save_models(model_dir)




