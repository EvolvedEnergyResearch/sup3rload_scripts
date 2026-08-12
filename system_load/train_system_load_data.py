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
from math import radians, sin, cos, sqrt, asin

def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    lat1, lat2 = radians(lat1), radians(lat2)

    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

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
    df['weekend'] = index.day_of_week.isin([5, 6]).astype(int)
    return df.copy()

def read_training_weather_data(matches, year_filter=None):
    # here, all the data is saved by county, so we need to grab the first county and use that as a representation for the weather station
    dfs = []
    for match in matches:
        folder = os.path.join(data_root, 'noaa weather data', 'final_weather_data_2016_2023')
        file_path = os.path.join(folder, match)
        df = pl.read_csv(file_path).to_pandas()
        df['DATE'] = pd.to_datetime(df['DATE'])
        if year_filter is not None:
            df = df[df['DATE'].dt.year.isin(year_filter)]
        df = format_training_data(df)
        df.columns = [col+'__'+str(match) for col in df.columns]
        dfs.append(df)
    weather_data = pd.concat(dfs, axis=1)
    return weather_data


# ---------------- LoadRegressionTrainer Class (Training Mode) ----------------
class LoadRegressionTrainer:
    """
    This class aggregates training data across all counties for a given building type,
    trains a RandomForest regression for each target variable, and saves the trained models.
    """
    def __init__(self, gau, load_slice, matches, model_type):
        self.gau = gau
        self.load_slice = load_slice
        self.matches = matches
        self.models = {}  # Will map target variable (profile) to trained model
        self.y_yhat = {}
        self.y_scale = {}
        self.r2_score = {}
        self.features = None  # To store the feature columns from training
        self.model_type = model_type

    def train(self):
        # Read training weather data (aggregated)
        x = read_training_weather_data(self.matches, year_filter=self.load_slice.index.year.unique().tolist())
        # Add calendar attributes using the index from load_data
        x = add_calendar_attributes(x.copy(), self.load_slice.index)
        self.features = x.columns
        print("Number of training features: {}".format(len(self.features)))
        # Prepare target variables (cooling and heating)
        y = self.load_slice[['value']].copy()
        # Train a RandomForest model for each target variable
        for col in y.columns:
            print("Training model for {}".format(self.gau))
            if self.model_type == 'NN':
                self.y_scale[col] = y[col].quantile(.998)
                if self.y_scale[col] == 0:
                    self.y_scale[col] = 1
                self.models[col] = ml_models.tune_neural_network(x.values, y[col].values/self.y_scale[col], epochs = 200, validation_split = 0.1, verbose = 0, output_layer='linear')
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
        file_name = "model_{}.pkl.gz".format(self.gau)
        return file_name

    def save_models(self, save_dir):
        # Save the trained model, feature set, and fit scores to disk using pickle.
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, 'keras'), exist_ok=True)
        model_name = self.get_model_file_name()

        for col, keras_model in self.models.items():
            keras_name = model_name.split('.')[0] + '.keras'
            keras_model.save(os.path.join(save_dir, 'keras', keras_name))
            self.models[col] = None  # Remove keras model for safe pickle serialization

        file_path = os.path.join(save_dir, model_name)
        with gzip.open(file_path, 'wb', compresslevel=9) as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        print("Saved model to {}".format(file_path))

    @staticmethod
    def load_model(file_path, load_keras=True):
        # reload the model and load the keras models, adding them back into the self.models dictionary
        with gzip.open(file_path, 'rb') as f:
            trainer = pickle.load(f)
        # Re-load keras models
        if load_keras:
            for col in trainer.models:
                part1, part2 = os.path.split(file_path)
                keras_name = os.path.join(part1, 'keras', part2.split('.')[0] + '.keras')
                trainer.models[col] = keras.models.load_model(keras_name, custom_objects={'custom_leaky_relu': ml_models.custom_leaky_relu})
        return trainer

    def predict(self, x_hat, column):
        return np.clip(self.models[column].predict(x_hat) * self.y_scale[column], 0, None)  # Scale back to kBtu

    def predict_all(self, x_hat):
        # Given predictor weather data (DataFrame x_hat), subset to the training features and predict for each target.
        x_hat = x_hat[self.features]
        predictions = {}
        for col in self.models:
            predictions[col] = self.predict(x_hat, col)
        return predictions


# ---------------- Global Variables (as in original script) ----------------

# Site-specific data roots (input data not included in this repository; see README)
data_root = r'PATH_TO\building load profiles\2025'
system_load_root = r'PATH_TO\system_load_data'
ep_db_root = r'PATH_TO\ep_db_us_2023'

directory1 = os.path.join(data_root, 'noaa weather data')
weather_locations = pd.read_csv(os.path.join(directory1, 'matched_weather_locations_2016_2023.csv'))
weather_locations = weather_locations[['STATION NAME', 'LAT', 'LON', 'matches']].drop_duplicates()

output_path = os.path.join(system_load_root, 'outputs')

reeds_load_data_path = os.path.join(ep_db_root, 'database', 'ShapeData', 'ReEDS_load_data_2007-2023_detrended.csv.gz')
reeds_load = pd.read_csv(reeds_load_data_path)
reeds_load['weather_datetime'] = pd.to_datetime(reeds_load['weather_datetime'])
reeds_load = reeds_load.set_index(['gau', 'weather_datetime'])

spatial_join = pd.read_csv(os.path.join(ep_db_root, 'GeographiesSpatialJoin.csv'))
spatial_join = spatial_join[['reeds zone', 'geography_cent_lon', 'geography_cent_lat']].drop_duplicates()

def get_matches(lat_lon_list, distance=100):
    matches = []
    for lat, lon in lat_lon_list.values:
        # find all the weather locations that are within 200 km
        weather_locations['distance'] = weather_locations.apply(lambda row: haversine(float(lat), float(lon), row['LAT'], row['LON']), axis=1)
        matches += weather_locations[weather_locations['distance'] <= distance]['matches'].tolist()
    return list(set(matches))

year_filter = {
    'p22': [2023],
    'p32': [2016, 2017, 2018, 2023],
    'p37': [2023],
    'p39': [2019, 2023],
    'p23': [2016, 2017, 2023],
    'p61': [2016, 2017, 2018, 2019],
    'p24': [2017, 2018, 2019, 2023],
    'p36': [2016, 2017, 2018],
    'p108': [2016, 2017, 2018, 2019, 2022],
    'p19': [2016, 2017, 2018, 2019, 2023],
    'p62': [2016, 2017, 2018, 2019],
    'p8': [2016, 2017, 2018],
}

# ---------------- Main Script (Training or Prediction Mode) ----------------
if __name__ == '__main__':
    model_type = 'NN'
    model_dir = os.path.join(system_load_root, model_type)
    # Training mode: loop over each building type, aggregate training data, and train models.

    gaus = reeds_load.index.get_level_values('gau').unique().tolist()
    shuffle(gaus)

    for gau in gaus:
        if gau in ['p_ak', 'p_hi', 'p_pr', 'p_qb']:
            continue
        print(f"Training model for REEDs zone {gau}...")
        load_slice = reeds_load.xs(gau, level='gau')
        load_slice = load_slice[load_slice.index.get_level_values('weather_datetime').year.isin(year_filter.get(gau, [2016, 2017, 2018, 2019, 2022, 2023]))]

        lat_lon_list = spatial_join[spatial_join['reeds zone'] == gau][['geography_cent_lat', 'geography_cent_lon']]

        distance = 100
        matches = get_matches(lat_lon_list, distance=distance)
        while len(matches) < 3:
            print(f"Only found {len(matches)} weather stations within {distance} km for REEDs zone {gau}. Increasing search radius...")
            distance+=50
            matches = get_matches(lat_lon_list, distance=distance)

        trainer = LoadRegressionTrainer(gau, load_slice, matches, model_type)
        if trainer.already_trained(model_dir):
            print(f"Model for {gau} already trained. Skipping...")
            continue
        trainer.train()
        trainer.save_models(model_dir)



