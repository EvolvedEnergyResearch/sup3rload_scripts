
import pandas as pd
import os

# Site-specific path to NSRDB station downloads (used only for the time zone metadata field)
nsrdb_path = r'PATH_TO\nsrdb_downloads'

def get_time_zone(lat, lon):
    lat, lon = round(lat,2), round(lon,2)
    meta_data = pd.read_csv(os.path.join(nsrdb_path, str(2011), "{}_{}{}.csv".format(2011, lat, lon)), nrows=1)
    return meta_data.loc[0,'Time Zone']