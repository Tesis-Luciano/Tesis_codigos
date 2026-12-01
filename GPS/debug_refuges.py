import pandas as pd
import numpy as np
import Functions as Fn

raw = pd.read_csv('datosIgoCorregidos.csv', sep=';', index_col=0)
df = Fn.preprocess_data(raw)

# filter by speed

def haversine_consecutive(group):
    lat = np.radians(group['lat'].values)
    lon = np.radians(group['lon'].values)
    dlat = np.diff(lat)
    dlon = np.diff(lon)
    a = np.sin(dlat/2)**2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon/2)**2
    dist_m = 2 * 6371000 * np.arcsin(np.sqrt(a))
    dt_s = group['dateTime'].diff().dt.total_seconds().values[1:]
    dt_s = np.where(dt_s == 0, 1, dt_s)
    return dist_m / dt_s

MAX_SPEED_M_S = 0.1

def filter_by_speed(df, max_speed=MAX_SPEED_M_S):
    keep = []
    for name, group in df.groupby('t_name'):
        group = group.sort_values('dateTime').copy()
        while True:
            if len(group) < 2:
                break
            speeds = haversine_consecutive(group)
            bad = np.where(speeds > max_speed)[0] + 1
            if len(bad) == 0:
                break
            group = group.drop(group.index[bad[0]])
        keep.append(group)
    return pd.concat(keep)

filtered = filter_by_speed(df)
filtered = filtered[(filtered['lat'] >= -40.6) & (filtered['lat'] <= -40.55)]
filtered = filtered.sort_values('dateTime')

true_refuges = Fn.clean_refuges(Fn.compute_night_refuges(Fn.preprocess_data(raw)))
true_refuges['refuge_date'] = pd.to_datetime(true_refuges['refuge_date'])

for ts in [pd.Timestamp('2022-02-13 09:36'), pd.Timestamp('2022-03-08 20:03'), pd.Timestamp('2022-02-27 19:20')]:
    print('---', ts)
    day = ts.normalize()
    hour = ts.hour
    refuge_date = day if hour >= 6 else day - pd.Timedelta(days=1)
    print('refuge_date', refuge_date)
    for t in sorted(filtered['t_name'].unique()):
        group = filtered[filtered['t_name'] == t]
        if group.empty:
            continue
        delta = (group['dateTime'] - ts).abs()
        idx = delta.idxmin()
        if delta.loc[idx] <= pd.Timedelta(minutes=30):
            row = group.loc[idx]
            print(t, 'closest', row['dateTime'], 'delta', delta.loc[idx], 'lat', row['lat'], 'lon', row['lon'])
    rows = true_refuges[true_refuges['refuge_date'] == refuge_date]
    print('refuges rows count', len(rows))
    print(rows[['t_name','lat_mean','lon_mean','std_m','n_points']].to_string(index=False))
