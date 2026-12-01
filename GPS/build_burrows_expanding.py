"""Rebuild the daily burrow table with the expanding night window (see
Functions.compute_refuges_expanding_window) and compare it with the previous table.

Output: Burrows csv/burrows_by_day_expanding.csv
        columns: tortoise | day | burrow_name | lat | lon | source | window_n
"""
import numpy as np
import pandas as pd
import Functions as Fn

df_raw = pd.read_csv("movement_data/datosIgoCorregidos.csv", sep=";", index_col=0)
df = Fn.preprocess_data(df_raw)

stats = Fn.compute_refuges_expanding_window(df, n_max=3)
true_burrows = Fn.clean_refuges(stats).rename(columns={"refuge_date": "burrow_date"})
true_burrows = Fn.cluster_burrows(true_burrows)   # DBSCAN eps=10 m per tortoise

print("days by source:")
print(true_burrows.groupby(["t_name", "source"]).size().unstack(fill_value=0))
print(true_burrows.groupby("source")["window_n"].apply(lambda s: s.value_counts().sort_index().to_dict()))

unique_burrows = (
    true_burrows.groupby(["t_name", "burrow_id"])
    .agg({"lat_mean": "mean", "lon_mean": "mean"}).reset_index()
    .rename(columns={"lat_mean": "lat", "lon_mean": "lon"})
)
unique_burrows["burrow_name"] = unique_burrows["t_name"] + "_B" + unique_burrows["burrow_id"].astype(str)

out = true_burrows.merge(unique_burrows[["t_name", "burrow_id", "burrow_name", "lat", "lon"]],
                         on=["t_name", "burrow_id"], how="left")
out = out.rename(columns={"t_name": "tortoise", "burrow_date": "day"})
out = out[["tortoise", "day", "burrow_name", "lat", "lon", "source", "window_n"]]
out = out.sort_values(["tortoise", "day"]).reset_index(drop=True)
out.to_csv("Burrows csv/burrows_by_day_expanding.csv", index=False)
print(f"\nSaved {len(out)} rows to Burrows csv/burrows_by_day_expanding.csv")

# ---- comparison with the previous table ----
old = pd.read_csv("Burrows csv/burrows_by_day.csv")
old["day"] = pd.to_datetime(old["day"]).dt.date.astype(str)
new = out.copy(); new["day"] = pd.to_datetime(new["day"]).dt.date.astype(str)
m = old.merge(new, on=["tortoise", "day"], how="outer", suffixes=("_old", "_new"), indicator=True)
print("\nold rows:", len(old), "| new rows:", len(new))
print(m["_merge"].value_counts().rename({"both": "both", "left_only": "only old (lost)", "right_only": "only new (gained)"}).to_dict())

both = m[m["_merge"] == "both"].copy()
la = np.radians((both.lat_old + both.lat_new) / 2)
both["shift_m"] = np.hypot(np.radians(both.lat_old - both.lat_new) * Fn.R,
                           np.radians(both.lon_old - both.lon_new) * Fn.R * np.cos(la))
print("common days: burrow centroid shift (m): median %.1f | p90 %.1f | >10 m: %d (%.1f%%)" %
      (both.shift_m.median(), both.shift_m.quantile(.9), (both.shift_m > 10).sum(), 100 * (both.shift_m > 10).mean()))
print("unique burrows old/new:", old.groupby('tortoise').burrow_name.nunique().to_dict(),
      new.groupby('tortoise').burrow_name.nunique().to_dict())

mo = lambda d: pd.to_datetime(d).dt.to_period("M").astype(str)
cmp = pd.DataFrame({"old": mo(old.day).value_counts(), "new": mo(new.day).value_counts()}).fillna(0).astype(int).sort_index()
print("\nrows per month:"); print(cmp.T.to_string())
print("\nlost days by month:", mo(m[m._merge == 'left_only'].day).value_counts().sort_index().to_dict())
print("gained days by month:", mo(m[m._merge == 'right_only'].day).value_counts().sort_index().to_dict())
