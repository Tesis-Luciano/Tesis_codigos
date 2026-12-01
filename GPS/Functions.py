import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN


R = 6371000 # Earth radius in meters

def preprocess_data(df):
    df = df.copy()  # 🔥 never modify original
    
    df["dateTime"] = pd.to_datetime(df["dateTime"])
    df = df.sort_values(["t_name", "dateTime"])
    
    # --- STEP LENGTH ---
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371000
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
        c = 2*np.arcsin(np.sqrt(a))
        return R * c

    df["step_length"] = np.nan
    
    for name, group in df.groupby("t_name"):
        idx = group.index
        lat = group["lat"].values
        lon = group["lon"].values
        steps = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
        df.loc[idx[1:], "step_length"] = steps
    
    # --- TIME FEATURES ---
    df["hour"] = df["dateTime"].dt.hour
    
    return df


def compute_night_refuges(df):
    df = df.copy()
    
    df["refuge_date"] = df["dateTime"].dt.date
    
    mask = df["hour"] < 6
    df.loc[mask, "refuge_date"] = (
        df.loc[mask, "dateTime"] - pd.Timedelta(days=1)
    ).dt.date
    
    night_data = df[(df["hour"] >= 20) | (df["hour"] < 6)]
    
    stats = (
        night_data
        .groupby(["t_name", "refuge_date"])
        .agg({
            "lat": ["mean", "std"],
            "lon": ["mean", "std"],
            "dateTime": "count"
        })
    )
    
    stats.columns = ["lat_mean", "lat_std", "lon_mean", "lon_std", "n_points"]
    stats = stats.reset_index()
    
    # convert to meters
    stats["std_m"] = np.sqrt(
        (stats["lat_std"] * 111000)**2 +
        (stats["lon_std"] * 111000 * np.cos(np.radians(stats["lat_mean"])))**2
    )
    
    return stats


def compute_day_refuges(df, hour_min=10, hour_max=18):
    df = df.copy()

    df["refuge_date"] = df["dateTime"].dt.date

    day_data = df[(df["hour"] >= hour_min) & (df["hour"] < hour_max)]

    stats = (
        day_data
        .groupby(["t_name", "refuge_date"])
        .agg({
            "lat": ["mean", "std"],
            "lon": ["mean", "std"],
            "dateTime": "count"
        })
    )

    stats.columns = ["lat_mean", "lat_std", "lon_mean", "lon_std", "n_points"]
    stats = stats.reset_index()

    # convert to meters
    stats["std_m"] = np.sqrt(
        (stats["lat_std"] * 111000)**2 +
        (stats["lon_std"] * 111000 * np.cos(np.radians(stats["lat_mean"])))**2
    )

    return stats


def compute_refuges_with_day_fallback(df, hour_min=10, hour_max=18):
    night = compute_night_refuges(df)
    day = compute_day_refuges(df, hour_min=hour_min, hour_max=hour_max)

    night_keys = night[["t_name", "refuge_date"]].drop_duplicates()
    day_fallback = day.merge(night_keys, on=["t_name", "refuge_date"], how="left", indicator=True)
    day_fallback = day_fallback[day_fallback["_merge"] == "left_only"].drop(columns="_merge")

    night = night.assign(source="night")
    day_fallback = day_fallback.assign(source="day_fallback")

    return pd.concat([night, day_fallback], ignore_index=True)


def compute_night_refuges_2(df):
    df = df.copy()
    
    df["refuge_date"] = df["dateTime"].dt.date
    
    mask = df["hour"] < 6
    df.loc[mask, "refuge_date"] = (
        df.loc[mask, "dateTime"] - pd.Timedelta(days=1)
    ).dt.date
    
    night_data = df[(df["hour"] >= 20) | (df["hour"] < 6)]
    
    stats = (
        night_data
        .groupby(["t_name", "refuge_date"])
        .agg({
            "lat": ["mean", "std"],
            "lon": ["mean", "std"],
            "dateTime": "count"
        })
    )
    
    stats.columns = ["lat_mean", "lat_std", "lon_mean", "lon_std", "n_points"]
    stats = stats.reset_index()
    
    # --- convert dispersion to meters ---
    stats["std_m"] = np.sqrt(
        (stats["lat_std"] * 111000)**2 +
        (stats["lon_std"] * 111000 * np.cos(np.radians(stats["lat_mean"])))**2
    )
    
    # --- convert to XY (meters) ---
    lat0 = stats["lat_mean"].mean()
    lon0 = stats["lon_mean"].mean()
    R = 6371000
    
    stats["x"] = R * np.radians(stats["lon_mean"] - lon0) * np.cos(np.radians(lat0))
    stats["y"] = R * np.radians(stats["lat_mean"] - lat0)
    
    # --- CLUSTER per tortoise ---
    clustered_list = []
    
    for name, group in stats.groupby("t_name"):
        coords = group[["x", "y"]].values
        
        clustering = DBSCAN(eps=1, min_samples=1).fit(coords)  # 1 meter
        
        group = group.copy()
        group["refuge_id"] = clustering.labels_
        
        # merge clusters → single refuge position
        merged = (
            group
            .groupby("refuge_id")
            .agg({
                "t_name": "first",
                "lat_mean": "mean",
                "lon_mean": "mean",
                "x": "mean",
                "y": "mean",
                "std_m": "mean",
                "n_points": "sum"
            })
            .reset_index(drop=True)
        )
        
        clustered_list.append(merged)
    
    stats_clustered = pd.concat(clustered_list, ignore_index=True)
    
    return stats_clustered

def clean_refuges(stats, std_thresh=10, min_points=3):
    stats = stats.copy()
    
    return stats[
        (stats["std_m"] < std_thresh) &
        (stats["n_points"] >= min_points)
    ]


def cluster_burrows(refuges, eps=10, min_samples=1):
    refuges = to_xy(refuges)

    clustered_list = []
    for name, group in refuges.groupby("t_name"):
        coords = group[["x", "y"]].values
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit(coords).labels_

        group = group.copy()
        group["burrow_id"] = labels
        clustered_list.append(group)

    return pd.concat(clustered_list, ignore_index=True)


def to_xy(refuges):
    refuges = refuges.copy()
    
    lat0 = refuges["lat_mean"].mean()
    lon0 = refuges["lon_mean"].mean()
    
    refuges["x"] = R * np.radians(refuges["lon_mean"] - lon0) * np.cos(np.radians(lat0))
    refuges["y"] = R * np.radians(refuges["lat_mean"] - lat0)
    
    return refuges

def latlon_to_xy(lat, lon, lat0, lon0):

    x = R * np.radians(lon - lon0) * np.cos(np.radians(lat0))
    y = R * np.radians(lat - lat0)
    return x, y


def filter_gps_spikes(df, max_speed=0.1, lat_min=-40.6, lat_max=-40.55):
    """Iteratively drop fixes implying an impossible travel speed, then clip to the valid lat range.

    Same filter used in `Watch the movement.ipynb` (max_speed ~10m/min, very generous for a tortoise).
    """
    def haversine_consecutive(group):
        lat = np.radians(group["lat"].values)
        lon = np.radians(group["lon"].values)
        dlat = np.diff(lat)
        dlon = np.diff(lon)
        a = np.sin(dlat / 2)**2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2)**2
        dist_m = 2 * R * np.arcsin(np.sqrt(a))
        dt_s = group["dateTime"].diff().dt.total_seconds().values[1:]
        dt_s = np.where(dt_s == 0, 1, dt_s)
        return dist_m / dt_s

    keep = []
    for name, group in df.groupby("t_name"):
        group = group.sort_values("dateTime").copy()
        while True:
            if len(group) < 2:
                break
            speeds = haversine_consecutive(group)
            bad = np.where(speeds > max_speed)[0] + 1
            if len(bad) == 0:
                break
            group = group.drop(group.index[bad[0]])
        keep.append(group)

    filtered = pd.concat(keep)
    return filtered[(filtered["lat"] >= lat_min) & (filtered["lat"] <= lat_max)]


def find_shared_burrows(unique_burrows, eps=10, min_samples=1):
    """Cross-tortoise DBSCAN over burrow centroids to find physical sites used by >1 tortoise."""
    burrows = to_xy(unique_burrows)
    coords = burrows[["x", "y"]].values
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(coords).labels_

    burrows = burrows.copy()
    burrows["site_id"] = labels
    burrows["burrow_name"] = burrows["t_name"] + "_B" + burrows["burrow_id"].astype(str)

    site_tortoise_counts = burrows.groupby("site_id")["t_name"].nunique()
    shared_site_ids = site_tortoise_counts[site_tortoise_counts > 1].index

    shared = burrows[burrows["site_id"].isin(shared_site_ids)].sort_values(["site_id", "t_name"])
    return shared[["site_id", "t_name", "burrow_id", "burrow_name", "lat_mean", "lon_mean", "n_points"]]


def compute_evolution_metrics(burrows):
    burrows = burrows.sort_values(["t_name", "burrow_date"])

    records = []
    for name, group in burrows.groupby("t_name"):
        group = group.sort_values("burrow_date")
        seen_counts = {}
        unique_seen = set()

        for n, (date, bid) in enumerate(zip(group["burrow_date"], group["burrow_id"]), start=1):
            seen_counts[bid] = seen_counts.get(bid, 0) + 1
            unique_seen.add(bid)

            p = np.array(list(seen_counts.values())) / n
            entropy = -np.sum(p * np.log(p))

            records.append({
                "t_name": name,
                "burrow_date": date,
                "night_index": n,
                "burrow_id": bid,
                "unique_burrows_seen": len(unique_seen),
                "revisitation_rate": 1 - len(unique_seen) / n,
                "shannon_entropy": entropy,
            })

    return pd.DataFrame(records)


def summarize_evolution_metrics(metrics):
    summary = (
        metrics
        .groupby("t_name")
        .agg(
            total_nights=("night_index", "max"),
            unique_burrows=("unique_burrows_seen", "last"),
            final_revisitation_rate=("revisitation_rate", "last"),
            final_shannon_entropy=("shannon_entropy", "last"),
        )
        .reset_index()
    )

    summary["pielou_evenness"] = np.where(
        summary["unique_burrows"] > 1,
        summary["final_shannon_entropy"] / np.log(summary["unique_burrows"]),
        np.nan,
    )

    return summary


def ffill_metric_to_daily(metrics, value_col):
    wide = metrics.pivot(index="burrow_date", columns="t_name", values=value_col)
    full_range = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    return wide.reindex(full_range).ffill()


def assign_period(month):
    if month in [11, 12, 1]:
        return "Reproduction"
    elif month in [2, 3]:
        return "Egg laying"
    else:  # 4-10
        return "Brumation"


def assign_cycle(dt):
    return dt.year if dt.month < 11 else dt.year + 1


def compute_burrow_visit_stats(burrows):
    burrows = burrows.assign(burrow_date=pd.to_datetime(burrows["burrow_date"]))
    burrows = burrows.sort_values(["t_name", "burrow_id", "burrow_date"])

    records = []
    for (name, bid), group in burrows.groupby(["t_name", "burrow_id"]):
        n_visits = len(group)
        gaps = group["burrow_date"].diff().dt.days.dropna()
        mean_revisit_days = gaps.mean() if len(gaps) > 0 else np.nan

        records.append({
            "t_name": name,
            "burrow_id": bid,
            "burrow_name": f"{name}_B{bid}",
            "n_visits": n_visits,
            "mean_revisit_days": mean_revisit_days,
        })

    return pd.DataFrame(records)


def compute_new_location_events(burrows):
    """Per-visit exploration log: for each tortoise-night, S = number of distinct burrows
    already seen *before* this visit, and whether the visited burrow is new (not in that set).

    This is the event stream the exploration mechanism (Song et al. 2010) is tested against:
    P_new(S) is estimated by pooling these events across individuals and binning by S.
    """
    burrows = burrows.sort_values(["t_name", "burrow_date"])

    records = []
    for name, group in burrows.groupby("t_name"):
        group = group.sort_values("burrow_date")
        seen = set()

        for date, bid in zip(group["burrow_date"], group["burrow_id"]):
            records.append({
                "t_name": name,
                "burrow_date": date,
                "S": len(seen),
                "is_new": bid not in seen,
            })
            seen.add(bid)

    return pd.DataFrame(records)


def new_location_rate_by_S(events, s_min=1):
    """Pool exploration events across individuals into P_new(S): the fraction of visits that
    land on a not-yet-seen burrow, given S distinct burrows already visited.

    S=0 (an individual's very first night) is dropped by default (s_min=1): it is always
    "new" by construction and carries no information about the decay of P_new with S.
    Also reports the binomial standard error per S bin (sparse at high S, where few
    individuals contribute an event).
    """
    agg = (
        events[events["S"] >= s_min]
        .groupby("S")["is_new"]
        .agg(n_events="count", n_new="sum")
        .reset_index()
    )
    agg["P_new"] = agg["n_new"] / agg["n_events"]
    agg["se"] = np.sqrt(agg["P_new"] * (1 - agg["P_new"]) / agg["n_events"])
    return agg


def normalized_new_location_rate_by_S(events, s_min=1):
    """Reproduces the actual normalization used in Song et al. 2010 Fig 3a, rather than the
    raw pooled probability in `new_location_rate_by_S`: each tortoise's own `is_new` events
    are divided by that SAME tortoise's own average `is_new` rate before pooling across
    individuals, giving Delta_S / <Delta_S> instead of a directly pooled P_new(S).

    This matters with only 6 tortoises: each one has its own overall exploration rate
    (`rho` in the EPR model -- see Fig 3c), and pooling raw 0/1 events treats a tortoise
    that simply explores more or less than average as if it were evidence about the shared
    S-dependence, rather than a per-individual baseline to be divided out first.

    Note the pooled quantity is no longer a plain 0/1 indicator once normalized -- its two
    possible values (0 or 1/<Delta_S> for that tortoise) differ across tortoises -- so the
    binomial shortcut se = sqrt(p(1-p)/n) no longer applies. `se` here is the general-purpose
    standard error of the mean: the actual standard deviation of the normalized values within
    each S bin, divided by sqrt(n).
    """
    events = events[events["S"] >= s_min].copy()
    events["mean_is_new"] = events.groupby("t_name")["is_new"].transform("mean")
    events["ratio"] = events["is_new"] / events["mean_is_new"]

    agg = (
        events
        .groupby("S")["ratio"]
        .agg(n_events="count", ratio_mean="mean", ratio_std="std")
        .reset_index()
    )
    agg["se"] = agg["ratio_std"] / np.sqrt(agg["n_events"])
    return agg


def fit_exploration_powerlaw(agg, s_max=None, rho_fixed=None):
    """Fit P_new(S) = rho * S^-gamma by ordinary least squares on log(S) vs log(P_new),
    the scaling law of the exploration mechanism (hypothesis (i) of the EPR model).

    Bins with P_new == 0 are dropped (undefined log); s_max optionally caps the fit range
    to exclude the noisiest high-S bins (few events per bin).

    rho_fixed: if given, rho is not fitted and only gamma is (least squares of
    log(P_new / rho_fixed) = -gamma * log(S), a line through log(rho_fixed) at S = 1).
    In event time P_new(1) = 1 by construction (with one known burrow, any move goes to a
    new one), so rho_fixed=1 makes the law pass through that point.
    """
    from scipy import stats

    fit_data = agg[agg["P_new"] > 0]
    if s_max is not None:
        fit_data = fit_data[fit_data["S"] <= s_max]

    log_S = np.log(fit_data["S"])
    log_P = np.log(fit_data["P_new"])

    if rho_fixed is not None:
        x = log_S.values
        y = log_P.values - np.log(rho_fixed)
        slope = (x * y).sum() / (x * x).sum()
        resid = y - slope * x
        slope_err = np.sqrt((resid ** 2).sum() / (len(x) - 1) / (x * x).sum())
        return {
            "gamma": -slope,
            "gamma_err": slope_err,
            "rho": rho_fixed,
            "rho_err": 0.0,
            "r_value": np.corrcoef(x, log_P.values)[0, 1],
            "fit_data": fit_data,
        }

    result = stats.linregress(log_S, log_P)

    return {
        "gamma": -result.slope,
        "gamma_err": result.stderr,
        "rho": np.exp(result.intercept),
        "rho_err": np.exp(result.intercept) * result.intercept_stderr,
        "r_value": result.rvalue,
        "fit_data": fit_data,
    }


# ---- exploration in event time (Bartumeus, Aug 2026) ---------------------------------------------------------
# In event time the step index n counts moves between burrows, not nights: consecutive nights at the same burrow
# are collapsed into one observation, so long stays (brumation) no longer add "not new" events at a single S.


def burrow_move_sequence(burrows):
    """Event-time trajectory of each tortoise: its sequence of burrow_ids with consecutive repeats collapsed
    (staying in the same burrow does not advance the event index n). Returns {t_name: array of burrow_ids}."""
    sequences = {}
    for name, group in burrows.sort_values(["t_name", "burrow_date"]).groupby("t_name"):
        bids = group["burrow_id"].values
        sequences[name] = bids[np.r_[True, bids[1:] != bids[:-1]]]
    return sequences


def compute_new_location_events_event_time(burrows, drop_censored=True):
    """Event-time version of `compute_new_location_events`: one event per move to a different burrow, with
    S = number of distinct burrows seen before the move and is_new = whether the move lands on an unseen burrow.

    P_new(S) pooled from these events is the mean of the 0/1 indicator at each S, which for a single track is
    1 / (number of moves spent at level S), i.e. Delta S(S) = 1 / (n_{S+1} - n_S) (Bartumeus' note).

    With drop_censored=True each tortoise's last level (S = its final number of distinct burrows) is dropped:
    the track ends before the next discovery is seen, so its zeros are not an estimate of P_new at that S.
    """
    records = []
    for name, seq in burrow_move_sequence(burrows).items():
        seen = set()
        rows = []
        for n, bid in enumerate(seq, start=1):
            rows.append({"t_name": name, "n": n, "S": len(seen), "is_new": bid not in seen})
            seen.add(bid)
        if drop_censored:
            rows = [r for r in rows if r["S"] < len(seen)]
        records.extend(rows)
    return pd.DataFrame(records)


def new_location_rate_logbinned(events, n_bins=8, s_min=1):
    """Pool exploration events into logarithmic bins of S: P_new = discoveries / events in each bin.

    With few individuals each S holds only a handful of events, so single-S estimates are noisy and the fitted
    gamma depends on where the fit range is cut; log-spaced bins give each decade of S a similar weight.
    Returns S (mean S of the events in the bin), n_events, n_new, P_new and the binomial standard error.
    """
    ev = events[events["S"] >= s_min].copy()
    edges = np.unique(np.round(np.logspace(0, np.log10(ev["S"].max() + 1), n_bins + 1)).astype(int))
    ev["bin"] = pd.cut(ev["S"], edges, right=False)
    agg = (
        ev.groupby("bin", observed=True)
        .agg(S=("S", "mean"), n_events=("is_new", "size"), n_new=("is_new", "sum"))
        .reset_index()
    )
    agg["P_new"] = agg["n_new"] / agg["n_events"]
    agg["se"] = np.sqrt(agg["P_new"] * (1 - agg["P_new"]) / agg["n_events"])
    return agg


def compute_S_of_n_event_time(burrows):
    """S(n): number of distinct burrows visited after n moves (event time), per tortoise.
    n = 1 is the first burrow observed, so S(1) = 1."""
    records = []
    for name, seq in burrow_move_sequence(burrows).items():
        seen = set()
        for n, bid in enumerate(seq, start=1):
            seen.add(bid)
            records.append({"t_name": name, "n": n, "S": len(seen)})
    return pd.DataFrame(records)


def fit_S_of_n(S_of_n, n_max=None):
    """Fit <S(n)> ~ n^mu by least squares in log-log, averaging S over tortoises at each n.
    By default n_max is the smallest number of moves among tortoises, so every point averages all of them."""
    from scipy import stats

    if n_max is None:
        n_max = S_of_n.groupby("t_name")["n"].max().min()
    mean_S = S_of_n[S_of_n["n"] <= n_max].groupby("n")["S"].mean()
    result = stats.linregress(np.log(mean_S.index.values), np.log(mean_S.values))
    return {
        "mu": result.slope,
        "mu_err": result.stderr,
        "amplitude": np.exp(result.intercept),
        "r_value": result.rvalue,
        "n_max": n_max,
        "mean_S": mean_S,
    }


def compute_preferential_return_events(burrows):
    """Per-return-decision candidate log: for every visit that returns to an already-seen
    burrow, one row per already-visited burrow (the candidate set at that moment), giving
    its pre-visit visitation frequency `f` (nights spent there / total prior nights) and
    whether it's the one actually chosen.

    This is the event stream the preferential return mechanism (Song et al. 2010) is tested
    against: under simple proportional return, a candidate with frequency f is chosen with
    probability exactly f, i.e. Pi(f) = f (hypothesis (ii) of the EPR model). The very first
    visit to each burrow is excluded (nothing to return to yet -- it's a discovery, not a
    return), and so is the case with only one prior night (no revisit is possible).
    """
    burrows = burrows.sort_values(["t_name", "burrow_date"])

    records = []
    for name, group in burrows.groupby("t_name"):
        group = group.sort_values("burrow_date")
        visit_counts = {}
        n_prior = 0

        for date, bid in zip(group["burrow_date"], group["burrow_id"]):
            if bid in visit_counts and n_prior > 0:
                for candidate, count in visit_counts.items():
                    records.append({
                        "t_name": name,
                        "burrow_date": date,
                        "candidate_burrow_id": candidate,
                        "frequency": count / n_prior,
                        "chosen": candidate == bid,
                    })

            visit_counts[bid] = visit_counts.get(bid, 0) + 1
            n_prior += 1

    return pd.DataFrame(records)


def preferential_return_curve(events, n_bins=10):
    """Bin candidate burrows by their pre-visit visitation frequency `f` (equal-count/quantile
    bins, since f is heavily skewed toward low values) and estimate Pi(f) = P(chosen | frequency
    ~= f) as the mean of `chosen` within each bin, with its binomial standard error.
    """
    events = events.copy()
    events["f_bin"] = pd.qcut(events["frequency"], q=n_bins, duplicates="drop")

    agg = (
        events
        .groupby("f_bin", observed=True)
        .agg(f_mean=("frequency", "mean"), n_candidates=("chosen", "count"), Pi=("chosen", "mean"))
        .reset_index(drop=True)
        .sort_values("f_mean")
        .reset_index(drop=True)
    )
    agg["se"] = np.sqrt(agg["Pi"] * (1 - agg["Pi"]) / agg["n_candidates"])
    return agg


def fit_preferential_return(agg):
    """Fit Pi(f) = f_mean^alpha by ordinary least squares on log(f_mean) vs log(Pi): alpha=1
    is the linear preferential-return prediction (Pi(f) = f); alpha>1 would mean frequent
    burrows are favored even more than proportionally, alpha<1 less so.
    """
    from scipy import stats

    fit_data = agg[(agg["Pi"] > 0) & (agg["f_mean"] > 0)]

    log_f = np.log(fit_data["f_mean"])
    log_Pi = np.log(fit_data["Pi"])

    result = stats.linregress(log_f, log_Pi)

    return {
        "alpha": result.slope,
        "alpha_err": result.stderr,
        "r_value": result.rvalue,
        "fit_data": fit_data,
    }


def preferential_return_curve_logbins(events, base=2):
    """Same as `preferential_return_curve`, but bins `frequency` into log-spaced (geometric)
    bins instead of equal-count quantile bins. `frequency` is heavily right-skewed, so
    equal-count bins spend most of their resolution on the low end and lump the whole
    high-f range into one or two bins; log-spaced bins instead give even resolution across
    orders of magnitude of f, at the cost of uneven (and sometimes very low) counts per bin.
    As with `preferential_return_curve`, `f_mean` is the mean of the actual `frequency`
    values that fell in a bin, not the bin's edge midpoint.

    Bin edges are set by `base` rather than by a fixed bin count: each bin spans one
    factor of `base` (e.g. `base=2` gives "octave" bins that double in frequency each
    step, `base=10` gives decade bins), so the number of bins is however many factors of
    `base` fit between the data's min and max frequency.
    """
    events = events.copy()
    f_min = events["frequency"].min()
    f_max = events["frequency"].max()
    n_bins = int(np.ceil(np.log(f_max / f_min) / np.log(base)))
    edges = f_min * base ** np.arange(n_bins + 1)
    events["f_bin"] = pd.cut(events["frequency"], bins=edges, include_lowest=True)

    agg = (
        events
        .groupby("f_bin", observed=True)
        .agg(f_mean=("frequency", "mean"), n_candidates=("chosen", "count"), Pi=("chosen", "mean"))
        .reset_index(drop=True)
        .sort_values("f_mean")
        .reset_index(drop=True)
    )
    agg["se"] = np.sqrt(agg["Pi"] * (1 - agg["Pi"]) / agg["n_candidates"])
    return agg


def log_binned_density(values, x_min, x_max=None, n_bins=12):
    """Log-spaced histogram density estimate of `values` restricted to [x_min, x_max] --
    the standard way to visualize/fit a fat-tailed distribution P(x) ~ x^-(1+exponent)
    without the low-count noise a linearly-binned histogram would have in the tail.
    Empty bins are dropped (undefined log-density). `x_min` should exclude whatever
    dominates the low end for reasons unrelated to the power-law tail (GPS noise floor
    for displacement, minimum-possible duration for waiting time, etc.) -- same role as
    the lower truncation Delta r0 / Delta t0 in Song et al. 2010's fitted forms.
    """
    values = np.asarray(values, dtype=float)
    values = values[values >= x_min]
    if x_max is not None:
        values = values[values <= x_max]
    else:
        x_max = values.max()

    edges = np.geomspace(x_min, x_max, n_bins + 1)
    counts, edges = np.histogram(values, bins=edges)
    widths = np.diff(edges)
    centers = np.sqrt(edges[:-1] * edges[1:])  # geometric bin center

    agg = pd.DataFrame({"x": centers, "count": counts, "density": counts / (widths * len(values))})
    return agg[agg["count"] > 0].reset_index(drop=True)


def fit_powerlaw_tail(agg):
    """Fit P(x) ~ x^-(1+exponent) by ordinary least squares on log(x) vs log(density),
    from a log-binned histogram (`log_binned_density`). Returns `exponent` (`alpha` or
    `beta` in the EPR-model naming) and its standard error.
    """
    from scipy import stats

    log_x = np.log(agg["x"])
    log_density = np.log(agg["density"])

    result = stats.linregress(log_x, log_density)

    return {
        "exponent": -result.slope - 1,
        "exponent_err": result.stderr,
        "amplitude": np.exp(result.intercept),
        "r_value": result.rvalue,
        "fit_data": agg,
    }


def compute_hourly_displacement(df, freq_minutes=60, max_gap_multiplier=1.5):
    """Displacement between consecutive GPS fixes resampled to fixed-size time bins, per
    tortoise -- the tortoise analogue of Song et al. 2010's Delta r (displacement over a
    fixed time interval; theirs from hourly phone-record sampling, this from the raw GPS
    track resampled to `freq_minutes`-minute bins, taking the first fix in each bin). A
    step is only kept when the two bins are truly <= max_gap_multiplier * freq_minutes
    apart, so a longer silence in the track isn't counted as one big "interval" jump.
    Default (`freq_minutes=60`) reproduces the original hourly analysis.
    """
    def haversine(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return R * 2 * np.arcsin(np.sqrt(a))

    max_gap_minutes = freq_minutes * max_gap_multiplier

    records = []
    for name, group in df.groupby("t_name"):
        track = group.set_index("dateTime").sort_index()
        resampled = track.resample(f"{freq_minutes}min").first().dropna(subset=["lat", "lon"])
        if len(resampled) < 2:
            continue

        gap_minutes = resampled.index.to_series().diff().dt.total_seconds().values / 60
        lat, lon = resampled["lat"].values, resampled["lon"].values
        disp = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])

        keep = gap_minutes[1:] <= max_gap_minutes
        records.append(pd.DataFrame({
            "t_name": name,
            "dateTime": resampled.index[1:][keep],
            "displacement_m": disp[keep],
        }))

    return pd.concat(records, ignore_index=True)


def displacement_exponent_by_interval(df, freq_minutes_list,cut_off, x_min=1, n_bins=12, max_gap_multiplier=1.5):
    """Refit the jump-size power-law exponent alpha (see `compute_hourly_displacement` +
    `fit_powerlaw_tail`) at each sampling interval in `freq_minutes_list`, to check
    whether alpha depends on the time resolution the displacement is measured at.
    """
    records = []
    for freq_minutes in freq_minutes_list:
        displacement = compute_hourly_displacement(df, freq_minutes=freq_minutes, max_gap_multiplier=max_gap_multiplier)
        agg = log_binned_density(displacement["displacement_m"].values, x_min=x_min, n_bins=n_bins)
        fit = fit_powerlaw_tail(agg[:cut_off])

        records.append({
            "freq_minutes": freq_minutes,
            "alpha": fit["exponent"],
            "alpha_err": fit["exponent_err"],
            "r_value": fit["r_value"],
            "n_steps": len(displacement),
            "max_displacement_m": displacement["displacement_m"].max(),
        })

    return pd.DataFrame(records)


def compute_burrow_stay_durations(burrows):
    """Duration of each unbroken run of consecutive observed nights spent at the same
    burrow, per tortoise -- the tortoise analogue of Song et al. 2010's Delta t (time
    spent at one location before moving to a different one). Duration is the calendar
    span from the first to the last night of the run, inclusive, in days.

    "Consecutive" means consecutive *observed* nights, not necessarily consecutive
    calendar dates: nights with no burrow reading (no GPS data) aren't observed, but
    there's no evidence they were spent at a different burrow either, so a run isn't
    broken by a data gap alone -- only by an actual observation at a different burrow_id.
    This means a run spanning a long data gap will overstate the true dwell time if the
    tortoise silently moved away and back; short of denser data there's no way to rule
    that out.
    """
    burrows = burrows.sort_values(["t_name", "burrow_date"])

    records = []
    for name, group in burrows.groupby("t_name"):
        group = group.sort_values("burrow_date")
        dates = pd.to_datetime(group["burrow_date"]).values
        bids = group["burrow_id"].values

        run_bid, run_start, run_end = bids[0], dates[0], dates[0]
        for i in range(1, len(bids)):
            if bids[i] == run_bid:
                run_end = dates[i]
            else:
                records.append({
                    "t_name": name, "burrow_id": run_bid,
                    "start_date": run_start, "end_date": run_end,
                    "duration_days": (pd.Timestamp(run_end) - pd.Timestamp(run_start)).days + 1,
                })
                run_bid, run_start, run_end = bids[i], dates[i], dates[i]

        records.append({
            "t_name": name, "burrow_id": run_bid,
            "start_date": run_start, "end_date": run_end,
            "duration_days": (pd.Timestamp(run_end) - pd.Timestamp(run_start)).days + 1,
        })

    return pd.DataFrame(records)


def end_of_period_values(metrics):
    metrics = metrics.sort_values(["t_name", "burrow_date"])
    metrics = metrics.assign(
        period=metrics["burrow_date"].dt.month.map(assign_period),
        cycle=metrics["burrow_date"].apply(assign_cycle),
    )
    return metrics.groupby(["t_name", "cycle", "period"]).tail(1)


def compute_period_metrics(burrows):
    burrow_date = pd.to_datetime(burrows["burrow_date"])
    burrows = burrows.assign(
        burrow_date=burrow_date,
        period=burrow_date.dt.month.map(assign_period),
        cycle=burrow_date.apply(assign_cycle),
    )

    records = []
    for (name, cycle, period), group in burrows.groupby(["t_name", "cycle", "period"]):
        n = len(group)
        counts = group["burrow_id"].value_counts()
        unique_burrows = len(counts)
        period_days = group["burrow_date"].nunique()

        p = counts.values / n
        entropy = -np.sum(p * np.log(p))
        # Pielou's evenness: entropy normalized by its max possible value (ln of unique burrows).
        # Undefined (NaN) when there's only one burrow, since ln(1) = 0.
        normalized_entropy = entropy / np.log(unique_burrows) if unique_burrows > 1 else np.nan

        records.append({
            "t_name": name,
            "cycle": cycle,
            "period": period,
            "n_nights": n,
            "period_days": period_days,
            "unique_burrows": unique_burrows,
            "unique_burrows_per_day": unique_burrows / period_days,
            "revisitation_rate": 1 - unique_burrows / n,
            "shannon_entropy": entropy,
            "normalized_entropy": normalized_entropy,
        })

    return pd.DataFrame(records)


def compute_refuges_expanding_window(df, n_max=3, std_thresh=10, min_points=3,
                                     day_hour_min=9, day_hour_max=17):
    """Locate the nightly refuge with an expanding night window.

    For each tortoise and day D the night window [20-n h of D, 6+n h of D+1) is tried with
    n = 0, 1, ..., n_max and the first n giving std_m < std_thresh and n_points >= min_points is kept
    (it widens both when there are too few fixes and when the dispersion is too high).
    With n_max=3 the widest night window is [17 h, 9 h), the exact complement of the daytime
    window [day_hour_min, day_hour_max) = [9, 17) used for the displacement distributions.

    Days with no fix at all in the standard night window (n=0) and no valid expanded window fall
    back to the daytime window of the same day (source="daytime"). Days that do have nocturnal fixes
    but never pass the criterion are discarded (the tortoise moved during the night).

    Expects the output of `preprocess_data` (needs `hour`). Returns the same columns as
    `compute_night_refuges` (so `clean_refuges` / `cluster_burrows` work unchanged) plus
    `source` ("night", "night_widened", "daytime") and `window_n` (n used; NaN for "daytime").
    """
    def _stats(d):
        s = (
            d.groupby(["t_name", "refuge_date"])
            .agg({"lat": ["mean", "std"], "lon": ["mean", "std"], "dateTime": "count"})
        )
        s.columns = ["lat_mean", "lat_std", "lon_mean", "lon_std", "n_points"]
        s = s.reset_index()
        s["std_m"] = np.sqrt(
            (s["lat_std"] * 111000) ** 2 +
            (s["lon_std"] * 111000 * np.cos(np.radians(s["lat_mean"]))) ** 2
        )
        return s

    def _passes(s):
        return ((s["std_m"] < std_thresh) & (s["n_points"] >= min_points)).values

    df = df.copy()
    date = df["dateTime"].dt.date.values
    prev_date = (df["dateTime"] - pd.Timedelta(days=1)).dt.date.values

    chosen = []
    resolved = set()
    night_keys = set()

    for n in range(0, n_max + 1):
        in_evening = (df["hour"] >= 20 - n).values
        in_morning = (df["hour"] < 6 + n).values
        mask = in_evening | in_morning
        refuge_date = np.where(in_morning, prev_date, date)
        d = df[mask].copy()
        d["refuge_date"] = refuge_date[mask]
        s = _stats(d)
        keys = list(zip(s["t_name"], s["refuge_date"]))
        if n == 0:
            night_keys = set(keys)
        free = np.array([k not in resolved for k in keys])
        new = s[_passes(s) & free].copy()
        new["source"] = "night" if n == 0 else "night_widened"
        new["window_n"] = float(n)
        resolved |= set(zip(new["t_name"], new["refuge_date"]))
        chosen.append(new)

    # daytime fallback only for days without any nocturnal fix in the standard window
    day = df[(df["hour"] >= day_hour_min) & (df["hour"] < day_hour_max)].copy()
    day["refuge_date"] = day["dateTime"].dt.date
    sd = _stats(day)
    keys = list(zip(sd["t_name"], sd["refuge_date"]))
    free = np.array([(k not in night_keys) and (k not in resolved) for k in keys])
    fb = sd[_passes(sd) & free].copy()
    fb["source"] = "daytime"
    fb["window_n"] = np.nan
    chosen.append(fb)

    out = pd.concat(chosen, ignore_index=True)
    return out.sort_values(["t_name", "refuge_date"]).reset_index(drop=True)
