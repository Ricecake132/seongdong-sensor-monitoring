"""Reproduce the classroom sensor-monitoring analysis from a supplied CSV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SERIAL = "시리얼"
SENSOR_TIME = "센서 시간"
FIELDS = ("평균 기온", "평균 상대습도", "평균 조도", "평균 소음")
TEMP, RH, LIGHT, NOISE = FIELDS


def parse_sensor_time(values: pd.Series) -> pd.Series:
    """Accept the two recorded timestamp formats, without using collection time."""
    normalized = values.str.strip().str.replace(
        r"_(\d{2})-(\d{2})-(\d{2})$", r"_\1:\2:\3", regex=True
    )
    return pd.to_datetime(normalized, format="%Y-%m-%d_%H:%M:%S", errors="coerce")


def true_runs(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Find consecutive true hourly slots; a missing/false slot breaks a run."""
    mask = mask.fillna(False).astype(bool)
    groups = mask.ne(mask.shift()).cumsum()
    return [(g.index[0], g.index[-1], len(g)) for _, g in mask[mask].groupby(groups)]


def intervals(runs):
    return [
        {"start": a.strftime("%Y-%m-%d %H:%M"), "end": b.strftime("%Y-%m-%d %H:%M"), "hourly_slots": n}
        for a, b, n in runs
    ]


def load_records(path: Path, start: pd.Timestamp, days: int):
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    required = {SERIAL, SENSOR_TIME, *FIELDS}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    t = parse_sensor_time(raw[SENSOR_TIME])
    end = start + pd.Timedelta(days=days)
    included = t.ge(start) & t.lt(end)
    d = raw.loc[included].copy()
    d["hour"] = t[included].dt.floor("h")
    if d.empty:
        raise ValueError("No records in the requested period.")
    if d[SERIAL].isna().any() or d.duplicated([SERIAL, "hour"]).any():
        raise ValueError("Missing sensor IDs or duplicate sensor-hour records; resolve before analysis.")
    for c in FIELDS:
        numeric = pd.to_numeric(d[c], errors="coerce")
        invalid = d[c].notna() & d[c].str.strip().ne("") & numeric.isna()
        if invalid.any():
            raise ValueError(f"Invalid numeric values in {c}: {int(invalid.sum())}")
        d[c] = numeric
    stats = {
        "raw_rows": len(raw),
        "parse_failures": int(t.isna().sum()),
        "outside_period": int((t.notna() & ~included).sum()),
        "included_rows": len(d),
    }
    return d, stats


def analyze(path: Path, start: pd.Timestamp, days: int = 7):
    d, summary = load_records(path, start, days)
    hours = pd.date_range(start, periods=days * 24, freq="h")
    sensors = sorted(d[SERIAL].unique())
    grid = {
        c: d.pivot(index="hour", columns=SERIAL, values=c).reindex(index=hours, columns=sensors)
        for c in FIELDS
    }
    exists = (
        d.assign(present=True).pivot(index="hour", columns=SERIAL, values="present")
        .reindex(index=hours, columns=sensors).notna()
    )
    temp, rh = grid[TEMP], grid[RH]
    records_per_hour = exists.sum(axis=1)
    normal = float(records_per_hour.median())
    flags = []
    inactive = []

    def flag(rule, sensor, field="", detail=""):
        flags.append(dict(rule=rule, sensor=sensor, field=field, detail=detail))

    for sensor in sensors:
        for field, matrix in grid.items():
            series = matrix[sensor]
            if series.count() == 0:
                inactive.append({"sensor": sensor, "field": field})
                continue
            if series.nunique() == 1:
                flag("R1_constant", sensor, field, f"fixed={series.dropna().iloc[0]:g}")
            # Entirely absent records are not equivalent to explicit blank fields.
            runs = [r for r in true_runs(series.isna() & exists[sensor]) if r[2] > 24]
            if runs:
                flag("R2_blank", sensor, field, f"longest_blank_slots={max(r[2] for r in runs)}")
        count = int(exists[sensor].sum())
        if count / len(hours) < .90:
            flag("R3_coverage", sensor, detail=f"recorded={count}/{len(hours)}")
        delta = temp[sensor] - temp.median(axis=1)
        runs = [r for r in true_runs(delta.ge(5 - 1e-9)) if r[2] >= 6]
        if runs:
            flag("R4_temperature", sensor, TEMP, f"longest_slots={max(r[2] for r in runs)}; max_delta={delta.max():.1f}")

    outages = records_per_hour[records_per_hour.lt(normal / 2)]
    for t, count in outages.items():
        flag("R5_network", "", detail=f"{t:%Y-%m-%d %H:%M}: {count}/{normal:g} sensors")

    rules = ["R1_constant", "R2_blank", "R3_coverage", "R4_temperature", "R5_network"]
    counts = {rule: sum(f["rule"] == rule for f in flags) for rule in rules}
    unique_sensors = {f["sensor"] for f in flags if f["sensor"]}
    merged = len(unique_sensors) + len(outages)
    env = records_per_hour.ge(normal / 2) & rh.median(axis=1).ge(90)
    env_runs = true_runs(env)
    original = int(rh.ge(90).sum().sum())

    dates = pd.date_range(start, periods=days, freq="D")
    daily = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "valid_humidity_records": rh.count(axis=1).groupby(hours.normalize()).sum().reindex(dates, fill_value=0).values,
        "humidity_alarms": rh.ge(90).sum(axis=1).groupby(hours.normalize()).sum().reindex(dates, fill_value=0).values,
        "mean_humidity": rh.groupby(hours.normalize()).sum().sum(axis=1).div(rh.count(axis=1).groupby(hours.normalize()).sum()).reindex(dates).round(2).values,
    })
    sensitivity = pd.DataFrame([
        {"threshold_percent": threshold, "alarm_count": int(rh.ge(threshold).sum().sum())}
        for threshold in (80, 85, 90, 95, 100)
    ])
    summary.update({
        "start": str(start.date()),
        "days": days,
        "expected_hours": len(hours),
        "sensors": len(sensors),
        "valid_humidity_records": int(rh.count().sum()),
        "original_humidity_alarms": original,
        "rule_counts": counts,
        "rule_alarm_total": sum(counts.values()),
        "suspect_sensors": len(unique_sensors),
        "network_alerts": len(outages),
        "merged_alerts": merged,
        "all_blank_sensor_fields": len(inactive),
        "all_blank_sensors": len({f["sensor"] for f in inactive}),
        "typical_reporting_sensors": normal,
        "environment_episodes": intervals(env_runs),
        "proposed_alerts": merged + len(env_runs),
        "proposed_reduction_percent": round((1 - (merged + len(env_runs)) / original) * 100, 2) if original else None,
        "threshold_sensitivity": sensitivity.to_dict("records"),
    })
    return summary, daily, pd.DataFrame(flags, columns=["rule", "sensor", "field", "detail"]), pd.DataFrame(inactive, columns=["sensor", "field"]), rh


def make_heatmap(rh: pd.DataFrame, destination: Path):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    daily = rh.groupby(rh.index.normalize()).mean().T
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(8.4, max(6, len(daily) * .2039)), layout="constrained")
    im = ax.imshow(daily, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.set_title("Daily Average Relative Humidity by Sensor", fontweight="bold", fontsize=16, pad=18)
    ax.set_xticks(np.arange(len(daily.columns)), [t.strftime("%m/%d") for t in daily.columns])
    ax.set_yticks(np.arange(len(daily)), daily.index, fontsize=7)
    ax.set(xlabel="Date", ylabel="Sensor serial")
    ax.tick_params(axis="both", length=0)
    fig.colorbar(im, ax=ax, shrink=.83, pad=.025, label="Relative Humidity (%)")
    ax.legend(handles=[Patch(facecolor="white", edgecolor="#b5b5b5", label="No valid humidity reading")],
              loc="upper center", bbox_to_anchor=(.5, -.04), frameon=False)
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--start", default="2026-11-30")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--heatmap", action="store_true")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    summary, daily, flags, inactive, rh = analyze(args.csv, pd.Timestamp(args.start).normalize(), args.days)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    daily.to_csv(args.out / "daily_alerts.csv", index=False)
    flags.to_csv(args.out / "rule_flags.csv", index=False)
    inactive.to_csv(args.out / "all_blank_fields.csv", index=False)
    if args.heatmap:
        make_heatmap(rh, args.out / "daily_humidity_heatmap.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
