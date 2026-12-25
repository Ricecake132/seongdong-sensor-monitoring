"""Independent verification using only Python's standard library."""
import argparse
import csv
from collections import defaultdict, Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
from statistics import median

FIELDS = ("평균 기온", "평균 상대습도", "평균 조도", "평균 소음")
FORMATS = ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%d_%H-%M-%S")


def runs(indices):
    groups = []
    for i in sorted(indices):
        if not groups or i != groups[-1][-1] + 1:
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def verify(path, start, days=7):
    by_sensor, by_hour = defaultdict(dict), defaultdict(dict)
    expected_hours = days * 24
    end = start + timedelta(days=days)
    daily = Counter()
    parse_failures = outside = total = 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            for fmt in FORMATS:
                try:
                    timestamp = datetime.strptime(row["센서 시간"].strip(), fmt)
                    break
                except ValueError:
                    continue
            else:
                parse_failures += 1
                continue
            if not start <= timestamp < end:
                outside += 1
                continue
            sensor = row["시리얼"]
            h = int((timestamp - start).total_seconds() // 3600)
            values = tuple(float(row[k]) if row[k].strip() else None for k in FIELDS)
            if not sensor or h in by_sensor[sensor]:
                raise ValueError("Missing sensor ID or duplicate sensor-hour record.")
            by_sensor[sensor][h] = values
            by_hour[h][sensor] = values
            daily[timestamp.date()] += int(values[1] is not None and values[1] >= 90)

    if not by_sensor:
        raise ValueError("No records in the requested period.")
    r1, r2, r3, r4 = set(), set(), set(), set()
    medians = {}
    for h, observations in by_hour.items():
        values = [v[0] for v in observations.values() if v[0] is not None]
        if values:
            medians[h] = median(values)
    for sensor, observations in by_sensor.items():
        for k in range(4):
            unique = {v[k] for v in observations.values() if v[k] is not None}
            if len(unique) == 1:
                r1.add((sensor, k))
            if unique and any(len(g) > 24 for g in runs(h for h, v in observations.items() if v[k] is None)):
                r2.add((sensor, k))
        if len(observations) < expected_hours * .9:
            r3.add(sensor)
        if any(len(g) >= 6 for g in runs(
            h for h, v in observations.items() if v[0] is not None and v[0] - medians[h] >= 5 - 1e-9
        )):
            r4.add(sensor)
    normal = median(len(by_hour[h]) for h in range(expected_hours))
    r5 = {h for h in range(expected_hours) if len(by_hour[h]) < normal / 2}
    env = []
    for h in range(expected_hours):
        values = [v[1] for v in by_hour[h].values() if v[1] is not None]
        if len(by_hour[h]) >= normal / 2 and values and median(values) >= 90:
            env.append(h)
    suspects = {s for s, k in r1 | r2} | r3 | r4
    counts = dict(zip(
        ("R1_constant", "R2_blank", "R3_coverage", "R4_temperature", "R5_network"),
        map(len, (r1, r2, r3, r4, r5)),
    ))
    return {
        "raw_rows": total,
        "parse_failures": parse_failures,
        "outside_period": outside,
        "original_humidity_alarms": sum(daily.values()),
        "rule_counts": counts,
        "rule_alarm_total": sum(counts.values()),
        "suspect_sensors": len(suspects),
        "network_alerts": len(r5),
        "merged_alerts": len(suspects) + len(r5),
        "proposed_alerts": len(suspects) + len(r5) + len(runs(env)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--start", default="2026-11-30")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--expected", type=Path)
    args = p.parse_args()
    if args.days < 1:
        p.error("--days must be positive")
    result = verify(args.csv, datetime.strptime(args.start, "%Y-%m-%d"), args.days)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.expected:
        expected = json.loads(args.expected.read_text(encoding="utf-8"))
        differences = {key: (expected.get(key), value) for key, value in result.items() if expected.get(key) != value}
        if differences:
            raise SystemExit(f"Verification failed: {differences}")
        print("PASS: all verification metrics match the primary analysis.")


if __name__ == "__main__":
    main()
