import csv, os

here = os.path.dirname(os.path.abspath(__file__))

for name in ["families", "individuals"]:
    with open(os.path.join(here, name + ".csv")) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["frame"]))
    times = [float(r["time_s"]) for r in rows]
    groups = [r["group"].strip() for r in rows]

    out_path = os.path.join(here, name[:3] + "_int.csv")   # fam_int.csv, ind_int.csv
    if os.path.exists(out_path):
        raise SystemExit(out_path + " already exists, not overwriting.")

    n_diff = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "interval_s", "Different"])
        for t1, t2, g1, g2 in zip(times, times[1:], groups, groups[1:]):
            different = g1 != g2
            n_diff += different
            w.writerow([round(t1, 1), round(t2 - t1, 1), "TRUE" if different else "FALSE"])

    print(name, ":", len(times), "people,", len(times) - 1, "intervals,",
          n_diff, "between different groups")