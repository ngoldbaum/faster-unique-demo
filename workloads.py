"""np.unique on real data: a suite of calls that people make, timed per build.

    python workloads.py fetch      download the public datasets (about 420 MB)
    python workloads.py prepare    turn their columns into arrays (needs pandas, pyarrow, tifffile)
    python workloads.py run        time every call in each build, print the geometric means

Each workload is an array taken from a public dataset as it comes, and the
np.unique call that an analysis of it makes: the classes of a label column,
the categories of a table column and their counts, the nodes of an edge list
renumbered, the vocabulary of a text. None was constructed to make one of the
algorithms look good or bad. The four label volumes of the notebook are in it
too; `pixi run data` fetches those.

`run` reports the speedup over the first build for every call, the geometric
mean over all calls, and the geometric mean of the per-source means, in which
a dataset with many columns counts once.
"""
import argparse
import gzip
import json
import math
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "workloads"
RAW = OUT / "raw"

SOURCES = {
    "yellow_tripdata_2024-01.parquet":
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
    "hits_0.parquet":
        "https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_0.parquet",
    "web-Google.txt.gz": "https://snap.stanford.edu/data/web-Google.txt.gz",
    "twitter_combined.txt.gz": "https://snap.stanford.edu/data/twitter_combined.txt.gz",
    "text8.zip": "http://mattmahoney.net/dc/text8.zip",
    "Food_1.csv.bz2": "http://event.cwi.nl/da/PublicBIbenchmark/Food/Food_1.csv.bz2",
    "CityMaxCapita_1.csv.bz2":
        "http://event.cwi.nl/da/PublicBIbenchmark/CityMaxCapita/CityMaxCapita_1.csv.bz2",
    "covtype.data.gz":
        "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz",
    # the copy that sklearn.datasets.fetch_kddcup99 downloads
    "kddcup.data.gz": "https://ndownloader.figshare.com/files/5976045",
}

VALUES, COUNTS, INVERSE, INDEX = "", "return_counts=True", "return_inverse=True", "return_index=True"

# source: [(array, call, what the call is for)]
WORKLOADS = {
    "label volumes (the notebook)": [
        ("embryo_frame", COUNTS, "the volume of every nucleus in a frame"),
        ("cremi_neuron_ids", INVERSE, "relabel neurons to consecutive IDs"),
        ("allen_annotation_25", COUNTS, "the volume of every brain region"),
        ("worldcover_part", COUNTS, "the area of every land cover class"),
    ],
    "Covertype (UCI), as scikit-learn uses labels": [
        ("covtype_labels", VALUES, "the classes of a label column"),
        ("covtype_labels", INVERSE, "encode the labels (LabelEncoder)"),
        ("covtype_labels", COUNTS, "class balance"),
        ("covtype_elevation", VALUES, "the split candidates of a feature"),
    ],
    "KDD Cup 1999 network connections": [
        ("kdd_labels", VALUES, "the classes of a string label column"),
        ("kdd_labels", INVERSE, "encode the string labels (LabelEncoder)"),
        ("kdd_labels", COUNTS, "class balance"),
        ("kdd_service", COUNTS, "connections per service"),
        ("kdd_protocol", INVERSE, "encode a categorical feature"),
        ("kdd_src_bytes", VALUES, "the distinct values of a numeric feature"),
    ],
    "NYC yellow taxi trips, January 2024": [
        ("taxi_pickup_zone", COUNTS, "trips per pickup zone"),
        ("taxi_passenger_count", COUNTS, "trips by passenger count, with missing values"),
        ("taxi_payment_type", VALUES, "the payment types"),
        ("taxi_fare_amount", VALUES, "the distinct fares"),
        ("taxi_trip_distance", COUNTS, "trips by distance"),
        ("taxi_pickup_time", VALUES, "the distinct pickup times"),
        ("taxi_pickup_day", COUNTS, "trips per day"),
        ("taxi_store_and_fwd_flag", COUNTS, "trips by a one letter flag"),
    ],
    "ClickBench hits, first million rows": [
        ("hits_user_id", VALUES, "the distinct users"),
        ("hits_user_id", INVERSE, "number the users (factorize)"),
        ("hits_region_id", COUNTS, "hits per region"),
        ("hits_counter_id", COUNTS, "hits per counter"),
        ("hits_event_time", VALUES, "the distinct event times"),
        ("hits_resolution_width", COUNTS, "hits by screen width"),
        ("hits_search_phrase", COUNTS, "the search phrases and how often each occurs"),
        ("hits_url", VALUES, "the distinct URLs"),
        ("hits_phone_model", COUNTS, "hits by phone model"),
    ],
    "Public BI Benchmark, tables Food_1 and CityMaxCapita_1": [
        ("food_application", COUNTS, "rows per application"),
        ("food_device", INVERSE, "encode the device column"),
        ("food_activity_sec", VALUES, "the distinct durations"),
        ("food_volume_total_bytes", VALUES, "the distinct volumes"),
        ("city_language", COUNTS, "tweets per language"),
        ("city_twitter_client", COUNTS, "tweets per client"),
        ("city_followers", VALUES, "the distinct follower counts"),
        ("city_username", INVERSE, "number the users"),
        ("city_created", VALUES, "the distinct creation times"),
    ],
    "SNAP graphs": [
        ("web_google_edges", INVERSE, "renumber the nodes of an edge list"),
        ("web_google_sources", COUNTS, "the out-degree of every node"),
        ("twitter_edges", INVERSE, "renumber the nodes of an edge list with large IDs"),
        ("twitter_sources", COUNTS, "the out-degree of every node"),
    ],
    "text8 (Wikipedia text)": [
        ("text8_words", COUNTS, "the vocabulary and its word counts"),
        ("text8_words", INVERSE, "token IDs for every word"),
    ],
}


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = RAW / name
        if not target.exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, target)


def prepare():
    import numpy as np
    import pandas as pd
    import tifffile

    def save(name, array):
        array = np.ascontiguousarray(array)
        # variable width strings are stored as objects and loaded as StringDType
        np.save(OUT / f"{name}.npy", array, allow_pickle=array.dtype == object)
        print(f"{name:28s} {array.dtype!s:16s} {array.size:>12,}")

    frames = sorted((DATA / "celegans" / "01").glob("man_seg*.tif"))
    save("embryo_frame", tifffile.imread(frames[150]))
    for name in ("cremi_neuron_ids", "allen_annotation_25"):
        (OUT / f"{name}.npy").unlink(missing_ok=True)
        (OUT / f"{name}.npy").symlink_to(DATA / f"{name}.npy")
    save("worldcover_part", np.load(DATA / "worldcover_N39W108.npy", mmap_mode="r")[:12000, :15000])

    covtype = np.loadtxt(gzip.open(RAW / "covtype.data.gz"), delimiter=",", dtype=np.int64)
    save("covtype_labels", covtype[:, -1])
    save("covtype_elevation", covtype[:, 0])

    kdd = pd.read_csv(RAW / "kddcup.data.gz", header=None, usecols=[1, 2, 4, 41])
    save("kdd_labels", kdd[41].to_numpy().astype("S"))
    save("kdd_service", kdd[2].to_numpy().astype("U"))
    save("kdd_protocol", kdd[1].to_numpy().astype("U"))
    save("kdd_src_bytes", kdd[4].to_numpy())

    taxi = pd.read_parquet(RAW / "yellow_tripdata_2024-01.parquet")
    save("taxi_pickup_zone", taxi["PULocationID"].to_numpy())
    save("taxi_passenger_count", taxi["passenger_count"].to_numpy(dtype=np.float64, na_value=np.nan))
    save("taxi_payment_type", taxi["payment_type"].to_numpy())
    save("taxi_fare_amount", taxi["fare_amount"].to_numpy())
    save("taxi_trip_distance", taxi["trip_distance"].to_numpy())
    save("taxi_pickup_time", taxi["tpep_pickup_datetime"].to_numpy())
    save("taxi_pickup_day", taxi["tpep_pickup_datetime"].to_numpy().astype("M8[D]"))
    save("taxi_store_and_fwd_flag", taxi["store_and_fwd_flag"].fillna("").to_numpy().astype("U1"))

    hits = pd.read_parquet(RAW / "hits_0.parquet", columns=[
        "UserID", "RegionID", "CounterID", "EventTime", "ResolutionWidth", "SearchPhrase", "URL",
        "MobilePhoneModel"])
    save("hits_user_id", hits["UserID"].to_numpy())
    save("hits_region_id", hits["RegionID"].to_numpy())
    save("hits_counter_id", hits["CounterID"].to_numpy())
    save("hits_event_time", hits["EventTime"].to_numpy())
    save("hits_resolution_width", hits["ResolutionWidth"].to_numpy())
    save("hits_search_phrase", hits["SearchPhrase"].str.decode("utf-8", errors="replace").to_numpy(dtype=object))
    save("hits_url", hits["URL"].str.decode("utf-8", errors="replace").to_numpy(dtype=object))
    save("hits_phone_model", hits["MobilePhoneModel"].to_numpy().astype("S"))

    def bi_table(name):
        columns = [line.split('"')[1] for line in (RAW / f"{name}.table.sql").read_text().splitlines()
                   if line.startswith("  ")]
        return pd.read_csv(RAW / f"{name}.csv.bz2", sep="|", names=columns, na_values=["null"],
                           keep_default_na=False, low_memory=False)

    for name in ("Food_1", "CityMaxCapita_1"):
        schema = RAW / f"{name}.table.sql"
        if not schema.exists():
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/cwida/public_bi_benchmark/master/benchmark/"
                f"{name.split('_')[0]}/tables/{name}.table.sql", schema)
    food = bi_table("Food_1")
    save("food_application", food["application"].fillna("").to_numpy().astype("U"))
    save("food_device", food["device"].astype(str).to_numpy().astype("U"))
    save("food_activity_sec", food["activity_sec"].to_numpy())
    save("food_volume_total_bytes", food["volume_total_bytes"].to_numpy())
    city = bi_table("CityMaxCapita_1")
    save("city_language", city["Language"].fillna("").to_numpy().astype("U"))
    save("city_twitter_client", city["Twitter Client"].fillna("").to_numpy().astype("U"))
    save("city_followers", city["Followers"].to_numpy())
    save("city_username", city["Username"].fillna("").astype(str).to_numpy().astype("U"))
    save("city_created", city["Created Date/Time"].to_numpy())

    for name, file in (("web_google", "web-Google.txt.gz"), ("twitter", "twitter_combined.txt.gz")):
        edges = pd.read_csv(RAW / file, sep=r"\s+", comment="#", header=None).to_numpy()
        save(f"{name}_edges", edges)
        save(f"{name}_sources", edges[:, 0])

    with zipfile.ZipFile(RAW / "text8.zip") as archive:
        words = archive.read("text8").decode().split()
    save("text8_words", np.array(words[:3_000_000]))


# Runs in each build: time one call per line of input, best of a few.
WORKER = r"""
import json, sys, time
import numpy as np
for line in sys.stdin:
    path, call = json.loads(line)
    a = np.load(path, allow_pickle=True)
    if a.dtype == object:
        a = a.astype("T")
    function = eval("lambda a: np.unique(a" + (", " + call if call else "") + ")")
    best, spent, runs = float("inf"), 0.0, 0
    while runs < 3 or (spent < 1.0 and runs < 20):
        start = time.perf_counter()
        out = function(a)
        elapsed = time.perf_counter() - start
        best, spent, runs = min(best, elapsed), spent + elapsed, runs + 1
    values = out[0] if isinstance(out, tuple) else out
    print(json.dumps({"seconds": best, "distinct": int(values.size), "size": int(a.size),
                      "dtype": str(a.dtype)}), flush=True)
"""


def time_build(python, env=None):
    jobs = [(str(OUT / f"{array}.npy"), call) for calls in WORKLOADS.values() for array, call, _ in calls]
    out = subprocess.run([python, "-c", WORKER], input="\n".join(json.dumps(job) for job in jobs),
                         capture_output=True, text=True, check=True, cwd=OUT, env=env)
    return [json.loads(line) for line in out.stdout.splitlines()]


def geometric_mean(values):
    return math.exp(sum(map(math.log, values)) / len(values))


def run(builds, save_to=None):
    """`builds` maps a name to a Python executable, or to (executable, environment)."""
    timings = {}
    for name, python in builds.items():
        python, env = python if isinstance(python, tuple) else (python, None)
        print("timing", name, file=sys.stderr)
        timings[name] = time_build(python, env)
    names = list(builds)
    base = names[0]
    rows, i = [], 0
    for source, calls in WORKLOADS.items():
        for array, call, purpose in calls:
            row = {"source": source, "array": array, "call": call or "values", "purpose": purpose,
                   **{k: timings[base][i][k] for k in ("size", "distinct", "dtype")},
                   "ms": {name: timings[name][i]["seconds"] * 1e3 for name in names}}
            rows.append(row)
            i += 1
    print(f"{'array':26s} {'dtype':15s} {'size':>12s} {'distinct':>10s} {'results':8s}"
          + "".join(f"{name + ' ms':>14s}" for name in names)
          + "".join(f"{name + ' x':>12s}" for name in names[1:]))
    for source in WORKLOADS:
        print(source)
        for row in (r for r in rows if r["source"] == source):
            print(f"  {row['array']:24s} {row['dtype']:15s} {row['size']:>12,} {row['distinct']:>10,} "
                  f"{row['call'].replace('return_', '').replace('=True', ''):8s}"
                  + "".join(f"{row['ms'][name]:14.3f}" for name in names)
                  + "".join(f"{row['ms'][base] / row['ms'][name]:12.2f}" for name in names[1:]))
    summary = {}
    for name in names[1:]:
        speedups = {source: [r["ms"][base] / r["ms"][name] for r in rows if r["source"] == source]
                    for source in WORKLOADS}
        everything = [s for values in speedups.values() for s in values]
        summary[name] = {
            "all calls": geometric_mean(everything),
            "per source": geometric_mean([geometric_mean(values) for values in speedups.values()]),
            "slower calls": sum(s < 1 / 1.05 for s in everything),
            "slowest": min(everything),
            "fastest": max(everything),
        }
        print(f"\n{name} against {base}: geometric mean speedup {summary[name]['all calls']:.2f}x over "
              f"{len(everything)} calls, {summary[name]['per source']:.2f}x over the {len(speedups)} sources; "
              f"from {summary[name]['slowest']:.2f}x to {summary[name]['fastest']:.1f}x, "
              f"{summary[name]['slower calls']} calls more than 5% slower")
    if save_to:
        Path(save_to).write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fetch", "prepare", "run"])
    parser.add_argument("--build", action="append", metavar="NAME=PYTHON",
                        help="a build to time, the first being the baseline "
                             "(default: the main and pr environments)")
    parser.add_argument("--save", help="write the timings to this JSON file")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "prepare":
        prepare()
    else:
        builds = dict(b.split("=", 1) for b in args.build) if args.build else {
            name: str(HERE / f".pixi/envs/{env}/bin/python") for name, env in (("main", "main"), ("this PR", "pr"))}
        run(builds, args.save)
