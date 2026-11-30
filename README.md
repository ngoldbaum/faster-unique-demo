# A faster `np.unique`: demo

The `numpy` submodule holds a proposed change to `np.unique`: lookup tables
for integers in a small range, a faster hash set, optional results
(`return_counts`, `return_inverse`, `return_index`) without sorting, and a
fallback to sorting when hashing would not pay. This repository compares it
with NumPy `main` on four real label datasets.

![np.unique on main and with the change, on four datasets](summary.png)

On an Apple M1 the `np.unique` call is 2.2x to 22x faster, and 1.4x to 15x
faster when reading the file is counted too.
[`demo-executed-apple-m1.ipynb`](demo-executed-apple-m1.ipynb) is the notebook
with its outputs from that run, made with `DEMO_STATIC=1` so that it shows
still frames where the live notebook has a movie player. It starts with the
measurements on real data, and its first part makes the figure.

## How it works

![The steps of the new np.unique](assets/algorithm.png)

The last part of the notebook builds these steps in Python, for 64 bit
integers: a short function for each, and a small `np.unique` that chains them.
The hash set is the real one. A Cython cell wraps `ankerl::unordered_dense`,
the library the change uses, from the header in the submodule.

[`unique_reference.py`](unique_reference.py) is the complete algorithm in
Python, with every type and option: the same steps as `unique.cpp` under the
same names, making the same decisions from the same tuning values.
`unique_reference.explain(a)` lists the steps a call takes.

    pixi run -e pr python check_reference.py

compares it with the `np.unique` of the submodule, for equal results and for
giving up on hashing at the same arrays.

## Real workloads

[`workloads.py`](workloads.py) times 46 `np.unique` calls on arrays taken from
eight public sources: the four label volumes of the notebook, the label
columns of Covertype and KDD Cup 1999, New York taxi trips, the ClickBench web
log, two tables of the Public BI Benchmark, two SNAP graphs and a Wikipedia
text. Each is the call that an analysis of that data makes. It reports the
geometric mean of the speedups over `main`, over the calls and over the
sources. On an Apple M1 that is 6.4x and 7.2x, and no call is more than 5% slower.

    pixi run workloads             # downloads and prepares the arrays, about 420 MB
    pixi run python workloads.py run

## Running it

    git clone --recurse-submodules <this repository>
    pixi run data      # downloads the data
    pixi run lab       # builds both NumPy variants, then opens demo.ipynb
    pixi run plot      # writes summary.png

The whole notebook takes about 25 minutes to run. With `DEMO_QUICK=1` in the
environment it takes about five: it loads every fourth frame of the movies,
draws the summary figure and the 46 calls from the timings of the last full
run (`summary-timings.json`, `workloads-timings.json`), and uses fewer arrays
in its last plot.

`pixi.toml` defines three environments:

| environment | NumPy |
|---|---|
| `main` | upstream `main`, built from source |
| `pr` | the `numpy` submodule: the same commit plus the `np.unique` changes |
| `default` | a release, with JupyterLab and Cython; the notebook runs here and starts the other two |

Needs [pixi](https://pixi.sh), git and a C and C++ compiler, on Linux or macOS,
with about 6 GB of disk. The first run compiles NumPy twice, which takes about
ten minutes.

`pixi run data` fetches 260 MB from the publishers named at the end of the
notebook, and the *C. elegans* movies, which come as a 3.4 GB archive from a
slow server (allow an hour). The embryo cells load both movies into 8.6 GB of
shared memory; set `FRAME_STEP = 2` in the notebook to halve that.

After changing the submodule, rebuild with `pixi reinstall -e pr numpy`.

The notebook's timing and plotting code is in `demo_helpers.py`. The plots
call the two builds `main` and `this PR`.

## License

The code in this repository is under the MIT license (see `LICENSE`). The
`numpy` submodule has NumPy's own license. The datasets keep the terms of
their publishers, which are named at the end of the notebook, and so do the
images derived from them in `assets`, `summary.png` and the executed notebook.
