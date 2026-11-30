# A faster `np.unique`: demo

The `numpy` submodule holds a proposed change to `np.unique`: lookup tables
for integers in a small range, a faster hash set, optional results
(`return_counts`, `return_inverse`, `return_index`) without sorting, and a
fallback to sorting when hashing would not pay. This repository compares it
with NumPy `main` on four real label datasets.

![np.unique on main and with the change, on four datasets](summary.png)

On an Apple M1 the `np.unique` call is 2.2x to 24x faster, and 1.4x to 15x
faster when reading the file is counted too.
[`demo-executed-apple-m1.ipynb`](demo-executed-apple-m1.ipynb) is the notebook
with its outputs from that run, made with `DEMO_STATIC=1` so that it shows
still frames where the live notebook has a movie player. Its last section makes
the figure.

## How it works

[`unique_reference.py`](unique_reference.py) is the whole algorithm in Python:
the same steps as `unique.cpp` under the same names, making the same decisions
from the same tuning values. It is slower, but its time grows in the same way
with the size of the array and the number of distinct values. The section
"The whole algorithm" of the notebook walks through it, and
`unique_reference.explain(a)` lists the steps a call takes.

    pixi run -e tables python check_reference.py

compares it with the `np.unique` of the submodule, for equal results and for
giving up on hashing at the same arrays.

## Real workloads

[`workloads.py`](workloads.py) times 46 `np.unique` calls on arrays taken from
eight public sources: the four label volumes of the notebook, the label
columns of Covertype and KDD Cup 1999, New York taxi trips, the ClickBench web
log, two tables of the Public BI Benchmark, two SNAP graphs and a Wikipedia
text. Each is the call that an analysis of that data makes. It reports the
geometric mean of the speedups over `main`, over the calls and over the
sources. On an Apple M1 that is 6.5x and 7.2x, and no call is slower.

    pixi run workloads             # downloads and prepares the arrays, about 420 MB
    pixi run python workloads.py run

## Running it

    git clone --recurse-submodules <this repository>
    pixi run data      # downloads the data
    pixi run lab       # builds both NumPy variants, then opens demo.ipynb
    pixi run plot      # writes summary.png

`pixi.toml` defines three environments:

| environment | NumPy |
|---|---|
| `main` | upstream `main`, built from source |
| `tables` | the `numpy` submodule: the same commit plus the `np.unique` changes |
| `default` | a release, with JupyterLab; the notebook runs here and starts the other two |

Needs [pixi](https://pixi.sh), git and a C and C++ compiler, on Linux or macOS,
with about 6 GB of disk. The first run compiles NumPy twice, which takes about
ten minutes.

`pixi run data` fetches 260 MB from the publishers named at the end of the
notebook, and the *C. elegans* movies, which come as a 3.4 GB archive from a
slow server (allow an hour). The embryo cells load both movies into 8.6 GB of
shared memory; set `FRAME_STEP = 2` in the notebook to halve that.

After changing the submodule, rebuild with `pixi reinstall -e tables numpy`.

## License

The code in this repository is under the MIT license (see `LICENSE`). The
`numpy` submodule has NumPy's own license. The datasets keep the terms of
their publishers, which are named at the end of the notebook, and so do the
images derived from them in `assets`, `summary.png` and the executed notebook.
