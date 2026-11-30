"""What demo.ipynb needs but does not show: timing a call in each build of
NumPy, the embryo movie, and the plots.

Two builds are compared, each in a process of its own:

    main       NumPy main                         .pixi/envs/main
    this PR    the `numpy` submodule              .pixi/envs/pr
"""
import base64
import io
import json
import os
import subprocess
import time
from multiprocessing import shared_memory
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
BUILDS = {"main": HERE / ".pixi/envs/main/bin/python", "this PR": HERE / ".pixi/envs/pr/bin/python"}
PYTHON = "Python sketch"
# DEMO_QUICK=1 in the environment runs the notebook in about five minutes: every
# fourth frame of the movies, the saved timings of the summary figure and of
# the 46 calls, and fewer arrays in the last plot.
QUICK = bool(os.environ.get("DEMO_QUICK"))
WORKLOAD_TIMINGS = HERE / "workloads-timings.json"
# grey and blue are the C++ of the two builds, green is Python run by the notebook
COLORS = {"main": "#9aa0a6", "this PR": "#1a73e8", PYTHON: "#188038",
          "main (C++)": "#9aa0a6", "this PR (C++)": "#1a73e8"}
EMBRYO_COLOURS = ["#1a73e8", "#e8710a"]
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------- timing ----

# Runs in each build: time a call a few times, and record how far the
# process's memory rises above its level before the first call.
WORKER = r"""
import json, resource, sys, time
import numpy as np

def peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024

a = np.load(sys.argv[1])
call = eval("lambda a: " + sys.argv[2])
before = peak_rss()
times = []
for _ in range(int(sys.argv[3])):
    t0 = time.perf_counter()
    out = call(a)
    out = out[0] if isinstance(out, tuple) else out
    times.append(time.perf_counter() - t0)
    if len(times) == 1:
        extra = peak_rss() - before
print(json.dumps({"seconds": min(times), "extra_bytes": extra, "distinct": int(out.size),
                  "numpy": np.__version__}))
"""


def show_builds():
    for name, python in BUILDS.items():
        version = subprocess.run([python, "-c", "import numpy; print(numpy.__version__)"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        print(f"{name:8s} numpy {version}   {python.relative_to(HERE).parents[1]}")


def bench(array, call="np.unique(a)", repeats=3, builds=None):
    """Time `call` in each build, on an array or on the path of a .npy file."""
    path = array if isinstance(array, Path) else DATA / "tmp_array.npy"
    if path is not array:
        np.save(path, array)
    results = {}
    for name in builds or BUILDS:
        out = subprocess.run([BUILDS[name], "-c", WORKER, path, call, str(repeats)],
                             capture_output=True, text=True, check=True, cwd=DATA)
        results[name] = json.loads(out.stdout)
    if path is not array:
        path.unlink()
    return results


def seconds(function, *args, repeats=3):
    """The best time of a Python function in this process."""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        function(*args)
        best = min(best, time.perf_counter() - t0)
    return best


def speedup(results):
    return f"{results['main']['seconds'] / results['this PR']['seconds']:.1f}x"


def bars(values, unit, title):
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(values) + 0.9))
    names = list(values)
    ax.barh(names, [values[n] for n in names], color=[COLORS[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel(unit)
    ax.set_title(title, loc="left")
    for i, n in enumerate(names):
        shown = f"{values[n]:,.0f}" if values[n] >= 100 else f"{values[n]:.3g}"
        ax.text(values[n], i, f"  {shown} {unit}", va="center")
    ax.set_xlim(0, max(values.values()) * 1.25)
    plt.show()


def time_bars(results, title):
    """The time of one call in the two builds, and how much faster the second is."""
    bars({name: r["seconds"] for name, r in results.items()}, "s", f"{title}: time of np.unique")
    print(f"this PR is {speedup(results)} faster than main")


def memory_bars(results, title):
    bars({name: r["extra_bytes"] / 2**20 for name, r in results.items()}, "MB",
         f"{title}: extra memory while it runs")


def lines(x, results, xlabel, title, log=False):
    """One line per build, for the same call on a series of arrays."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for build in BUILDS:
        ax.plot(x, [r[build]["seconds"] * 1e3 for r in results], "o-", label=build, color=COLORS[build],
                linewidth=3)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ms")
    ax.legend(frameon=False)
    ax.set_title(title, loc="left")
    plt.show()


def grouped_bars(results, title):
    """One group per array, a bar per build, with the speedup above the second."""
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(results))
    width = 0.8 / len(BUILDS)
    for i, build in enumerate(BUILDS):
        offset = (i - (len(BUILDS) - 1) / 2) * width
        ms = [r[build]["seconds"] * 1e3 for r in results.values()]
        ax.bar(x + offset, ms, width, label=build, color=COLORS[build])
        if build != "main":
            for j, r in enumerate(results.values()):
                ax.text(j + offset, ms[j], f"{r['main']['seconds'] / r[build]['seconds']:.0f}x",
                        ha="center", va="bottom", fontsize=12)
    ax.set_xticks(x, list(results))
    ax.set_ylabel("ms")
    ax.legend(frameon=False)
    ax.set_title(title, loc="left")
    plt.show()


# ---------------------------------------------------------- the embryo ----

FRAME_STEP = 1      # 2 loads every other frame: half the memory, half the waiting
SHARED, MOVIES, JPEGS = {}, {}, []

PLAYER = """
<div style="font: 16px sans-serif; max-width: 900px">
  <img id="embryo-frame" style="width: 100%; display: block">
  <div style="display: flex; align-items: center; gap: 12px; margin-top: 8px">
    <button id="embryo-play" style="font-size: 16px; padding: 4px 16px">&#9654; play</button>
    <input id="embryo-slider" type="range" min="0" max="LAST_FRAME" value="0" style="flex: 1">
    <span id="embryo-label" style="min-width: 6em">frame 0</span>
  </div>
</div>
<script>
(function () {
  const frames = FRAME_DATA, step = FRAME_STEP;
  const image = document.getElementById("embryo-frame"), slider = document.getElementById("embryo-slider");
  const label = document.getElementById("embryo-label"), button = document.getElementById("embryo-play");
  let timer = null;
  function show(i) {
    image.src = "data:image/jpeg;base64," + frames[i];
    slider.value = i;
    label.textContent = "frame " + i * step;
  }
  function stop() { clearInterval(timer); timer = null; button.innerHTML = "&#9654; play"; }
  button.onclick = function () {
    if (timer) { stop(); return; }
    if (+slider.value >= frames.length - 1) { show(0); }
    button.innerHTML = "&#10074;&#10074; pause";
    timer = setInterval(function () {
      if (+slider.value >= frames.length - 1) { stop(); } else { show(+slider.value + 1); }
    }, 60);
  };
  slider.oninput = function () { show(+slider.value); };
  show(0);
})();
</script>
"""


def free_movies():
    MOVIES.clear()
    for block in SHARED.values():
        block.close()
        block.unlink()
    SHARED.clear()


def load_movies(frame_step=1):
    """Read both movies into shared memory, 8.6 GB, where each build finds
    them already loaded, and prepare the frames of the player."""
    import tifffile
    from matplotlib import colormaps
    from PIL import Image

    global FRAME_STEP
    FRAME_STEP = 4 if QUICK and frame_step == 1 else frame_step
    free_movies()
    for name, folder in (("embryo 1", "01"), ("embryo 2", "02")):
        files = sorted((DATA / "celegans" / folder).glob("man_seg*.tif"))[::FRAME_STEP]
        first = tifffile.imread(files[0])
        shape = (len(files), *first.shape)
        SHARED[name] = shared_memory.SharedMemory(create=True, size=int(np.prod(shape)) * first.itemsize)
        MOVIES[name] = np.ndarray(shape, dtype=first.dtype, buffer=SHARED[name].buf)
        for i, file in enumerate(files):
            MOVIES[name][i] = tifffile.imread(file)
        print(f"{name}: {shape[0]} frames of {shape[1:]} {first.dtype}, {MOVIES[name].nbytes / 2**30:.1f} GB")

    # the microscope image beside the labels, one JPEG per frame
    raw = np.load(HERE / "assets/embryo1_projections.npz")["projections"][::FRAME_STEP]
    magma = (colormaps["magma"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    label_colours = np.vstack([[0, 0, 0], (colormaps["tab20"](np.arange(1, 4000) * 7 % 20)[:, :3] * 255)])
    label_colours = label_colours.astype(np.uint8)
    JPEGS.clear()
    for image, labels in zip(raw, MOVIES["embryo 1"]):
        side_by_side = np.hstack([magma[image], label_colours[labels.max(axis=0)[::2, ::2]]])
        buffer = io.BytesIO()
        Image.fromarray(side_by_side).save(buffer, format="JPEG", quality=85)
        JPEGS.append(base64.b64encode(buffer.getvalue()).decode())


def show_movie():
    """The player needs a live notebook. With DEMO_STATIC=1 in the environment
    four frames are shown instead, for the executed copy in the repository:
    GitHub does not run the player's script."""
    from IPython.display import HTML, display
    from PIL import Image

    if os.environ.get("DEMO_STATIC"):
        fig, axes = plt.subplots(2, 2, figsize=(14, 5.6))
        for ax, i in zip(axes.flat, np.linspace(0, len(JPEGS) - 1, 4).astype(int)):
            ax.imshow(Image.open(io.BytesIO(base64.b64decode(JPEGS[i]))))
            ax.set_title(f"frame {i * FRAME_STEP}", loc="left")
            ax.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        display(HTML(PLAYER.replace("LAST_FRAME", str(len(JPEGS) - 1)).replace("FRAME_DATA", json.dumps(JPEGS))
                     .replace("FRAME_STEP", str(FRAME_STEP))))


# Runs in one build: count the labels of every frame, timing only np.unique,
# and report each frame as it is done.
MOVIE_WORKER = r"""
import json, os, sys, time
from multiprocessing import shared_memory
import numpy as np
movies = []
for name, dtype, shape in json.loads(sys.argv[1]):
    block = shared_memory.SharedMemory(name=name, track=False)
    movies.append((block, np.ndarray(shape, dtype=dtype, buffer=block.buf)))
print("ready", flush=True)
seconds = 0.0
for index, (block, movie) in enumerate(movies):
    for frame in movie:
        frame.reshape(-1)[::2048].sum()                    # map the frame's pages into this process
        t0 = time.perf_counter()
        ids, volumes = np.unique(frame, return_counts=True)  # each nucleus and its volume in voxels
        cells = ids.size - 1                               # label 0 is the background
        seconds += time.perf_counter() - t0
        print(index, cells, seconds, flush=True)
os._exit(0)
"""


def draw_progress(build, counts, seconds, done):
    """The growth curves so far, a progress bar and the time spent in np.unique, as SVG."""
    width, height, left, top = 760, 300, 70, 20
    longest, tallest = max(len(m) for m in MOVIES.values()), 400
    total, counted = sum(len(m) for m in MOVIES.values()), sum(len(v) for v in counts)
    x = lambda i: left + i * (width - left - 20) / (longest - 1)
    y = lambda v: top + (height - top - 50) * (1 - v / tallest)
    parts = [f'<svg viewBox="0 0 {width} {height + 50}" style="width: 100%; max-width: 900px; font: 16px sans-serif">',
             f'<line x1="{left}" y1="{y(0)}" x2="{width - 20}" y2="{y(0)}" stroke="#888"/>',
             f'<line x1="{left}" y1="{y(0)}" x2="{left}" y2="{top}" stroke="#888"/>']
    for v in (0, 100, 200, 300, 400):
        parts.append(f'<text x="{left - 8}" y="{y(v) + 5}" text-anchor="end" fill="#666">{v}</text>')
    parts.append(f'<text x="{left}" y="{height - 12}" fill="#666">frame</text>')
    parts.append(f'<text x="{left + 8}" y="{top + 14}" fill="#666">cells</text>')
    for values, colour, name in zip(counts, EMBRYO_COLOURS, MOVIES):
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="3.5"/>')
        if values:
            parts.append(f'<text x="{x(len(values) - 1) + 6:.1f}" y="{y(values[-1]) + 5:.1f}" fill="{colour}">{name}</text>')
    bar = (width - left - 20) * counted / total
    parts.append(f'<rect x="{left}" y="{height + 8}" width="{width - left - 20}" height="14" fill="#e8eaed"/>')
    parts.append(f'<rect x="{left}" y="{height + 8}" width="{bar:.1f}" height="14" fill="{COLORS[build]}"/>')
    weight = "bold" if done else "normal"
    parts.append(f'<text x="{width - 20}" y="{top + 30}" text-anchor="end" font-size="34" font-weight="{weight}" '
                 f'fill="{COLORS[build]}">{seconds:.1f} s</text>')
    parts.append(f'<text x="{width - 20}" y="{top + 54}" text-anchor="end" fill="#666">'
                 f'{build}: np.unique on {counted} of {total} frames</text>')
    return "".join(parts) + "</svg>"


def count_cells(build):
    """Count the cells of every frame in one build, drawing the result as it comes in."""
    from IPython.display import HTML, display

    blocks = json.dumps([(SHARED[name].name, MOVIES[name].dtype.str, MOVIES[name].shape) for name in MOVIES])
    worker = subprocess.Popen([BUILDS[build], "-c", MOVIE_WORKER, blocks], stdout=subprocess.PIPE, text=True)
    assert worker.stdout.readline().strip() == "ready"
    counts, spent, drawn = [[] for _ in MOVIES], 0.0, 0.0
    shown = display(HTML(draw_progress(build, counts, spent, False)), display_id=True)
    for line in worker.stdout:
        index, cells, spent = line.split()
        counts[int(index)].append(int(cells))
        spent = float(spent)
        if time.perf_counter() - drawn > 0.04:
            shown.update(HTML(draw_progress(build, counts, spent, False)))
            drawn = time.perf_counter()
    worker.wait()
    shown.update(HTML(draw_progress(build, counts, spent, True)))
    return {"seconds": spent, "counts": counts}


def plot_embryos(results):
    assert results["main"]["counts"] == results["this PR"]["counts"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, counts, colour in zip(MOVIES, results["this PR"]["counts"], EMBRYO_COLOURS):
        ax.plot(np.arange(len(counts)) * FRAME_STEP, counts, color=colour, linewidth=3, label=name)
    ax.set_xlabel("frame")
    ax.set_ylabel("cells")
    ax.legend(frameon=False)
    ax.set_title("cells in each frame", loc="left")
    plt.show()
    time_bars(results, "both movies")


# ------------------------------------------------- the other label data ----

def show_labels(image, title):
    """Draw a slice of a label volume, one colour per label, background white."""
    _, codes = np.unique(image, return_inverse=True)
    codes = np.ma.masked_where(image == 0, codes.reshape(image.shape) * 7919 % 20)
    plt.figure(figsize=(6, 6))
    plt.imshow(codes, cmap="tab20", interpolation="nearest")
    plt.axis("off")
    plt.title(title, loc="left")
    plt.show()


def show_neurons(path):
    neurons = np.load(path, mmap_mode="r")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(np.load(DATA / "cremi_raw_slice.npy"), cmap="gray")
    axes[0].set_title("electron microscopy", loc="left")
    _, codes = np.unique(neurons[62], return_inverse=True)
    axes[1].imshow(codes.reshape(neurons[62].shape) * 7919 % 20, cmap="tab20", interpolation="nearest")
    axes[1].set_title(f"neuron labels  {neurons.shape}  {neurons.dtype}", loc="left")
    for ax in axes:
        ax.axis("off")
    plt.show()


def show_atlas(path):
    atlas = np.load(path, mmap_mode="r")
    show_labels(atlas[:, :, atlas.shape[2] // 2 - 40].T, f"{atlas.shape}  {atlas.dtype}  one coronal slice")


LAND_COVER = {10: ("tree cover", "#006400"), 20: ("shrubland", "#ffbb22"), 30: ("grassland", "#ffff4c"),
              40: ("cropland", "#f096ff"), 50: ("built-up", "#fa0000"), 60: ("bare", "#b4b4b4"),
              70: ("snow and ice", "#f0f0f0"), 80: ("water", "#0064c8"), 90: ("wetland", "#0096a0"),
              95: ("mangroves", "#00cf75"), 100: ("moss and lichen", "#fae6a0")}


def show_land_cover(path):
    tile = np.load(path, mmap_mode="r")
    lut = np.zeros((256, 3))
    for code, (_, colour) in LAND_COVER.items():
        lut[code] = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    small = np.asarray(tile[::40, ::40])
    plt.figure(figsize=(6.5, 6.5))
    plt.imshow(lut[small], interpolation="nearest")
    plt.axis("off")
    plt.title(f"{tile.shape}  {tile.dtype}", loc="left")
    plt.show()
    print("classes present:", ", ".join(LAND_COVER[v][0] for v in np.unique(small) if v in LAND_COVER))


# ------------------------------------------------- the real workloads ----

def run_workloads():
    import workloads

    if not (workloads.OUT / "text8_words.npy").exists():
        print("pixi run workloads   downloads and prepares the arrays (about 420 MB)")
        return None, None
    if QUICK and WORKLOAD_TIMINGS.exists():
        saved = json.loads(WORKLOAD_TIMINGS.read_text())
        print("DEMO_QUICK: the timings of the last full run")
        return saved["rows"], saved["summary"]
    return workloads.run({name: str(python) for name, python in BUILDS.items()}, WORKLOAD_TIMINGS)


def plot_workloads(rows, summary):
    import workloads

    if not rows:
        return
    colours = ["#1a73e8", "#e8710a", "#188038", "#9334e6", "#d93025", "#12b5cb", "#f9ab00", "#5f6368"]
    fig, ax = plt.subplots(figsize=(11, 0.33 * len(rows) + 2))
    sources = list(workloads.WORKLOADS)
    for i, row in enumerate(rows):
        faster = row["ms"]["main"] / row["ms"]["this PR"]
        colour = colours[sources.index(row["source"])]
        ax.barh(i, faster - 1, left=1, color=colour)
        call = row["call"].replace("return_", "").replace("=True", "")
        ax.text(max(faster, 1) * 1.06, i, f"{faster:.1f}x", va="center", fontsize=11)
        ax.text(min(faster, 1) * 0.94, i, f"{row['array']}  {call}", va="center", ha="right", fontsize=11,
                color=colour)
    for source, colour in zip(sources, colours):
        ax.barh(0, 0, color=colour, label=source)
    mean = summary["this PR"]["all calls"]
    ax.axvline(1, color="#666", linewidth=1)
    ax.axvline(mean, color="#666", linewidth=1, linestyle="--")
    ax.text(mean, -1.2, f"geometric mean {mean:.1f}x", ha="center", color="#666")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 80)
    ax.set_ylim(len(rows) - 0.4, -1.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("np.unique in this PR: times faster than main")
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.show()
    print(f"geometric mean over {len(rows)} calls: {summary['this PR']['all calls']:.2f}x faster than main; "
          f"over the {len(sources)} sources: {summary['this PR']['per source']:.2f}x; "
          f"calls more than 5% slower: {summary['this PR']['slower calls']}")


def summary_figure():
    """Time the four analyses from the files their publishers distribute, and
    draw summary.png. Frees the movies first: the files are read again."""
    import summary_plot

    free_movies()
    saved = summary_plot.run(replot=QUICK)      # replot: the timings of the last full run
    for key, workflow in summary_plot.WORKFLOWS.items():
        main, new = saved["timings"][key]["main"], saved["timings"][key]["this PR"]
        print(f"{workflow['title']:30s} {workflow['call']:36s} {main['unique'] / new['unique']:5.1f}x faster, "
              f"{sum(main.values()) / sum(new.values()):4.1f}x with I/O")
    figure = summary_plot.draw(saved)
    if not QUICK:
        figure.savefig(HERE / "summary.png", dpi=300, facecolor="white")


# ------------------------------------------------------- how it works ----

def race(sketch, arrays):
    """The Python sketch, in this process, against np.unique in both builds."""
    for title, values in arrays.items():
        assert np.array_equal(sketch(values), np.unique(values))
        built = bench(values)
        ms = {"main (C++)": built["main"]["seconds"] * 1e3, PYTHON: seconds(sketch, values) * 1e3,
              "this PR (C++)": built["this PR"]["seconds"] * 1e3}
        bars(ms, "ms", title)
        print(f"the Python sketch is {ms['main (C++)'] / ms[PYTHON]:.1f}x faster than the C++ of main; "
              f"the C++ of this PR is {ms[PYTHON] / ms['this PR (C++)']:.1f}x faster again\n")


def plot_hash_sets(n=2_000_000, distinct_values=(100, 1_000, 10_000, 100_000, 400_000)):
    """np.unique in both builds on arrays that only a hash set can help."""
    rng = np.random.default_rng(0)
    hashed = {d: bench(rng.integers(0, 2**62, d)[rng.integers(0, d, n)]) for d in distinct_values}
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.5))
    for build in BUILDS:
        left.plot(distinct_values, [hashed[d][build]["seconds"] * 1e3 for d in distinct_values], "o-",
                  color=COLORS[build], linewidth=3, label=f"{build} (C++)")
        right.plot(distinct_values, [hashed[d][build]["extra_bytes"] / 2**20 for d in distinct_values], "o-",
                   color=COLORS[build], linewidth=3, label=f"{build} (C++)")
    for d in distinct_values:
        left.text(d, hashed[d]["this PR"]["seconds"] * 1e3 * 1.25, speedup(hashed[d]), ha="center", va="bottom",
                  color=COLORS["this PR"], fontsize=12)
    left.set_ylabel("ms")
    left.set_title(f"np.unique on {n:,} int64: time", loc="left")
    right.set_ylabel("MB")
    right.set_title("extra memory while it runs", loc="left")
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("distinct values")
        ax.legend(frameon=False)
    plt.show()


def plot_set_growth(hash_values, limit, n=1_000_000):
    """The size of the set as arrays of `n` int64 are hashed by the sketch
    `hash_values(a, limit)`, and where it gives up."""
    rng = np.random.default_rng(0)
    top = 2 * limit
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axvspan(n // 2, n, color="#f1f3f4")
    ax.text(n * 0.75, top * 0.9, "second half: no more checks", ha="center", color="#666")
    for distinct, colour in ((10_000, "#1a73e8"), (150_000, "#188038"), (400_000, "#e8710a"), (n, "#d93025")):
        a = rng.integers(0, 2**62, distinct)[rng.integers(0, distinct, n)] if distinct < n else rng.integers(0, 2**62, n)
        first = np.sort(np.unique(a, return_index=True)[1])        # where each value is first seen
        values, stop = hash_values(a, limit)
        gave_up = values is None
        seen = np.searchsorted(first, stop)
        ax.plot(np.append(first[:seen], stop), np.append(np.arange(1, seen + 1), seen), color=colour, linewidth=3)
        if gave_up:
            # what the set would have grown to
            ax.plot(np.append(first[seen:], n), np.append(np.arange(seen + 1, first.size + 1), first.size),
                    color=colour, linewidth=1.5, linestyle=":")
            ax.plot(stop, seen, "o", color=colour, markersize=9)
        ax.text(n * 1.01, min(first.size, top * 0.97),
                f"{first.size:,} distinct: " + ("gives up, sorted" if gave_up else "hashed"), color=colour, va="center")
    ax.axhline(limit, color="#666", linewidth=1)
    ax.text(n * 0.01, limit, f"limit: {limit:,}", va="bottom", color="#666")
    ax.axhline(16_384, color="#666", linewidth=1, linestyle="--")
    ax.text(n * 0.99, 16_384, "16,384 entries: estimate the rest of the first half", va="bottom", ha="right",
            color="#666")
    ax.set_xlabel("elements hashed")
    ax.set_ylabel("entries in the set")
    ax.set_title(f"Python sketch: the hash set on {n:,} int64 values", loc="left")
    ax.set_xlim(0, n)
    ax.set_ylim(0, top)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    plt.show()


def show_limits():
    """The limits of unique.cpp for each np.sort kernel, and the kernels of this CPU."""
    import unique_reference as ur

    def describe(rule, divisor=1):
        cap = "" if rule.cap == float("inf") else f", at most {rule.cap // divisor:,}"
        return f"n/{rule.fraction * divisor}{cap}"

    narrow, wide = ur.KERNELS
    print(f"np.sort on this CPU: {wide} for 32 and 64 bit values, {narrow} for 16 bit values\n")
    print(f"{'give up above':16s}" + "".join(f"{kernel:>24s}" for kernel in ur.SORT_RULES))
    rows = (("values", lambda r: describe(r.sort)),
            ("counts", lambda r: describe(r.sort, ur.COUNTS_LIMIT_DIVISOR)),
            ("inverse", lambda r: describe(r.argsort)),
            ("first indices", lambda r: describe(ur.STABLE_ARGSORT_RULE)))
    for label, limit in rows:
        print(f"{label:16s}" + "".join(f"{limit(rules):>24s}" for rules in ur.SORT_RULES.values()))


def give_up_limit(n):
    """The limit of unique.cpp for the values of `n` 64 bit integers on this CPU."""
    import unique_reference as ur

    return ur.rules_for(8)[0].sort.limit(n)


SCALING_ARRAYS = {
    "table": lambda rng, n: rng.integers(0, 1000, n),
    "few values": lambda rng, n: rng.integers(0, 5, n) * 10**12,
    "hash set": lambda rng, n: rng.integers(0, 2**62, max(n // 100, 9))[rng.integers(0, max(n // 100, 9), n)],
    "sort": lambda rng, n: rng.integers(0, 2**62, n),
}


def plot_scaling(sketch, sizes=(10_000, 100_000, 1_000_000, 10_000_000), n=2_000_000,
                 distinct=(2, 8, 16, 100, 1_000, 10_000, 100_000, 300_000, 500_000, 700_000, 1_000_000, 2_000_000)):
    """Time the Python sketch `sketch(a) -> (values, step)` in this process
    and np.unique in the build of this PR, on the same arrays."""
    import unique_reference as ur

    if QUICK:
        sizes, n, distinct = sizes[:3], 1_000_000, (2, 16, 1_000, 100_000, 300_000, 500_000, 1_000_000)
    rng = np.random.default_rng(0)

    def row(a):
        values, step = sketch(a)
        assert np.array_equal(values, np.unique(a))
        cpp = ur.explain(a)[-1].split(":")[0].replace("hash", "hash set")
        return {PYTHON: seconds(lambda: sketch(a)), "this PR (C++)": bench(a, builds=["this PR"])["this PR"]["seconds"],
                "step": step, "same step in C++": step == cpp}

    by_size = {step: [row(make(rng, size)) for size in sizes] for step, make in SCALING_ARRAYS.items()}
    by_distinct = [row(rng.integers(0, 2**62, d)[rng.integers(0, d, n)]) for d in distinct]

    labels = {PYTHON: "Python sketch (this notebook)", "this PR (C++)": "C++ (np.unique in this PR)"}
    fig, axes = plt.subplot_mosaic([list(by_size), ["distinct"] * 4], figsize=(15, 9.5))
    for step, rows in by_size.items():
        ax = axes[step]
        for name, label in labels.items():
            ax.plot(sizes, [r[name] * 1e3 for r in rows], "o-", color=COLORS[name], linewidth=3, label=label)
        ax.set_title(f"{step}, by size", loc="left")
        ax.set_xlabel("elements")
        ax.set_ylim(3e-3, 2e3)
    axes["table"].legend(frameon=False, loc="lower right", fontsize=12)
    right = axes["distinct"]
    for name, label in labels.items():
        right.plot(distinct, [r[name] * 1e3 for r in by_distinct], "o-", color=COLORS[name], linewidth=3, label=label)
    steps = [r["step"] for r in by_distinct]
    edges = [1.0] + [(distinct[i] * distinct[i - 1]) ** 0.5 for i in range(1, len(steps)) if steps[i] != steps[i - 1]]
    edges.append(distinct[-1] * 2.0)
    names = [step for i, step in enumerate(steps) if i == 0 or step != steps[i - 1]]
    for i, name in enumerate(names):
        if i % 2 == 0:
            right.axvspan(edges[i], edges[i + 1], color="#f1f3f4")
        right.text((edges[i] * edges[i + 1]) ** 0.5, 0.94, name, color="#666", ha="center",
                   transform=right.get_xaxis_transform())
    right.set_xlim(edges[0], edges[-1])
    right.set_xlabel("distinct values")
    right.set_title(f"{n:,} int64 elements, by number of distinct values", loc="left")
    for ax in axes.values():
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("ms")
    plt.tight_layout()
    plt.show()
    rows = [r for rows in by_size.values() for r in rows] + by_distinct
    same = sum(r["same step in C++"] for r in rows)
    print(f"the sketch and the C++ took the same step on {same} of {len(rows)} arrays")
