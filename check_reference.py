"""Check unique_reference.py against the np.unique of the `numpy` submodule.

    pixi run -e tables python check_reference.py

Every array is run with every combination of the optional results and of
equal_nan. The results must be equal, and the reference must leave an array to
sorting exactly when the C++ kernel returns NotImplemented.
"""
import itertools
import time

import numpy as np

import unique_reference as ur
from numpy._core._multiarray_umath import _unique_hash
rng = np.random.default_rng(1)
def cases():
    for n in (0, 1, 5, 63, 64, 100, 1000, 5000, 70000, 300000):
        for dt in ("i1","u1","i2","u2","i4","u4","i8","u8","f4","f8"):
            dt = np.dtype(dt)
            info = np.iinfo(dt) if dt.kind in "iu" else None
            for d in (1, 3, 8, 9, 200, max(n // 5, 1), max(n // 2, 1), max(n, 1)):
                if d > max(n,1): continue
                pool = rng.integers(-2**62, 2**62, d) if dt.kind != "f" else rng.normal(size=d) * 1e6
                if info is not None:
                    pool = pool % (int(info.max) - int(info.min) + 1) + int(info.min) if dt.itemsize < 8 else pool
                    pool = np.array([int(x) for x in pool], dtype=object).astype(dt) if dt != np.uint64 else (pool.astype(np.int64).view(np.uint64))
                a = pool.astype(dt)[rng.integers(0, d, n)] if n else np.empty(0, dt)
                yield f"{dt} n={n} d={d} wide", a
                if dt.kind in "iu" and n:
                    yield f"{dt} n={n} d={d} narrow", (rng.integers(0, min(d, 100), n) + (5 if dt.kind == "u" else -3)).astype(dt)
                if n: yield f"{dt} n={n} d={d} sorted", np.sort(a)
                if n > 600:
                    b = np.sort(a); b[[5, n // 2]] = b[[n // 2, 5]]
                    yield f"{dt} n={n} d={d} nearly", b
                if dt.kind == "f" and n > 4:
                    b = a.copy(); b[rng.integers(0, n, max(n // 10, 2))] = np.nan; b[:2] = [0.0, -0.0]
                    yield f"{dt} n={n} d={d} nans", b
                    b = np.where(rng.random(n) < .5, np.nan, 1.5).astype(dt); yield f"{dt} n={n} halfnan", b
    for n in (10, 5000, 100000):
        base = rng.integers(0, max(n // 3, 2), n)
        d = (19000 + base).astype("M8[D]"); yield f"M8 n={n}", d
        e = d.copy(); e[rng.integers(0, n, 3)] = "NaT"; yield f"M8 nat n={n}", e
        yield f"m8 n={n}", (rng.integers(-2**40, 2**40, n)).astype("m8[s]")
        yield f"M8 wide few n={n}", (rng.integers(0, 4, n) * 10**12).astype("M8[s]")
        for w in (1, 2, 3, 4, 8, 12):
            yield f"S{w} n={n}", np.array([bytes(rng.integers(97, 100, w).tolist()) for _ in range(200)], dtype=f"S{w}")[rng.integers(0, 200, n)]
            yield f"U{w} n={n}", np.array(["".join(map(chr, rng.integers(97, 100, w))) for _ in range(200)], dtype=f"U{w}")[rng.integers(0, 200, n)]
        yield f"S12 distinct n={n}", np.array([b"%012d" % i for i in rng.permutation(n)], dtype="S12")
        c = (rng.integers(0, 50, n) + 1j * rng.integers(0, 3, n)); yield f"c16 n={n}", c
        c = c.copy(); c[:3] = [complex(np.nan, 1), complex(0, np.nan), complex(np.nan, 1)]; yield f"c16 nan n={n}", c
    yield "bool", rng.integers(0, 2, 1000).astype(bool)
    yield "f2", rng.normal(size=1000).astype("f2")
    yield "swapped", rng.integers(0, 1000, 5000).astype(">i4")
    yield "2d", rng.integers(0, 7, (40, 50))

bad = routed = total = 0
t0 = time.time()
for name, a in cases():
    for idx, inv, cnt in itertools.product((False, True), repeat=3):
        for equal_nan in (True, False):
            total += 1
            want = np.unique(a, return_index=idx, return_inverse=inv, return_counts=cnt, equal_nan=equal_nan)
            try:
                got, steps = ur._run(a, idx, inv, cnt, equal_nan, True, None)
            except Exception as exc:
                bad += 1; print("EXC", name, idx, inv, cnt, equal_nan, repr(exc)); continue
            want = want if isinstance(want, tuple) else (want,)
            ok = len(want) == len(got) and all(w.dtype == g.dtype and w.shape == g.shape and np.array_equal(w, g, equal_nan=w.dtype.kind in "fcMm") for w, g in zip(want, got))
            if not ok and inv and not equal_nan:
                # the slot of a repeated NaN may differ: check by reconstruction
                ok = np.array_equal(got[0][got[1 + idx]], a, equal_nan=True) and np.array_equal(got[0], want[0], equal_nan=True)
            if not ok:
                bad += 1
                if bad < 25:
                    print("DIFF", name, idx, inv, cnt, equal_nan, steps, [x[:6] for x in got], [x[:6] for x in want])
            # routing: does the C++ give up exactly when the reference does?
            if a.ndim == 1 and a.dtype.isnative:
                r = _unique_hash(a, equal_nan=equal_nan, sorted=True, give_up=True, return_index=idx, return_inverse=inv, return_counts=cnt)
                cpp_gave_up = r is NotImplemented
                ref_gave_up = steps[-1].startswith("sort:")
                if cpp_gave_up != ref_gave_up:
                    routed += 1
                    if routed < 25:
                        print("ROUTE", name, idx, inv, cnt, equal_nan, "cpp gave up" if cpp_gave_up else "cpp kept", steps)
print(total, "calls,", bad, "wrong,", routed, "routed differently,", f"{time.time() - t0:.0f} s")
raise SystemExit(bad + routed > 0)
