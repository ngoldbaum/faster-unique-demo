"""np.unique as the `numpy` submodule implements it, written in Python.

Every step of `unique.cpp` is here under the same name and makes the same
decisions from the same tuning values, so an array takes the same route
through both and the running time grows in the same way with the size of the
array, the number of distinct values and their range. Each step is a few
NumPy calls on a chunk of the array, or a `dict` for the hash set, where the
C++ has one loop over the elements, so this is several times slower.

    unique(a, return_index=False, return_inverse=False, return_counts=False,
           equal_nan=True, sorted=True)       the results of np.unique
    explain(a, ...)                           the steps taken, as a list of strings

What is left out: the choice between two ways of counting into a table
(`np.bincount` stands for both), the small and large index of the hash
set, `StringDType`, and subclasses and masked arrays.
"""
from dataclasses import dataclass
from math import inf, log

import numpy as np

# ---------------------------------------------------------------- tuning ---
# The names and values of unique.cpp.

RANGE_FIRST_CHUNK_SIZE = 64     # the range of 4 and 8 byte integers is checked
RANGE_MAX_CHUNK_SIZE = 8192     # against the table size at doubling intervals

TABLE_MIN_SIZE_16_BITS = 1 << 14    # fewer 16 bit integers sort faster, with the optional results

FEW_VALUES_MAX = 8              # distinct values found by comparing blocks
FEW_VALUES_SAMPLE_SIZE = 64     # elements sampled across the array first
FEW_VALUES_BLOCK = 1 << 16      # 512 in C++; larger here to make fewer NumPy calls

GIVE_UP_CHUNKS = 64             # the set size is checked about this many times,
GIVE_UP_MIN_CHUNK_SIZE = 16     # at intervals within these bounds
GIVE_UP_MAX_CHUNK_SIZE = 1024
EXACT_SET_SIZE = 1 << 14        # past this many entries the set leaves the cache
EXACT_SET_RATIO = 16
ESTIMATE_INDEX_BITS = 7         # 128 registers, an error of about 10%
ESTIMATES_PER_LIMIT = 8


@dataclass(frozen=True)
class GiveUpRule:
    """Hashing gives up once the set exceeds a fraction of the elements, or a cap."""
    fraction: int
    cap: float = inf

    def limit(self, n):
        return min(n // self.fraction, self.cap)


@dataclass(frozen=True)
class SortRules:
    """When hashing stops paying, for one np.sort kernel: the limits for
    giving up for np.sort (values and counts) and for an argsort (inverse)."""
    sort: GiveUpRule
    argsort: GiveUpRule


# The one part that depends on the CPU. A SIMD quicksort beats hashing as soon
# as the set leaves the cache; the others only win when most values are distinct.
SORT_RULES = {
    "SCALAR": SortRules(GiveUpRule(3), GiveUpRule(2)),
    "HIGHWAY": SortRules(GiveUpRule(3), GiveUpRule(2)),
    "X86_SIMD": SortRules(GiveUpRule(16, 1 << 16), GiveUpRule(6)),
}
STABLE_ARGSORT_RULE = GiveUpRule(2)     # first indices: no SIMD kernel on any CPU
COUNTS_LIMIT_DIVISOR = 2                # an entry with a count is twice the size


def sort_kernels():
    """The np.sort kernels of this CPU for 16 bit values and for 32 and 64 bit values."""
    have = {name for name, found in np._core._multiarray_umath.__cpu_features__.items() if found}
    if have & {"X86_V4", "AVX512_SKX"}:
        return ("X86_SIMD" if "AVX512_ICL" in have else "SCALAR"), "X86_SIMD"
    if have & {"X86_V3", "AVX2"}:
        return "SCALAR", "X86_SIMD"
    if have & {"ASIMD", "VSX2"}:
        return ("HIGHWAY" if have & {"ASIMDHP", "VSX2"} else "SCALAR"), "HIGHWAY"
    return "SCALAR", "SCALAR"


KERNELS = sort_kernels()


def rules_for(itemsize, simd_sorted=True, kernels=None):
    narrow, wide = kernels or KERNELS
    kernel = wide if itemsize >= 4 else narrow if itemsize == 2 else "SCALAR"
    kernel = kernel if simd_sorted else "SCALAR"
    return SORT_RULES[kernel], kernel


@dataclass(frozen=True)
class Wanted:
    index: bool = False
    inverse: bool = False
    counts: bool = False

    def any(self):
        return self.index or self.inverse or self.counts


# ----------------------------------------------------------- 1. tables ----

def integer_table_range(a, min_size_16_bits=0):
    """The smallest value and the size of a table over the values of `a`, or
    None if the table would be larger than `a`.

    One and two byte integers use their whole range. For wider ones the scan
    stops as soon as the values seen are too spread out, which for random
    64 bit values is in the first chunk.
    """
    n = a.size
    if a.itemsize <= 2:
        num_values = 1 << (8 * a.itemsize)
        enough = n >= (min_size_16_bits or num_values)
        return (int(np.iinfo(a.dtype).min), num_values) if enough else None
    if n < RANGE_FIRST_CHUNK_SIZE:
        return None
    low = high = int(a[0])
    start, chunk = 0, RANGE_FIRST_CHUNK_SIZE
    while start < n:
        chunk = min(chunk, RANGE_MAX_CHUNK_SIZE)
        block = a[start:start + chunk]
        low, high = min(low, int(block.min())), max(high, int(block.max()))
        if high - low >= n:
            return None
        start, chunk = start + chunk, chunk * 2
    return low, high - low + 1


def unique_with_table(a, low, num_values, want):
    """One slot per possible value: nothing is hashed, nothing is compared,
    and reading the table from one end to the other gives sorted results."""
    n = a.size
    wrap = np.uint64(low % 2**64)       # unsigned arithmetic, which wraps around
    offsets = (a.astype(np.uint64) - wrap).astype(np.intp)
    if not want.any():
        seen = np.zeros(num_values, dtype=bool)
        seen[offsets] = True
        counts = None
    else:
        counts = np.bincount(offsets, minlength=num_values)
        seen = counts > 0
    slots = np.flatnonzero(seen)
    values = (slots.astype(np.uint64) + wrap).astype(a.dtype)
    index = inverse = None
    if want.index:
        # of several assignments to one slot the last one stays, so writing
        # the positions from the end leaves the first position of each value
        first = np.empty(num_values, dtype=np.intp)
        first[offsets[::-1]] = np.arange(n - 1, -1, -1)
        index = first[slots]
    if want.inverse:
        # the table now holds the position of each value in the result
        position = np.cumsum(seen) - 1
        inverse = position[offsets]
    return values, index, inverse, counts[slots] if want.counts else None


# ------------------------------------------------------- 2. few values ----

def unique_few(a, want, equal_nan, is_nan):
    """The values and counts of an array with at most FEW_VALUES_MAX distinct
    bit patterns, or None for any other array.

    Comparing a block of elements with one value is a loop the compiler turns
    into SIMD instructions, so a pass per value seen beats both hashing and a
    SIMD sort while the values are few.
    """
    bits = a.view(f"u{a.itemsize}")
    n = bits.size
    sample = dict.fromkeys(bits[::max(n // FEW_VALUES_SAMPLE_SIZE, 1)].tolist())
    if len(sample) > FEW_VALUES_MAX:
        return None
    seen, seen_counts = [], []
    for start in range(0, n, FEW_VALUES_BLOCK):
        block = bits[start:start + FEW_VALUES_BLOCK]
        unknown = np.ones(block.size, dtype=bool)
        for k, value in enumerate(seen):
            matches = block == value
            seen_counts[k] += int(np.count_nonzero(matches))
            unknown &= ~matches
        while unknown.any():
            # a value not seen before: count it in this block too
            if len(seen) == FEW_VALUES_MAX:
                return None
            matches = block == block[np.argmax(unknown)]
            seen.append(int(block[np.argmax(unknown)]))
            seen_counts.append(int(np.count_nonzero(matches)))
            unknown &= ~matches
    values = np.array(seen, dtype=bits.dtype).view(a.dtype)
    nan = is_nan(values)
    if nan.any() and not equal_nan:
        return None                     # NaNs that are kept apart are left to hashing
    # at most eight values: NaNs share an entry and so do the two zeros
    merged = {}
    for value, bit, count, value_is_nan in zip(values.tolist(), seen, seen_counts, nan.tolist()):
        key = "nan" if value_is_nan else 0.0 if value == 0 and a.dtype.kind == "f" else bit
        first_bits, total = merged.get(key, (bit, 0))
        merged[key] = (first_bits, total + count)
    values = np.array([bit for bit, _ in merged.values()], dtype=bits.dtype).view(a.dtype)
    counts = np.array([count for _, count in merged.values()], dtype=np.intp)
    order = np.argsort(values, kind="stable")
    return values[order], None, None, counts[order] if want.counts else None


# ----------------------------------------------- 3. sorted input (results) -

def unique_all_sorted(a, want, starts_with_nan=False):
    """The optional results of an array that is already in order, from one
    pass that stops at the first descent. Returns None for any other array."""
    n = a.size
    if n == 0 or starts_with_nan:
        return None
    start, chunk = 1, 1024
    while start < n:
        stop = min(start + chunk, n)
        if not (a[start:stop] >= a[start - 1:stop - 1]).all():
            return None
        start, chunk = stop, min(chunk * 2, 1 << 20)
    starts = np.concatenate(([0], np.flatnonzero(a[1:] != a[:-1]) + 1))
    counts = np.diff(np.concatenate((starts, [n])))
    return (a[starts], starts if want.index else None,
            np.repeat(np.arange(starts.size), counts) if want.inverse else None,
            counts if want.counts else None)


# ---------------------------------------------------------- 4. hashing ----

class DenseSet:
    """The layout of `ankerl::unordered_dense::set`, to look at. (`unique`
    below uses a `dict`, which is fast; this is a loop in Python.)

    The keys lie side by side in `values`, in the order they were inserted.
    The index is made of groups of sixteen slots. A slot has one byte of the
    hash of its key, the fingerprint, and the position of the key in `values`.
    A lookup goes to the group that the hash names and compares its sixteen
    fingerprints with one SIMD instruction. Only for a slot whose fingerprint
    matches is a key read and compared, so a lookup usually touches two
    places in memory: one group and one key.

    Left out: erasing, and the counters by which the C++ ends a search for a
    key that is absent. Here that search ends at a group with a free slot.
    """
    SLOTS = 16
    MAX_LOAD = 0.8

    def __init__(self, groups=2):
        self.values = []
        self._allocate(groups)

    def _allocate(self, groups):
        self.fingerprints = np.zeros((groups, self.SLOTS), dtype=np.uint8)      # 0: a free slot
        self.positions = np.zeros((groups, self.SLOTS), dtype=np.uint32)

    @staticmethod
    def hash(key):
        """A mixer, so that keys in a row do not land in a row."""
        h = (key ^ (key >> 33)) * 0xff51afd7ed558ccd % 2**64
        h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53 % 2**64
        return h ^ (h >> 33)

    def _groups(self, h):
        """The groups to look in: the home group, then steps of 1, 2, 3, ..."""
        count = len(self.fingerprints)
        group = h >> (64 - count.bit_length() + 1)      # the high bits name the home group
        for step in range(1, count + 1):
            yield group
            group = (group + step) % count

    def _place(self, h, position):
        fingerprint = (h & 0xff) or 8                   # the low byte, never 0
        for group in self._groups(h):
            free = np.flatnonzero(self.fingerprints[group] == 0)
            if free.size:
                self.fingerprints[group, free[0]] = fingerprint
                self.positions[group, free[0]] = position
                return

    def add(self, key):
        """The position of `key` among the values, inserting it if it is new."""
        h = self.hash(key)
        fingerprint = (h & 0xff) or 8
        for group in self._groups(h):
            for slot in np.flatnonzero(self.fingerprints[group] == fingerprint):
                if self.values[self.positions[group, slot]] == key:
                    return int(self.positions[group, slot])
            if (self.fingerprints[group] == 0).any():
                break                                   # the key would have been put here
        self.values.append(key)
        if len(self.values) > self.MAX_LOAD * self.fingerprints.size:
            # grow: the keys stay where they are, only the index is built again
            self._allocate(2 * len(self.fingerprints))
            for position, value in enumerate(self.values):
                self._place(self.hash(value), position)
        else:
            self._place(h, len(self.values) - 1)
        return len(self.values) - 1


class Keys:
    """How the elements of an array become the keys of the hash set.

    An integer is its own key. The key of a float is its bit pattern, with
    one key for all NaNs. The two zeros have a key each, as a test for them
    in the loop of the C++ would mispredict, and the one seen second is merged
    into the first afterwards.
    """

    def __init__(self, dtype, equal_nan):
        self.dtype, self.equal_nan = dtype, equal_nan
        self.is_float = dtype.kind == "f"
        self.key_dtype = (np.dtype(f"u{dtype.itemsize}") if self.is_float
                          else np.dtype(np.int64) if dtype.kind in "Mm" else dtype)
        self.nan_key = int(np.iinfo(self.key_dtype).max)    # a NaN bit pattern itself
        self.negative_zero = 1 << (8 * dtype.itemsize - 1)
        self.nan = None                                     # the first NaN seen

    def is_nan(self, values):
        if self.is_float:
            return values != values
        if self.dtype.kind in "Mm":
            return np.isnat(values)
        return np.zeros(values.shape, dtype=bool)

    def encode(self, block):
        """The keys of a block, and which of its elements are NaN."""
        if self.dtype.kind in "Mm":
            return block.view(np.int64), np.isnat(block)
        if not self.is_float:
            return block, None
        keys = block.view(self.key_dtype)
        nan = block != block
        if nan.any():
            if self.nan is None:
                self.nan = block[nan][0]
            keys = np.where(nan, self.key_dtype.type(self.nan_key), keys)
        return keys, nan

    def merged_entry(self, entries):
        """The positions of the zero inserted first and of the one inserted
        second, or None without both."""
        if not self.is_float or 0 not in entries or self.negative_zero not in entries:
            return None
        positions = {key: position for position, key in enumerate(entries)}
        return tuple(sorted((positions[0], positions[self.negative_zero])))

    def decode(self, keys):
        """The values of the keys of a set, in the order given."""
        if self.dtype.kind in "Mm":
            return np.array(keys, dtype=np.int64).view(self.dtype)
        values = np.array(keys, dtype=self.key_dtype).view(self.dtype)
        if self.is_float and self.nan is not None:
            values[np.array(keys, dtype=self.key_dtype) == self.nan_key] = self.nan
        return values


class HyperLogLog:
    """Estimates the number of distinct keys to within about 10% from 128
    registers (Flajolet et al., 2007), so that the keys need not be stored."""

    def __init__(self):
        # for each index, the largest lowest set bit among the hashes
        self.registers = np.zeros(1 << ESTIMATE_INDEX_BITS, dtype=np.uint64)

    def add(self, keys):
        # the finalizer of MurmurHash3
        h = keys.astype(np.uint64)
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xff51afd7ed558ccd)
        h ^= h >> np.uint64(33)
        h *= np.uint64(0xc4ceb9fe1a85ec53)
        h ^= h >> np.uint64(33)
        index = (h >> np.uint64(64 - ESTIMATE_INDEX_BITS)).astype(np.intp)
        # a guard bit keeps the index bits from being the lowest set bit
        rest = h | np.uint64(1 << (64 - ESTIMATE_INDEX_BITS))
        lowest = rest & (~rest + np.uint64(1))
        np.maximum.at(self.registers, index, lowest)

    def estimate(self):
        m = self.registers.size
        lowest = self.registers.astype(float)
        terms = np.where(lowest == 0, 1.0, 0.5 / np.maximum(lowest, 1.0))
        estimate = 0.7213 / (1 + 1.079 / m) * m * m / np.sum(terms)
        num_empty = int(np.count_nonzero(self.registers == 0))
        if estimate <= 2.5 * m and num_empty > 0:
            estimate = m * log(m / num_empty)       # linear counting, for few values
        return estimate


def estimate_exceeds(keys, a, start, stop, limit):
    """Whether a[start:stop] holds more than about `limit` distinct values,
    as soon as that shows."""
    sketch = HyperLogLog()
    block_size = max(int(limit) // ESTIMATES_PER_LIMIT, GIVE_UP_MAX_CHUNK_SIZE)
    for block_start in range(start, stop, block_size):
        block, nan = keys.encode(a[block_start:min(block_start + block_size, stop)])
        sketch.add(block)
        if sketch.estimate() > limit:
            return True
    return False


def hash_elements(a, keys, want, limit, steps):
    """Put the keys of `a` into a hash set, unless too many of them turn out
    to be distinct for hashing to beat sorting. Returns None on giving up.

    A `dict` is the same kind of table as the set of the C++
    (`ankerl::unordered_dense`): the keys lie side by side in the order they
    were inserted, and a separate index of small integers is what gets probed.
    The position of a key among the entries therefore identifies it, which is
    what the inverse is made of.

    The size of the set is compared with `limit` only while the first half of
    the array is hashed: by then either hashing has given up, or at least half
    of the work was not wasted. Once the set has more than `exact` entries it
    no longer fits in the cache and each insertion gets expensive, so the rest
    of the first half is only sketched to estimate its distinct values.
    """
    n = a.size
    entries = {}                                    # key: its position among the entries
    inverse = np.empty(n, dtype=np.intp) if want.any() else None
    nan_positions = []                              # the NaNs that equal_nan keeps apart
    chunk = min(max(n // GIVE_UP_CHUNKS, GIVE_UP_MIN_CHUNK_SIZE), GIVE_UP_MAX_CHUNK_SIZE)
    exact = min(EXACT_SET_SIZE, n // EXACT_SET_RATIO)
    checking = limit != inf
    start = 0
    while start < n:
        stop = min(start + chunk, n) if checking else n
        block, nan = keys.encode(a[start:stop])
        apart = None
        if nan is not None and not keys.equal_nan and nan.any():
            apart = np.flatnonzero(nan)
            nan_positions.extend((start + apart).tolist())
            block = block[~nan]
        if inverse is None:
            entries.update(dict.fromkeys(block.tolist()))
        else:
            add = entries.setdefault
            found = [add(key, len(entries)) for key in block.tolist()]
            if apart is None:
                inverse[start:stop] = found
            else:
                part = inverse[start:stop]
                part[~nan] = found
                part[apart] = -1                    # filled in at the end
        if stop <= n // 2 and len(entries) > limit:
            steps.append(f"hash: gave up after {stop:,} of {n:,} elements, with "
                         f"{len(entries):,} distinct values (limit {int(limit):,})")
            return None
        if checking and len(entries) > exact:
            if estimate_exceeds(keys, a, stop, n // 2, limit):
                steps.append(f"hash: gave up after {stop:,} of {n:,} elements, as a sketch of "
                             f"the first half estimates more than {int(limit):,} distinct values")
                return None
            checking, limit = False, inf
        if stop > n // 2:
            checking = False
        start = stop
    steps.append(f"hash: {len(entries):,} distinct values")
    return entries, inverse, nan_positions


def finish_hash(a, values, want, inverse, nan_positions, merged=None):
    """Turn the entries of the set into results: only the distinct values
    are sorted. `values` are the entries in the order of insertion, `inverse`
    holds the entry of each element, and `merged` is a pair of entries that
    are one value."""
    nans = a[np.array(nan_positions, dtype=np.intp)]
    kept = np.arange(values.size)
    if merged is not None:
        kept = np.delete(kept, merged[1])
    if not want.any():
        return np.concatenate((values[kept], nans)), None, None, None
    if merged is not None:
        inverse[inverse == merged[1]] = merged[0]
    order = kept[np.argsort(values[kept], kind="stable")]
    in_set = inverse >= 0
    index = counts = None
    if want.counts:
        counts = np.concatenate((np.bincount(inverse[in_set], minlength=values.size)[order],
                                 np.ones(nans.size, dtype=np.intp)))
    if want.index:
        first = np.empty(values.size, dtype=np.intp)
        positions = np.flatnonzero(in_set)
        first[inverse[positions][::-1]] = positions[::-1]
        index = np.concatenate((first[order], nan_positions)).astype(np.intp)
    if want.inverse:
        # from the position among the entries to the position in the sorted
        # result, with each NaN kept apart last, in the order of the array
        rank = np.empty(values.size + 1, dtype=np.intp)
        rank[order] = np.arange(order.size)
        inverse = rank[inverse]
        inverse[nan_positions] = order.size + np.arange(nans.size)
    return (np.concatenate((values[order], nans)), index,
            inverse if want.inverse else None, counts)


# ---------------------------------------------------------- 5. sorting ----

def unique_by_sorting(a, want, equal_nan):
    """What np.unique did for every array before, and still does when hashing
    gives up: sort, then keep each element that differs from the one before."""
    if want.index or want.inverse:
        perm = a.argsort(kind="stable" if want.index else "quicksort")
        aux = a[perm]
    else:
        aux = np.sort(a)
    mask = np.ones(aux.size, dtype=bool)
    mask[1:] = aux[1:] != aux[:-1]
    if equal_nan and aux.size and aux.dtype.kind in "fcMm" and np.isnan(aux[-1:]).any():
        # NaNs sort last and differ from each other: keep the first
        first_nan = np.searchsorted(aux, aux[-1], side="left") if aux.dtype.kind != "c" \
            else np.flatnonzero(np.isnan(aux))[0]
        mask[first_nan + 1:] = False
    starts = np.flatnonzero(mask)
    index = inverse = counts = None
    if want.index:
        index = perm[starts]
    if want.inverse:
        inverse = np.empty(aux.size, dtype=np.intp)
        inverse[perm] = np.cumsum(mask) - 1
    if want.counts:
        counts = np.diff(np.concatenate((starts, [aux.size])))
    return aux[mask], index, inverse, counts


# ------------------------------------------------ putting them together ----

def unique_numeric(a, equal_nan, give_up, sort, steps, simd_sorted=True, kernels=None):
    """The values alone, for integers, floats and dates."""
    keys = Keys(a.dtype, equal_nan)
    want = Wanted()
    is_integer = a.dtype.kind in "iuMm"
    table_from = a.view(np.int64) if a.dtype.kind in "Mm" else a
    if is_integer:
        found = integer_table_range(table_from)
        nat = a.dtype.kind in "Mm" and found is not None and found[0] == np.iinfo(np.int64).min
        if found is not None and not nat:
            steps.append(f"table: the values span {found[1]:,} slots for {a.size:,} elements")
            values = unique_with_table(table_from, *found, want)[0]
            return values.view(a.dtype), None, None, None
        steps.append("table: no, the values are too spread out" if a.itemsize > 2 or nat
                     else "table: no, fewer elements than the type has values")
    if a.itemsize in (4, 8):
        found = unique_few(a, want, equal_nan, keys.is_nan)
        if found is not None:
            steps.append(f"few values: {found[0].size} distinct, counted by comparing blocks")
            return found
        steps.append(f"few values: no, more than {FEW_VALUES_MAX}")
    rules, kernel = rules_for(a.itemsize, simd_sorted, kernels)
    limit = rules.sort.limit(a.size) if give_up else inf
    found = hash_elements(a, keys, want, limit, steps)
    if found is None:
        return None
    entries, inverse, nan_positions = found
    values = finish_hash(a, keys.decode(list(entries)), want, inverse, nan_positions,
                         keys.merged_entry(entries))[0]
    return (np.sort(values) if sort else values), None, None, None


def unique_numeric_all(a, want, equal_nan, steps, simd_sorted=True, kernels=None):
    """With any of the optional results, for integers, floats and dates."""
    keys = Keys(a.dtype, equal_nan)
    is_date = a.dtype.kind in "Mm"
    raw = a.view(np.int64) if is_date else a
    found = unique_all_sorted(raw, want, a.size > 0 and bool(keys.is_nan(a[:1])[0]))
    if found is not None:
        steps.append("sorted: the array is in order, one pass gives every result")
        return (found[0].view(a.dtype), *found[1:])
    steps.append("sorted: no")
    only_counts = not want.index and not want.inverse
    if a.itemsize >= 4 and only_counts:
        # before the table, which counts a few values in no order slowly
        found = unique_few(a, want, equal_nan, keys.is_nan)
        if found is not None:
            steps.append(f"few values: {found[0].size} distinct, counted by comparing blocks")
            return found
        steps.append(f"few values: no, more than {FEW_VALUES_MAX}")
    if a.dtype.kind in "iuMm":
        found = integer_table_range(raw, TABLE_MIN_SIZE_16_BITS if a.itemsize == 2 else 1)
        if found is not None and not (is_date and found[0] == np.iinfo(np.int64).min):
            steps.append(f"table: the values span {found[1]:,} slots for {a.size:,} elements")
            found = unique_with_table(raw, *found, want)
            return (found[0].view(a.dtype), *found[1:])
        steps.append("table: no")
    if a.itemsize <= 2:
        steps.append("hash: not tried, sorting is faster for 16 bit integers")
        return None
    rules, kernel = rules_for(a.itemsize, simd_sorted, kernels)
    limit = (STABLE_ARGSORT_RULE.limit(a.size) if want.index
             else rules.argsort.limit(a.size) if want.inverse
             else rules.sort.limit(a.size) // COUNTS_LIMIT_DIVISOR)
    found = hash_elements(a, keys, want, limit, steps)
    if found is None:
        return None
    entries, inverse, nan_positions = found
    return finish_hash(a, keys.decode(list(entries)), want, inverse, nan_positions,
                       keys.merged_entry(entries))


def unique_string(a, want, steps):
    """Fixed width strings. Up to 8 bytes they are hashed as the integers
    with the same bytes, which order differently, so the result is sorted
    as strings afterwards. Longer ones are hashed as bytes, and with the
    optional results they give up once a third of them are distinct."""
    if not want.any() and a.itemsize in (1, 2, 4, 8):
        found = unique_numeric(np.ascontiguousarray(a).view(f"u{a.itemsize}"), True, False,
                               False, steps)
        return np.sort(found[0].view(a.dtype)), None, None, None
    n = a.size
    limit = SORT_RULES["SCALAR"].sort.limit(n) if want.any() else inf
    entries, found = {}, []
    for start in range(0, n, GIVE_UP_MAX_CHUNK_SIZE):
        add = entries.setdefault
        found.extend(add(key, len(entries)) for key in a[start:start + GIVE_UP_MAX_CHUNK_SIZE].tolist())
        stop = start + GIVE_UP_MAX_CHUNK_SIZE
        if stop <= n and stop - 1 <= n // 2 and len(entries) > limit:
            steps.append(f"hash: gave up with {len(entries):,} distinct strings")
            return None
    steps.append(f"hash: {len(entries):,} distinct strings")
    values = np.array(list(entries), dtype=a.dtype)
    if not want.any():
        return np.sort(values), None, None, None
    return finish_hash(a, values, want, np.array(found, dtype=np.intp), [])


def unique_complex(a, equal_nan, steps):
    """Complex values are hashed by value, with the NaNs kept outside the set."""
    nan = np.isnan(a)
    entries = dict.fromkeys(a[~nan].tolist())
    steps.append(f"hash: {len(entries):,} distinct values")
    nans = a[nan]
    if equal_nan and nans.size:
        nans = np.sort(nans)[:1]
    return np.sort(np.concatenate((np.array(list(entries), dtype=a.dtype), nans))), None, None, None


def _unique_hash(a, want, equal_nan, sort, steps, kernels=None):
    """The results without sorting the array, or None for it to be sorted."""
    kind, itemsize = a.dtype.kind, a.dtype.itemsize
    if kind in "iu" or (kind == "f" and itemsize in (4, 8)):
        if want.any():
            return unique_numeric_all(a, want, equal_nan, steps, kernels=kernels)
        return unique_numeric(a, equal_nan, True, sort, steps, kernels=kernels)
    if kind in "Mm":
        # NaT sorts last, which the SIMD sorts do not do: dates get a comparison sort
        if want.any():
            return unique_numeric_all(a, want, equal_nan, steps, simd_sorted=False)
        return unique_numeric(a, equal_nan, True, sort, steps, simd_sorted=False)
    if kind in "SU":
        return unique_string(a, want, steps)
    if kind == "c" and not want.any():
        return unique_complex(a, equal_nan, steps)
    steps.append(f"no kernel for {a.dtype} with these results")
    return None


def _run(a, return_index, return_inverse, return_counts, equal_nan, sorted, kernels):
    a = np.asarray(a)
    shape = a.shape
    a = a.ravel()
    dtype = a.dtype
    if not dtype.isnative:
        # the values are hashed and compared in native byte order
        a = a.astype(dtype.newbyteorder("="))
    want = Wanted(return_index, return_inverse, return_counts)
    steps = []
    found = _unique_hash(a, want, equal_nan, sorted, steps, kernels)
    if found is None:
        steps.append("sort: np.sort, then drop the repeats")
        found = unique_by_sorting(a, want, equal_nan)
    values, index, inverse, counts = found
    values = values.astype(dtype, copy=False)
    if return_inverse:
        inverse = inverse.reshape(shape)
    results = (values,) + tuple(r for r, wanted in ((index, return_index), (inverse, return_inverse),
                                                    (counts, return_counts)) if wanted)
    return results, steps


def unique(a, return_index=False, return_inverse=False, return_counts=False, *,
           equal_nan=True, sorted=True, kernels=None):
    """np.unique of the flattened array. `kernels` is the pair of np.sort
    kernels to choose the rules for, in place of those of this CPU."""
    results, _ = _run(a, return_index, return_inverse, return_counts, equal_nan, sorted, kernels)
    return results[0] if len(results) == 1 else results


def explain(a, return_index=False, return_inverse=False, return_counts=False, *,
            equal_nan=True, sorted=True, kernels=None):
    """The steps `unique` takes for this call."""
    return _run(a, return_index, return_inverse, return_counts, equal_nan, sorted, kernels)[1]
