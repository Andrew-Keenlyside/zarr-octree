import itertools

import numpy as np
import pytest

from zarr_octree.tree import MAX_OVER_TARGET, build_octree, build_runs, morton, unmorton


def clustered_cells(rng, n=4000, grid=64, ndim=3):
    """Occupied cells around a few tight clusters plus a sparse background."""
    centres = rng.integers(8, grid - 8, size=(4, ndim))
    near = centres[rng.integers(0, 4, n)] + rng.normal(0, 2.0, (n, ndim))
    far = rng.uniform(0, grid, (n // 10, ndim))
    cells = np.clip(np.vstack([near, far]), 0, grid - 1).astype(np.int64)
    cells, counts = np.unique(cells, axis=0, return_counts=True)
    return cells, counts * 120  # bytes grow with the points in the cell


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_morton_round_trip_and_blocks_are_contiguous(ndim):
    bits = 4 if ndim == 4 else 5
    rng = np.random.default_rng(ndim)
    local = rng.integers(0, 2**bits, (500, ndim))
    assert (unmorton(morton(local, bits), ndim, bits) == local).all()
    # Every aligned block is one contiguous range of codes.
    every = np.stack(np.unravel_index(np.arange(2 ** (bits * ndim)), (2**bits,) * ndim), 1)
    codes = morton(every, bits)
    for level in range(1, bits):
        block = every >> level
        for b in np.unique(block, axis=0)[:5]:
            c = np.sort(codes[(block == b).all(1)])
            assert (np.diff(c) == 1).all()


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_runs_cover_each_cell_once_and_respect_the_bounds(ndim):
    rng = np.random.default_rng(ndim)
    D = 5
    cells, w = clustered_cells(rng, grid=2**D, ndim=ndim)
    codes = morton(cells, D)
    order = np.argsort(codes)
    codes, w = codes[order], w[order]
    lo, hi = 5_000, 20_000
    runs = build_runs(codes, w, ndim, lo, hi)
    assert runs[0][0] == 0 and runs[0][1] == 0 and runs[-1][2] == len(codes)
    for (b0, a0, s0), (b1, a1, s1) in itertools.pairwise(runs):
        assert s0 == a1 and b0 < b1  # consecutive, increasing ranges
        assert codes[s0 - 1] < b1 <= codes[a1]  # the boundary separates the runs
    weights = np.array([w[a:b].sum() for _, a, b in runs])
    single = np.array([b - a == 1 for _, a, b in runs])
    assert (weights[~single] <= hi).all()
    assert (weights[:-1] >= lo).mean() > 0.9  # light runs only where forced


def test_boundaries_prefer_coarse_octree_blocks():
    rng = np.random.default_rng(0)
    cells, w = clustered_cells(rng, grid=32)
    codes = np.sort(morton(cells, 5))
    w = np.full(len(codes), 100)
    runs = build_runs(codes, w, 3, 2_000, 8_000)
    # Depth of the largest octree block starting at each boundary (0 = the whole root).
    depths = [0 if b == 0 else 5 - min(((b & -b).bit_length() - 1) // 3, 5) for b, _, _ in runs]
    # Any cut point would do for uniform weights; the chosen ones are far coarser than a cell.
    assert np.mean(depths) < 4


def test_min_weight_merges_light_neighbours():
    rng = np.random.default_rng(1)
    cells, w = clustered_cells(rng, grid=32)
    codes = morton(cells, 5)
    order = np.argsort(codes)
    without = build_runs(codes[order], w[order], 3, 0, 20_000)
    with_min = build_runs(codes[order], w[order], 3, 10_000, 20_000)
    def light(runs):
        return sum(w[order][a:b].sum() < 10_000 for _, a, b in runs)

    assert light(with_min) < light(without)


def test_rejects_unsorted_codes_and_oversized_codes():
    with pytest.raises(ValueError):
        build_runs(np.array([3, 1], dtype=np.uint64), np.array([1, 1]), 2, 0, 10)
    with pytest.raises(ValueError):
        morton(np.zeros((1, 4)), 17)


@pytest.mark.parametrize("target", [500, 5_000, 50_000])
def test_octree_leaves_are_aligned_blocks_covering_every_cell(target):
    rng = np.random.default_rng(4)
    cells, weights = clustered_cells(rng)
    codes = morton(cells, 6)
    order = np.argsort(codes)
    codes, weights = codes[order], weights[order]
    leaves = build_octree(codes, weights, 3, 6, target)
    assert [a for _, a, _ in leaves] == [0] + [b for _, _, b in leaves[:-1]] and leaves[-1][2] == len(codes)
    for start, a, b in leaves:
        block = next(1 << (3 * lv) for lv in range(7) if start % (1 << (3 * lv)) == 0 and int(codes[b - 1]) < start + (1 << (3 * lv)))
        assert start <= int(codes[a])  # the run's cells lie in one aligned block
        assert (a == 0 or int(codes[a - 1]) < start) and (b == len(codes) or int(codes[b]) >= start + block)  # which it owns


def test_octree_spreads_around_the_target():
    rng = np.random.default_rng(5)
    cells, weights = clustered_cells(rng, n=20_000)
    codes = morton(cells, 6)
    order = np.argsort(codes)
    codes, weights = codes[order], weights[order]
    w = np.array([weights[a:b].sum() for _, a, b in build_octree(codes, weights, 3, 6, 20_000)])
    assert w.sum() == weights.sum()
    assert 20_000 / 4 < np.median(w) < 20_000 * 4  # aimed at the target
    assert (w > 20_000).any() and (w < 20_000).any()  # on both sides of it


def test_octree_keeps_a_light_root_and_splits_nothing_below_one_cell():
    codes = np.array([0, 9, 200], dtype=np.uint64)
    assert build_octree(codes, np.array([1.0, 1.0, 1.0]), 3, 3, 10_000) == [(0, 0, 3)]
    leaves = build_octree(codes, np.array([5e5, 5e5, 5e5]), 3, 3, 10)
    assert [(a, b) for _, a, b in leaves] == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize("background", [0, 0.02, 0.1])
@pytest.mark.parametrize("cell", [2_000, 20_000])
def test_a_dense_corner_is_split_however_sparse_the_rest_of_the_block(background, cell):
    """The average over the children hid a dense octant, which stayed one leaf up to 100 times the target."""
    rng = np.random.default_rng(0)
    grid = np.array(list(np.ndindex(16, 16, 16)))
    dense = (grid < 8).all(1)
    keep = dense | (rng.random(len(grid)) < background)
    codes, weights = morton(grid[keep], 4), np.where(dense[keep], float(cell), 60.0)
    order = np.argsort(codes)
    codes, weights = codes[order], weights[order]
    target = 100_000
    leaves = build_octree(codes, weights, 3, 4, target)
    assert leaves[0][1] == 0 and leaves[-1][2] == len(codes)
    for _, a, b in leaves:
        assert b - a == 1 or weights[a:b].sum() <= MAX_OVER_TARGET * target


def test_no_octree_leaf_of_several_cells_exceeds_the_bound():
    rng = np.random.default_rng(6)
    for _ in range(300):
        bits = int(rng.integers(1, 5))
        m_all = 1 << (3 * bits)
        codes = np.sort(rng.choice(m_all, int(rng.integers(1, m_all + 1)), replace=False)).astype(np.uint64)
        w = rng.lognormal(3, 3, len(codes))
        target = float(rng.uniform(5, 5_000))
        leaves = build_octree(codes, w, 3, bits, target)
        assert [a for _, a, _ in leaves] == [0] + [b for _, _, b in leaves[:-1]] and leaves[-1][2] == len(codes)
        assert all(b - a == 1 or w[a:b].sum() <= MAX_OVER_TARGET * target * (1 + 1e-9) for _, a, b in leaves)


def _check_runs(runs, codes, weights, ndim, bits, max_weight):
    """``runs`` partition ``codes`` into consecutive runs, each
    within ``max_weight`` unless it is a single cell."""
    m = len(codes)
    assert runs[0][:2] == (0, 0) and runs[-1][2] == m
    for (b0, a0, s0), (b1, a1, s1) in itertools.pairwise(runs):
        assert s0 == a1 and b0 < b1
        assert codes[s0 - 1] < b1 <= codes[a1]
    for b, a, s in runs:
        assert s > a
        assert s - a == 1 or weights[a:s].sum() <= max_weight


@pytest.mark.parametrize(
    "weights",
    [
        [100, 10_000],  # a heavy last cell
        [10_000],  # one heavy cell alone
        [100, 100, 10_000],
        [10_000, 100],  # heavy first
        [100, 10_000, 100],  # heavy in the middle
        [10_000, 10_000, 10_000],  # every cell heavy
        [3_000, 3_000, 3_000, 10_000],  # the last cell heavy after a full run
    ],
)
@pytest.mark.parametrize("lo", [0, 500, 8_000])
def test_runs_give_a_cell_heavier_than_max_weight_a_run_of_its_own(weights, lo):
    codes = np.arange(len(weights), dtype=np.uint64)
    w = np.array(weights, dtype=np.float64)
    runs = build_runs(codes, w, 3, lo, 8_000)
    _check_runs(runs, codes, w, 3, 1, 8_000)
    for i in np.flatnonzero(w > 8_000):
        assert any((a, b) == (i, i + 1) for _, a, b in runs)


def test_runs_partition_random_shards():
    rng = np.random.default_rng(1)
    ndim = 3
    for _ in range(800):
        bits = int(rng.integers(1, 4))
        m_all = 1 << (ndim * bits)
        m = int(rng.integers(1, m_all + 1))
        codes = np.sort(rng.choice(m_all, m, replace=False)).astype(np.uint64)
        w = rng.lognormal(5, 2, m)
        hi = float(rng.uniform(100, 3000))
        lo = float(rng.uniform(0, min(500, hi)))
        _check_runs(build_runs(codes, w, ndim, lo, hi), codes, w, ndim, bits, hi)
