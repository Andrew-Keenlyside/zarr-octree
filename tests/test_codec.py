"""The octree codec, through zarr's own API."""

import json
import subprocess
import sys

import numpy as np
import pytest
import zarr
from cells import GRID, as_object_array, point_cells, write_cells
from zarr.codecs import BytesCodec, VLenBytesCodec, ZstdCodec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import MemoryStore

from zarr_octree.codec import InvalidIndex, OctreeShardingCodec, dense_rows, index_from_shard, index_read_nbytes, merge_ranges
from zarr_octree.instrument import CountingStore


def sharded(store, shard=(16, 16, 16), lo=0, hi=8_000, name="pts", grid=GRID, layout="runs", target=4_000):
    bounds = {"min_weight": lo, "max_weight": hi} if layout == "runs" else {"target": target}
    codec = OctreeShardingCodec(chunk_shape=(1, 1, 1), codecs=[VLenBytesCodec(), ZstdCodec()], layout=layout, **bounds)
    return zarr.create_array(store, name=name, shape=grid, chunks=shard, serializer=codec, compressors=None, dtype="bytes")


def shard_objects(store, name="pts"):
    async def run():
        return {k: (await store.get(k, default_buffer_prototype())).to_bytes() async for k in store.list_prefix(f"{name}/c/")}
    return sync(run())


@pytest.mark.parametrize("layout", ["octree", "runs"])
def test_vlen_cells_round_trip_and_zarr_sees_a_sharded_array(layout):
    cells = point_cells()
    store = MemoryStore()
    arr = sharded(store, layout=layout)
    write_cells(arr, cells)
    arr = zarr.open_array(store, path="pts", mode="r")
    assert arr.shards == (16, 16, 16) and arr.chunks == (1, 1, 1)
    np.testing.assert_array_equal(arr[...], as_object_array(cells))
    idx = np.array(list(cells)[::7]).T
    assert list(arr.vindex[tuple(idx)]) == list(cells.values())[::7]
    np.testing.assert_array_equal(arr[3:19, 5:9, 20:31], as_object_array(cells)[3:19, 5:9, 20:31])


def test_runs_respect_the_bounds_and_the_index_is_sparse():
    cells = point_cells()
    store = MemoryStore()
    write_cells(sharded(store, lo=2_000, hi=8_000), cells)
    weights, n_stored = [], 0
    for blob in shard_objects(store).values():
        index = index_from_shard(blob, (16, 16, 16))
        n_stored += len(index.codes)
        for r, (a, b, w) in enumerate(index.runs()):
            single = index.run_start[r + 1] - index.run_start[r] == 1
            assert single or w <= 8_000
            weights.append(w)
        index_nbytes = len(blob) - int(sum(index.lengths))
        assert index_nbytes <= 64 + 6 * len(index.codes) + 12 * len(index.runs())  # 6 bytes a stored chunk, not 16 a possible one
        assert index_nbytes <= index_read_nbytes((16, 16, 16))  # a reader's one suffix read holds it
    assert n_stored == len(cells)
    assert (np.array(weights) >= 2_000).mean() > 0.8


def test_partial_reads_fetch_one_range_per_run():
    cells = point_cells()
    inner = MemoryStore()
    write_cells(sharded(inner, hi=8_000), cells)
    counter = CountingStore(inner, record_keys=True)
    arr = zarr.open_array(counter, path="pts", mode="r")
    want = [c for c in cells if all(0 <= x < 16 for x in c)][:400]  # one shard
    counter.counts.reset()
    got = arr.vindex[tuple(np.array(want).T)]
    assert list(got) == [cells[c] for c in want]
    blob = shard_objects(inner)["pts/c/0/0/0"]
    index = index_from_shard(blob, (16, 16, 16))
    pos = {tuple(int(x) for x in c): i for i, c in enumerate(index.coords)}
    runs_touched = len({int(index.run_of()[pos[c]]) for c in want})
    shard_reads = [k for k in counter.counts.keys if k.startswith("pts/c/")]
    # Index reads (zarr may decode the shard's selection in several passes) plus one per run touched.
    assert len(shard_reads) <= runs_touched + 4


def test_edits_and_deletes():
    cells = point_cells()
    store = MemoryStore()
    arr = sharded(store)
    write_cells(arr, cells)
    expect = dict(cells)
    keys = list(cells)
    rng = np.random.default_rng(0)
    for c in [keys[i] for i in rng.choice(len(keys), 40, replace=False)]:
        expect[c] = b"\x02" * int(rng.integers(1, 5000))
        v = np.empty((1, 1, 1), dtype=object)
        v.flat[0] = expect[c]
        arr[c[0]:c[0] + 1, c[1]:c[1] + 1, c[2]:c[2] + 1] = v
    for c in [keys[i] for i in rng.choice(len(keys), 40, replace=False)]:
        expect.pop(c, None)
        v = np.empty((1, 1, 1), dtype=object)
        v.flat[0] = b""
        arr[c[0]:c[0] + 1, c[1]:c[1] + 1, c[2]:c[2] + 1] = v
    np.testing.assert_array_equal(zarr.open_array(store, path="pts")[...], as_object_array(expect))


def test_numeric_array_and_multi_cell_inner_chunks():
    data = np.zeros((64, 48, 40), dtype="float32")
    data[10:30, 5:20, 0:12] = np.random.default_rng(3).normal(size=(20, 15, 12))
    store = MemoryStore()
    codec = OctreeShardingCodec(chunk_shape=(4, 4, 4), codecs=[BytesCodec(), ZstdCodec()], max_weight=2_000)
    arr = zarr.create_array(store, name="img", shape=data.shape, chunks=(32, 16, 40), serializer=codec, compressors=None, dtype="float32", fill_value=0)
    arr[...] = data
    arr = zarr.open_array(store, path="img")
    np.testing.assert_array_equal(arr[...], data)
    np.testing.assert_array_equal(arr[11:29, 3:17, 5:9], data[11:29, 3:17, 5:9])


def test_metadata_names_the_codec_and_a_reader_without_it_refuses():
    store = MemoryStore()
    write_cells(sharded(store, lo=10, hi=20), {(0, 0, 0): b"x"})
    meta = json.loads(sync(store.get("pts/zarr.json", default_buffer_prototype())).to_bytes())
    codec = meta["codecs"][0]
    assert codec["name"] == "octree_sharding"
    assert codec["configuration"]["layout"] == {"name": "runs", "configuration": {"min_weight": 10, "max_weight": 20, "unit": "bytes"}}
    # A fresh interpreter in which zarr finds no entry point for the codec, installed or not.
    code = (
        "import importlib.metadata as md, json, sys\n"
        "found = md.entry_points\n"
        "md.entry_points = lambda **kw: md.EntryPoints(e for e in found(**kw) if 'zarr_octree' not in e.value)\n"
        "import zarr\n"
        "from zarr.storage import MemoryStore\n"
        "from zarr.core.buffer import default_buffer_prototype as p\n"
        "from zarr.core.sync import sync\n"
        "s = MemoryStore()\n"
        "sync(s.set('a/zarr.json', p().buffer.from_bytes(sys.stdin.read().encode())))\n"
        "try:\n    zarr.open_array(s, path='a', mode='r')\nexcept Exception as e:\n    print('refused', type(e).__name__)\n"
        "else:\n    print('opened')\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], input=json.dumps(meta), capture_output=True, text=True, check=False)
    assert r.stdout.startswith("refused"), r.stdout + r.stderr


def test_codec_round_trips_through_its_dict():
    c = OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()], min_weight=5, max_weight=50)
    assert c.layout == "runs" and OctreeShardingCodec.from_dict(c.to_dict()) == c
    d = OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()], target=500)
    assert d.layout == "octree" and OctreeShardingCodec.from_dict(d.to_dict()) == d
    assert d.to_dict()["configuration"]["layout"] == {"name": "octree", "configuration": {"target": 500, "unit": "bytes"}}


def test_default_is_an_octree_aimed_at_100k_and_old_metadata_reads_as_runs():
    c = OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()])
    assert (c.layout, c.target) == ("octree", 100_000)
    old = {"name": "zarr_octree_sharding", "configuration": {"version": 2, "chunk_shape": (2, 2), "codecs": [BytesCodec().to_dict()],
                                                             "min_weight": 5, "max_weight": 50, "unit": "bytes"}}
    assert OctreeShardingCodec.from_dict(old).layout == "runs"
    with pytest.raises(ValueError):
        OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()], layout="grid")


def test_octree_layout_runs_are_aligned_octree_blocks():
    cells = point_cells()
    store = MemoryStore()
    write_cells(sharded(store, layout="octree", target=4_000), cells)
    weights = []
    for blob in shard_objects(store).values():
        index = index_from_shard(blob, (16, 16, 16))
        codes = [int(c) for c in index.codes]
        for r in range(len(index.run_weight)):
            a, b = int(index.run_start[r]), int(index.run_start[r + 1])
            bits = (codes[a] ^ codes[b - 1]).bit_length()
            block = 1 << (3 * -(-bits // 3))
            start = codes[a] - codes[a] % block
            assert (a == 0 or codes[a - 1] < start) and (b == len(codes) or codes[b] >= start + block)
            weights.append(float(index.run_weight[r]))
    assert 4_000 / 4 < np.median(weights) < 4_000 * 4


@pytest.mark.parametrize("heavy_at", [(1, 1, 1), (0, 0, 0), (1, 0, 1)])
def test_runs_layout_writes_a_cell_heavier_than_max_weight(heavy_at):
    # The last cell in Z-order (1, 1, 1) heavier than max_weight once crashed the runs layout's writer.
    rng = np.random.default_rng(0)
    store = MemoryStore()
    codec = OctreeShardingCodec(chunk_shape=(1, 1, 1), codecs=[VLenBytesCodec(), ZstdCodec()], layout="runs", min_weight=500, max_weight=2_000)
    arr = zarr.create_array(store, name="pts", shape=(4, 4, 4), chunks=(2, 2, 2), serializer=codec, compressors=None, dtype="bytes")
    cells = {c: rng.integers(0, 256, 5_000 if c == heavy_at else 50, dtype=np.uint8).tobytes()  # incompressible
             for c in [(0, 1, 0), (1, 1, 0), heavy_at, (2, 3, 2)]}
    write_cells(arr, cells)
    arr = zarr.open_array(store, path="pts", mode="r")
    np.testing.assert_array_equal(arr[...], as_object_array(cells, (4, 4, 4)))
    index = index_from_shard(shard_objects(store)["pts/c/0/0/0"], (2, 2, 2))
    heavy = [r for r, (a, b, w) in enumerate(index.runs()) if w > 2_000]
    assert len(heavy) == 1 and index.run_start[heavy[0] + 1] - index.run_start[heavy[0]] == 1


@pytest.mark.parametrize("keep", [0, 3, 15, 20, "half"])
def test_a_truncated_shard_is_a_clear_format_error(keep):
    store = MemoryStore()
    write_cells(sharded(store), point_cells())
    key, blob = next(iter(shard_objects(store).items()))
    cut = blob[: len(blob) // 2] if keep == "half" else blob[:keep]
    with pytest.raises(ValueError, match="octree shard"):
        index_from_shard(cut, (16, 16, 16))
    tail = blob[-16:] if keep == "half" else cut  # a tail that is only the footer, or a short object
    with pytest.raises(ValueError, match="octree shard|shorter than"):
        dense_rows(tail, (16, 16, 16))
    sync(store.set(key, default_buffer_prototype().buffer.from_bytes(cut)))
    arr = zarr.open_array(store, path="pts", mode="r")
    with pytest.raises(ValueError, match="octree shard"):
        arr[...]
    first = tuple(16 * int(c) for c in key.split("/")[-3:])
    with pytest.raises(ValueError, match="octree shard"):
        arr[first]  # a partial read: the index alone


def test_a_shard_deleted_between_the_two_index_reads_reads_as_missing():
    """The footer promises an index longer than the first read; the shard is gone by the second."""
    from zarr_octree.codec import _FOOT, FOOTER_MAGIC

    cps = (4, 4, 4)
    first = (b"\0" * (index_read_nbytes(cps) - _FOOT.size)) + _FOOT.pack(10**6, 0, FOOTER_MAGIC)

    class Getter:
        calls = 0

        async def get(self, prototype, byte_range=None):
            self.calls += 1
            return default_buffer_prototype().buffer.from_bytes(first) if self.calls == 1 else None

    getter = Getter()
    assert sync(OctreeShardingCodec(chunk_shape=(1, 1, 1))._load_index(getter, cps)) is None
    assert getter.calls == 2


# -- requests -----------------------------------------------------------------------


def test_merge_ranges():
    ranges = [(0, 10), (10, 20), (25, 30), (100, 110), (110, 400)]
    assert merge_ranges(ranges, 5, 1_000) == [(0, 30, [0, 1, 2]), (100, 400, [3, 4])]
    assert merge_ranges(ranges, 0, 1_000) == [(0, 20, [0, 1]), (25, 30, [2]), (100, 400, [3, 4])]
    assert merge_ranges(ranges, 1_000, 30) == [(0, 30, [0, 1, 2]), (100, 110, [3]), (110, 400, [4])]  # a long range stays whole
    assert merge_ranges([], 5, 5) == []


def test_a_box_over_many_runs_takes_few_requests():
    data = np.random.default_rng(0).normal(size=(32, 32, 32)).astype("float32")
    inner = MemoryStore()
    codec = OctreeShardingCodec(chunk_shape=(4, 4, 4), codecs=[BytesCodec()], target=256)  # a run is one inner chunk
    zarr.create_array(inner, name="a", shape=data.shape, chunks=data.shape, serializer=codec, compressors=None, dtype="float32")[...] = data
    counter = CountingStore(inner)
    arr = zarr.open_array(counter, path="a", mode="r")
    counter.counts.reset()
    np.testing.assert_array_equal(arr[:28, :28, :28], data[:28, :28, :28])  # 343 runs
    assert counter.counts.gets <= 3


@pytest.mark.parametrize("max_gap", [0, 100, 1 << 20])
def test_merging_returns_the_same_chunks(max_gap):
    cells = point_cells()
    store = MemoryStore()
    write_cells(sharded(store, layout="octree", target=500), cells)
    _, blob = max(shard_objects(store).items(), key=lambda kv: len(kv[1]))
    index = index_from_shard(blob, (16, 16, 16))
    wanted = {tuple(int(x) for x in c) for c in index.coords[::3]} | {(0, 0, 0)}
    got = sync(OctreeShardingCodec(chunk_shape=(1, 1, 1))._fetch_chunks(_Object(blob), index, wanted, max_gap=max_gap, max_bytes=2_000))
    at = {tuple(int(x) for x in c): (int(o), int(n)) for c, o, n in zip(index.coords, index.offsets, index.lengths)}
    assert {c: b.to_bytes() for c, b in got.items()} == {c: blob[at[c][0]:sum(at[c])] for c in wanted if c in at}


class _Object:
    """One stored object, read by byte range."""

    def __init__(self, blob):
        self.blob = blob

    async def get(self, prototype, byte_range=None):
        b = self.blob
        if hasattr(byte_range, "suffix"):
            b = b[-byte_range.suffix:]
        elif byte_range is not None:
            b = b[byte_range.start:byte_range.end]
        return prototype.buffer.from_bytes(b)


# -- readers of whole runs and of the index -------------------------------------------


def test_read_runs_returns_every_run_with_its_chunks():
    cells = point_cells()
    store = MemoryStore()
    codec = sharded(store, layout="octree", target=2_000).metadata.codecs[0]
    write_cells(zarr.open_array(store, path="pts"), cells)
    _, blob = max(shard_objects(store).items(), key=lambda kv: len(kv[1]))
    index = index_from_shard(blob, (16, 16, 16))
    runs = sync(codec.read_runs(_Object(blob), (16, 16, 16)))
    assert [r for _, r, _ in runs] == list(range(len(index.run_weight))) and len(runs) > 1
    seen = {}
    for ix, r, chunks in runs:
        assert sum(len(b) for b in chunks.values()) == ix.run_weight[r]  # unit "bytes"
        assert not seen.keys() & chunks.keys()
        seen.update({c: b.to_bytes() for c, b in chunks.items()})
    assert seen == {tuple(int(x) for x in c): blob[int(o):int(o + n)] for c, o, n in zip(index.coords, index.offsets, index.lengths)}


def test_read_runs_of_a_missing_and_of_a_short_shard():
    codec = OctreeShardingCodec(chunk_shape=(1, 1, 1))

    class Missing:
        async def get(self, prototype, byte_range=None):
            return None

    assert sync(codec.read_runs(Missing(), (4, 4, 4))) == []
    store = MemoryStore()
    write_cells(sharded(store), point_cells())
    blob = next(iter(shard_objects(store).values()))
    index_only = blob[int(index_from_shard(blob, (16, 16, 16)).lengths.sum()):]
    with pytest.raises(InvalidIndex, match="past the end"):
        sync(codec.read_runs(_Object(index_only), (16, 16, 16)))


def test_dense_rows_locate_every_chunk_and_its_run():
    cells = point_cells()
    store = MemoryStore()
    write_cells(sharded(store, layout="octree", target=2_000), cells)
    blob = shard_objects(store)["pts/c/0/0/0"]
    index = index_from_shard(blob, (16, 16, 16))
    none = np.iinfo(np.uint64).max
    rows = dense_rows(blob, (16, 16, 16), runs=True)
    assert rows.shape == (16**3, 3) and rows.dtype == np.uint64
    np.testing.assert_array_equal(dense_rows(blob, (16, 16, 16)), rows[:, :2])
    at = np.ravel_multi_index(tuple(index.coords.T), (16, 16, 16))
    np.testing.assert_array_equal(rows[at], np.stack([index.offsets, index.lengths, index.run_of().astype(np.uint64)], 1))
    assert (np.delete(rows, at, axis=0) == none).all()


# -- zarr's synchronous path ------------------------------------------------------------


def test_the_synchronous_sharding_methods_refuse_instead_of_writing_dense_shards():
    codec = OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()])
    assert codec._sync_capable is False
    for name in ("_decode_sync", "_encode_sync", "_decode_partial_sync", "_encode_partial_sync"):
        with pytest.raises(NotImplementedError, match="synchronous"):
            getattr(codec, name)(None, None)


# -- edge cases ---------------------------------------------------------------------------


def test_a_shard_deleted_after_its_index_was_read_reads_as_missing_as_a_whole():
    data = np.arange(1, 257, dtype="uint16").reshape(16, 16)
    codec = OctreeShardingCodec(chunk_shape=(2, 2), codecs=[BytesCodec()], target=8)
    store = MemoryStore()
    arr = zarr.create_array(store, name="a", shape=(16, 16), chunks=(16, 16), serializer=codec, compressors=None, dtype="uint16")
    arr[...] = data
    blob = shard_objects(store, "a")["a/c/0/0"]
    index = index_from_shard(blob, (8, 8))

    class Going(_Object):
        """Its first range is served, the rest are not."""
        calls = 0

        async def get(self, prototype, byte_range=None):
            self.calls += 1
            return await super().get(prototype, byte_range) if self.calls == 1 else None

    going = Going(blob)
    assert sync(codec._fetch_chunks(going, index, {(0, 0), (7, 7)}, max_gap=0)) is None
    assert going.calls == 2


def test_an_array_without_dimensions_is_refused_clearly():
    with pytest.raises(ValueError, match="at least one dimension"):
        OctreeShardingCodec(chunk_shape=(), codecs=[BytesCodec()])
