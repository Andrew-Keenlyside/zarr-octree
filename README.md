# zarr-octree

A Zarr v3 sharding codec, `octree_sharding`, for sparse, clustered data such as
point clouds.  Like zarr's `sharding_indexed`, it stores many small chunks in
one object, a shard.  It differs in two ways:

* its index lists only the chunks that exist, so a mostly empty shard stays
  small;
* it groups neighbouring chunks into **runs** of similar size, the leaves of an
  octree, which a program can read as units.

The array, its chunk grid and its objects are what `sharding_indexed` gives: a
shard is still one object, and runs are byte ranges inside it.  Unmodified
zarr-python (3.2 to 3.4) loads the codec through its entry point.  The format is
specified in the codec's [proposed entry](https://github.com/Andrew-Keenlyside/zarr-octree/blob/main/registry/codecs/octree_sharding/README.md)
in the Zarr extensions registry.

## Runs against constant chunks

![Constant chunks against the runs of one shard on a synthetic point cloud, and how many points each holds](https://raw.githubusercontent.com/Andrew-Keenlyside/zarr-octree/main/bench/results/figures/concept.png)

A constant chunk holds as many points as happen to fall in it: on the left,
3,244 chunks of 1 to 63k points.  On the right, the same points in one shard of
128³ small chunks, cut into 407 runs aimed at 8k points.  A run covers a large
volume where the data are sparse and a small one where they are dense.  86 % of
the runs are within a factor of ten of the target, against 11 % of the constant
chunks.  No run of several chunks exceeds four times the target; some are far
lighter, where a sparse block lies beside a dense one.  (Synthetic points: three
clusters with broad tails, 2.27 M points; `bench/figures_concept.py`.)

## Results

2 M clustered points in 128³ cells, one chunk a cell, 16³ cells a shard, read
through zarr 3.4.2 with 20 ms latency, 100 MB/s per request and 10 connections:

| | `sharding_indexed` | `octree_sharding` |
| - | - | - |
| store size | 64.0 MB | **33.1 MB** |
| of which index | 33.6 MB | **2.7 MB** |
| 8³-cell box: requests, data read, time | 4, 0.66 MB, 140 ms | 4, 0.50 MB, 143 ms |
| 32³-cell box: requests, data read, time | 53, 5.7 MB, 4.7 s | 54, 4.5 MB, 4.6 s |

* **The store is half the size**, because the index takes 6 bytes per stored
  chunk instead of 16 bytes per possible chunk.  The gain shrinks as shards fill
  up: on a denser 4 M-point store written through zarr-vectors it was 12 %.
* **Queries take the same time** and read about a quarter less data.

So the codec is worth having for **store size**, and for programs that work in
**units of bounded size** (`read_runs`), not for faster queries.  Every
benchmark is in [`bench/RESULTS.md`](https://github.com/Andrew-Keenlyside/zarr-octree/blob/main/bench/RESULTS.md).

## Using it

The codec (`pip install -e .`; anyone reading the array needs the package too
— without it zarr refuses the array as an unknown codec).  Python 3.12 or
later and zarr 3.2 to 3.4:

```python
import zarr
from zarr.codecs import BytesCodec, ZstdCodec
from zarr_octree import OctreeShardingCodec

codec = OctreeShardingCodec(chunk_shape=(16, 16, 16), codecs=[BytesCodec(), ZstdCodec()],
                            target=100_000)                         # the default: runs aimed at 100 kB
arr = zarr.create_array("data.zarr", shape=(256, 256, 256), chunks=(128, 128, 128),  # chunks = shard shape
                        serializer=codec, compressors=None, dtype="float32", fill_value=0)
arr[:] = ...                                   # any zarr reads and writes
```

`layout="octree"` (the default) groups inner chunks into the leaves of an
octree aimed at `target`, at most four times it; `layout="runs"` cuts Z-order
runs between `min_weight` and `max_weight` instead, which also merges the light
leaves an octree leaves beside dense ones.  In both, one chunk heavier than the
bound is a run of its own.  Sizes are in encoded bytes, or in any unit with a
registered weigher (`register_weigher("vertices", fn)`, then `unit="vertices"`).

## How the codec stores a shard

The array, its shards, inner chunks and keys are what `sharding_indexed`
gives; only the bytes inside a shard differ (format in
[the specification](https://github.com/Andrew-Keenlyside/zarr-octree/blob/main/registry/codecs/octree_sharding/README.md)):

* inner chunks in Z-order, contiguous, grouped into runs;
* a **sparse index**: one row per stored chunk (a Z-order code and a length;
  offsets are implied) plus the run table, fetched with one suffix read;
* partial reads take one byte range per run touched and merge nearby ranges into
  one request, by zarr's own settings (`array.sharding_coalesce_max_gap_bytes`
  and `array.sharding_coalesce_max_bytes` from zarr 3.4); `read_runs` hands whole
  runs to consumers that want bounded units.

## Status

* To be proposed for the Zarr extensions registry as `octree_sharding`; the
  format is frozen at index version 3.  Arrays written by zarr-octree 0.3 and
  earlier (codec `zarr_octree_sharding`, index version 2) still read, and keep
  that format when edited; new arrays never use it.
* Tested (`pytest`) on zarr 3.2.1 and 3.4.2.  The codec subclasses zarr's
  `ShardingCodec` and uses some of its private internals, so it accepts zarr
  below 3.5 only, until a newer release has been tested.
* A reader checks every index before using it (sorted codes inside the shard,
  a consistent run table, lengths that fit); a bad index is a `ValueError`.
* zarr-vectors uses it (`Layout(octree=...)`, `sharding.set_octree`).
* Not done: concurrent writers to one shard, tests on real object stores.

## Files

```
src/zarr_octree/codec.py       the octree codec
src/zarr_octree/tree.py        Morton codes and the two run partitions
src/zarr_octree/instrument.py  counting / latency store for tests and benchmarks
tests/                         pytest
bench/make_points.py           the synthetic densMAP point cloud
bench/bench_zv.py              the codec through zarr-vectors; figures_zv.py draws it
bench/figures_concept.py       the figure above
bench/bench_registry.py        octree against sharding_indexed (also in Z-order), through zarr alone
bench/RESULTS.md               every benchmark and number
registry/codecs/octree_sharding/        the format: the registry entry (README.md, schema.json, example.zarr)
registry/make_example.py       writes example.zarr and its annotated hex dump
```
