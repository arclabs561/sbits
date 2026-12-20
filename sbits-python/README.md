# sbits

Store bit vectors, sorted integers and symbol sequences compactly. Query them
with rank, select and indexed access.

Python bindings for the [sbits](https://crates.io/crates/sbits) Rust crate.

## Install

    pip install sbits

## Quick start

```python
from sbits import BitVector, EliasFano, PartitionedEliasFano, WaveletTree

# Bit vector with O(1) rank and O(log n) select
bv = BitVector([True, False, True, True, False, True])
bv.rank(4)    # 3 -- number of set bits in [0, 4)
bv.select(2)  # 3 -- position of the 3rd set bit (0-indexed)
bv.get(0)     # True

# Elias-Fano compressed sorted integers
ef = EliasFano([10, 20, 30, 100, 1000])
ef[0]              # 10
ef[2]              # 30
30 in ef           # True
ef.rank(55)        # 3 -- number of values < 55
ef.successor(55)   # 100 -- smallest value >= 55
ef.predecessor(55) # 30 -- largest value <= 55

# Wavelet tree: rank/select over arbitrary integer alphabets
wt = WaveletTree([3, 1, 2, 0, 3, 0, 1, 2], sigma=4)
wt.access(0)     # 3
wt.rank(3, 8)    # 2 -- occurrences of 3 in [0, 8)
wt.select(3, 0)  # 0 -- position of first 3
```

## API

### BitVector

| Name | Description |
|------|-------------|
| `bv = BitVector(bits)` | Construct from booleans, supports rank/select/get |
| `bv.rank(i)` | Count set bits in [0, i), O(1) |
| `bv.rank0(i)` | Count *unset* bits in [0, i), O(1) |
| `bv.select(k)` | Position of k-th set bit (0-indexed), O(log n) |
| `bv.select0(k)` | Position of k-th *unset* bit (0-indexed), O(log n) |
| `bv.get(i)` or `bv[i]` | Test whether bit i is set |
| `bv.len()` or `len(bv)` | Total number of bits |
| `bv.count_ones()` | Total number of set bits |
| `bv.heap_bytes()` | Heap memory usage in bytes |
| `iter(bv)` | Iterate over the bits |
| `bv.to_numpy()` | Export as numpy boolean array |
| `bv.to_bytes()` | Serialize to a stable binary encoding |
| `bv = BitVector.from_bytes(data)` | Deserialize from bytes produced by `to_bytes()` |

### EliasFano

| Name | Description |
|------|-------------|
| `ef = EliasFano(values)` | Construct from sorted non-negative integers |
| `ef.get(i)` or `ef[i]` | Value at index i |
| `ef.contains(v)` or `v in ef` | Membership test |
| `ef.successor(v)` or `ef.next_geq(v)` | Smallest value >= v |
| `ef.predecessor(v)` | Largest value <= v |
| `ef.rank(v)` | Number of values < v |
| `ef.len()` or `len(ef)` | Total number of values |
| `ef.universe_size()` | Universe size used to build this structure |
| `ef.heap_bytes()` | Heap memory usage in bytes |
| `ef.to_numpy()` | Export as numpy uint64 array |
| `ef.to_bytes()` | Serialize to a stable binary encoding |
| `ef = EliasFano.from_bytes(data)` | Deserialize from bytes produced by `to_bytes()` |

### PartitionedEliasFano

| Name | Description |
|------|-------------|
| `pef = PartitionedEliasFano(values, block_size=128)` | Construct from sorted non-negative integers |
| `pef.get(i)` or `pef[i]` | Value at index i |
| `pef.len()` or `len(pef)` | Total number of values |
| `pef.universe_size()` | Universe size used to build this structure |
| `pef.block_size()` | Maximum number of values per block |
| `pef.num_blocks()` | Number of blocks |
| `pef.heap_bytes()` | Heap memory usage in bytes |
| `pef.to_numpy()` | Export as numpy uint64 array |
| `pef.to_bytes()` | Serialize to a stable binary encoding |
| `pef = PartitionedEliasFano.from_bytes(data)` | Deserialize from bytes produced by `to_bytes()` |

### WaveletTree

| Name | Description |
|------|-------------|
| `wt = WaveletTree(data, sigma)` | Construct from symbol sequence and alphabet size |
| `wt.rank(sym, i)` | Count occurrences of sym in [0, i), O(log sigma) |
| `wt.select(sym, k)` | Position of k-th occurrence of sym |
| `wt.access(i)` | Symbol at position i, O(log sigma) |
| `wt.get(i)` or `wt[i]` | Symbol at position i, O(log sigma) |
| `wt.sigma()` | Alphabet size |
| `wt.heap_bytes()` | Heap memory usage in bytes |
| `wt.to_bytes()` | Serialize to a stable binary encoding |
| `wt = WaveletTree.from_bytes(data)` | Deserialize from bytes produced by `to_bytes()` |

## NumPy support

Constructors accept NumPy arrays or Python lists. Export method (`to_numpy`) return NumPy arrays.

## License

MIT OR Apache-2.0
