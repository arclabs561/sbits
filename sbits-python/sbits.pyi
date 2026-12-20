from typing import Iterator, Optional, Union

import numpy as np
from numpy.typing import NDArray

__version__: str

class BitVector:
    """Succinct bit vector with O(1) rank and select.

    Space: n + o(n) bits (near-optimal with small auxiliary structures).
    """

    def __init__(self, bits: Union[NDArray[np.bool_], list[bool]]) -> None:
        """Construct from a sequence of booleans.

        Args:
            bits: Boolean values as numpy array or list.
        """
        ...

    def rank(self, i: int) -> int:
        """Count set bits in [0, i). O(1) time."""
        ...

    def rank0(self, i: int) -> int:
        """Count unset bits in [0, i). O(1) time."""
        ...

    def select(self, k: int) -> Optional[int]:
        """Position of the k-th set bit (0-indexed). O(1) time.

        Returns None if k >= count_ones.
        """
        ...

    def select0(self, k: int) -> Optional[int]:
        """Position of the k-th unset bit (0-indexed). O(1) time.

        Returns None if k >= count_zeros.
        """
        ...

    def get(self, i: int) -> bool:
        """Return True if the bit at index i is set."""
        ...

    def count_ones(self) -> int:
        """Number of set bits in the entire vector."""
        ...

    def heap_bytes(self) -> int:
        """Heap memory usage in bytes."""
        ...

    def to_numpy(self) -> NDArray[np.bool_]:
        """Export all bits as a numpy boolean array."""
        ...

    def to_bytes(self) -> bytes:
        """Serialize to a stable binary encoding."""
        ...

    @classmethod
    def from_bytes(cls, data: bytes) -> "BitVector":
        """Deserialize from bytes produced by to_bytes()."""
        ...

    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> bool: ...
    def __iter__(self) -> Iterator[bool]: ...
    def __repr__(self) -> str: ...

class EliasFano:
    """Elias-Fano encoding for sorted sequences of non-negative integers.

    Space: 2n + n*ceil(log2(u/n)) + o(n) bits, where u is the universe size.
    """

    def __init__(
        self,
        values: Union[
            NDArray[np.uint32], NDArray[np.uint64], NDArray[np.int64], list[int]
        ],
    ) -> None:
        """Construct from a sorted sequence of non-negative integers.

        Args:
            values: Sorted values as numpy array (uint32, uint64, or int64) or list.
        """
        ...

    def get(self, i: int) -> int:
        """Return the value at index i. O(1) time."""
        ...

    def contains(self, value: int) -> bool:
        """Return True if the value is present (linear scan)."""
        ...

    def successor(self, target: int) -> int:
        """Return the smallest value >= target, or None."""
        ...

    def predecessor(self, target: int) -> int:
        """Return the largest value <= target, or None."""
        ...

    def next_geq(self, target: int) -> int:
        """Alias for successor (standard IR name)."""
        ...

    def rank(self, target: int) -> int:
        """Return the number of encoded values strictly less than target."""
        ...

    def heap_bytes(self) -> int:
        """Return the heap memory usage in bytes."""
        ...

    def universe_size(self) -> int:
        """Return the universe size used to build this structure."""
        ...

    def to_numpy(self) -> NDArray[np.uint64]:
        """Export all values as a numpy uint64 array."""
        ...

    def to_bytes(self) -> bytes:
        """Serialize to a stable binary encoding."""
        ...

    @classmethod
    def from_bytes(cls, data: bytes) -> "EliasFano":
        """Deserialize from bytes produced by to_bytes()."""
        ...

    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def __contains__(self, value: int) -> bool: ...
    def __getitem__(self, i: int) -> int: ...
    def __repr__(self) -> str: ...

class PartitionedEliasFano:
    """Partitioned Elias-Fano encoding for clustered monotone sequences.

    Splits the sequence into blocks with local universes for better compression.
    """

    def __init__(
        self,
        values: Union[
            NDArray[np.uint32], NDArray[np.uint64], NDArray[np.int64], list[int]
        ],
        block_size: int = 128,
    ) -> None:
        """Construct from a sorted sequence.

        Args:
            values: Sorted values as numpy array (uint32, uint64, or int64) or list.
            block_size: Maximum number of items per block (default 128).
        """
        ...

    def get(self, i: int) -> int:
        """Return the value at index i. O(1) time."""
        ...

    def universe_size(self) -> int:
        """Return the universe size used to build this structure."""
        ...

    def block_size(self) -> int:
        """Return the maximum number of values per block."""
        ...

    def num_blocks(self) -> int:
        """Return the number of blocks."""
        ...

    def heap_bytes(self) -> int:
        """Return the heap memory usage in bytes."""
        ...

    def to_bytes(self) -> bytes:
        """Serialize to a stable binary encoding."""
        ...

    @classmethod
    def from_bytes(cls, data: bytes) -> "PartitionedEliasFano":
        """Deserialize from bytes produced by to_bytes()."""
        ...

    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> int: ...
    def __repr__(self) -> str: ...

class WaveletTree:
    """Wavelet tree for rank/select over arbitrary integer alphabets.

    Space: n*ceil(log2(sigma)) + o(n*log(sigma)) bits.
    """

    def __init__(self, data: Union[NDArray[np.uint32], list[int]], sigma: int) -> None:
        """Construct from a sequence and alphabet size.

        Args:
            data: Symbol sequence as numpy uint32 array or list.
            sigma: Alphabet size (number of distinct symbols).
        """
        ...

    def rank(self, symbol: int, i: int) -> int:
        """Count occurrences of symbol in [0, i). O(log(sigma)) time."""
        ...

    def select(self, symbol: int, k: int) -> Optional[int]:
        """Position of the k-th occurrence of symbol (0-indexed). O(log(sigma)) time.

        Returns None if fewer than k+1 occurrences exist.
        """
        ...

    def access(self, i: int) -> int:
        """Return the symbol at index i. O(log(sigma)) time."""
        ...

    def get(self, i: int) -> int | None:
        """Return the symbol at index i, or None if out of bounds."""
        ...

    def sigma(self) -> int:
        """Return the alphabet size."""
        ...

    def heap_bytes(self) -> int:
        """Heap memory usage in bytes."""
        ...

    def to_bytes(self) -> bytes:
        """Serialize to a stable binary encoding."""
        ...

    @classmethod
    def from_bytes(cls, data: bytes) -> "WaveletTree":
        """Deserialize from bytes produced by to_bytes()."""
        ...

    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> int: ...
    def __repr__(self) -> str: ...
