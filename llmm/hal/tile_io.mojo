# ===----------------------------------------------------------------------=== #
# hal.tile_io: DRAM <-> SMEM tile movement and the padded transpose tile.
#
# NVIDIA and Metal share one implementation, `layout.tile_io`: cp.async on
# NVIDIA, the documented synchronous fallback on Apple. The hal only adds
# `commit` / `wait_all` so recipes never spell vendor calls, plus
# `TransposeTile`. `load` ALWAYS passes `masked=True` when a bound is given,
# because MMA recipes rely on zero tails (unmasked leaves the tail stale;
# tests/mac/pd_tileio.mojo -D MASKED=1 shows it). Callers pass tiles already
# `.vectorize[1, W]()`-ed, as tests/mac/pd_tileio.mojo does;
# `thread_layout` distributes the vectors over the block.
#
# CPU: no SMEM. `load` / `store` are plain element copies, so a CPU recipe can
# tile for cache through a stack buffer, or just read DRAM directly.
# Metal gotcha: never `address_space_cast[GENERIC]` a threadgroup pointer.
#
# Why this abstraction. Before the hal the tree had 3 hand-written DRAM ->
# SMEM element-loop copies and 4 copies of the 32x33 padded transpose tile
# (matmul transpose-add, RHT, two fp8 quantize kernels).
#
# - Why wrap `layout.tile_io` instead of writing a loader: it already covers
#   both GPU vendors (cp.async on NVIDIA, a documented synchronous fallback
#   on Apple), so a second implementation would only be a second thing to
#   keep correct. The hal adds the protocol names (`commit`, `wait_all`) so a
#   recipe reads the same on every backend and never spells a vendor call.
# - Why `TransposeTile`: a column read of a 32x32 fp32 tile hits one SMEM
#   bank 32 times; one pad column (stride 33) spreads it over all 32 banks.
#   It is a struct because the pad and the (r, c) -> (c, r) swap are the
#   bug-prone part, and 4 kernels had each re-derived them.
# - Not abstracted: the thread layout. It depends on the recipe's tile shape,
#   so it stays an argument (`thread_layout`).
# ===----------------------------------------------------------------------=== #

from layout import TileTensor
from layout.layout import Layout
from layout.tile_io import copy_dram_to_sram_async, copy_sram_to_dram
from max.gpu import barrier
from max.gpu.memory import (
    AddressSpace,
    async_copy_commit_group,
    async_copy_wait_all,
)
from std.memory import Pointer

from .target import Device, Cpu


struct TileIO:
    """Static namespace: the DRAM <-> SMEM movement protocol."""

    @staticmethod
    @always_inline
    def load[
        thread_layout: Layout
    ](
        dst: TileTensor[mut=True, address_space=AddressSpace.shared, ...],
        src: TileTensor[address_space=AddressSpace.generic, ...],
        valid_rows: Int,
    ):
        """DRAM -> SMEM for one block. Rows >= `valid_rows` are zero-filled.

        Asynchronous on NVIDIA: follow with `commit()` and `wait_all()`
        before reading `dst`. Pass `valid_rows = src.dim[0]()` for a full tile.
        """
        copy_dram_to_sram_async[thread_layout=thread_layout, masked=True](
            dst, src, valid_rows
        )

    @staticmethod
    @always_inline
    def commit():
        """`cp.async.commit_group` on NVIDIA; no-op on Metal."""
        comptime if Device.HAS_ASYNC_COPY:
            async_copy_commit_group()

    @staticmethod
    @always_inline
    def wait_all():
        """Wait for every committed load, then `barrier()` so all threads see it.
        """
        comptime if Device.HAS_ASYNC_COPY:
            async_copy_wait_all()
        barrier()

    @staticmethod
    @always_inline
    def store[
        thread_layout: Layout
    ](
        dst: TileTensor[mut=True, address_space=AddressSpace.generic, ...],
        src: TileTensor[address_space=AddressSpace.shared, ...],
        valid_rows: Int,
    ):
        """SMEM -> DRAM for one block; rows >= `valid_rows` are not written."""
        copy_sram_to_dram[thread_layout=thread_layout, masked=True](
            dst, src, valid_rows
        )


@always_inline
def cpu_copy_tile(
    dst: TileTensor[mut=True, ...], src: TileTensor[...], valid_rows: Int
):
    """CPU form of `TileIO.load/store` for a 2-D tile: copy rows < valid_rows,
    zero the rest. Same element type and shape required."""
    comptime assert dst.rank == 2
    for i in range(Int(dst.dim[0]())):
        for j in range(Int(dst.dim[1]())):
            if i < valid_rows:
                dst[i, j] = rebind[dst.ElementType](src[i, j])
            else:
                dst[i, j] = rebind[dst.ElementType](
                    SIMD[dst.dtype, dst.element_size](0)
                )


struct TransposeTile[dtype: DType, TILE: Int = 32]:
    """The 32x33 padded SMEM tile used for 32x32 block transposes. `PAD`
    removes the bank conflict of a column read.

    Usage inside a kernel (block of TILE x 8 threads, or any layout that
    covers the tile): `t = TransposeTile[dt].alloc()`, then
    `t.put(r, c, v)` for the row-major source read, `barrier()`, and
    `t.get(c, r)` to read it back transposed.
    """

    comptime PAD = 1
    comptime STRIDE = Self.TILE + Self.PAD
    comptime Ptr = Pointer[
        Scalar[Self.dtype],
        MutUntrackedOrigin,
        address_space=AddressSpace.shared,
    ]

    var ptr: Self.Ptr

    @always_inline
    def __init__(out self, ptr: Self.Ptr):
        self.ptr = ptr

    @staticmethod
    @always_inline
    def alloc() -> Self:
        from std.memory import stack_allocation

        return Self(
            stack_allocation[
                Self.TILE * Self.STRIDE,
                Self.dtype,
                address_space=AddressSpace.shared,
            ]()
        )

    @always_inline
    def put(self, r: Int, c: Int, v: Scalar[Self.dtype]):
        self.ptr[unsafe_offset=r * Self.STRIDE + c] = v

    @always_inline
    def get(self, r: Int, c: Int) -> Scalar[Self.dtype]:
        return self.ptr[unsafe_offset=r * Self.STRIDE + c]
