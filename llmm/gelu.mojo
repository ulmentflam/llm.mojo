from extensibility import register
from extensibility import InputTensor
from max.gpu.host import DeviceContext
from std.sys import simd_width_of, align_of, get_defined_string
from std.math import sqrt, ceildiv, tanh, pi
from max.gpu.host.info import is_cpu, is_gpu
from extensibility.managed_tensor_slice import (
    _MutableInputTensor as MutableInputTensor,
)
from std.runtime import parallelism_level
from std.algorithm import vectorize
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from llmm.profiler import traced_parallelize
from llmm.memory import ImmutKernelPtr, MutKernelPtr
from llmm.vendor import ctx_target_name, as_input_tensor, as_mutable_tensor
from extensibility import Input, MutableInput, TileTensorable


# ===----------------------------------------------------------------------=== #
# Constants and Comptime Variables
# ===----------------------------------------------------------------------=== #

comptime UNROLL = 4
comptime GELU_CONSTANT = 0.044715
comptime SQRT_TWO_OVER_PI = 0.7978845608028654
# NOTE: Apple Silicon has issues with comptime computing sqrt(2.0 / pi) so we hardcode the value.
# comptime SQRT_TWO_OVER_PI = sqrt(2.0 / pi)

# MLP activation of the trainer, -D LLMM_MLP_ACT=gelu|relu2 (default gelu).
# `mlp_act` / `mlp_act_grad` below are what matmul.mojo's fused-bias/epilogue
# paths call; with the default they ARE `gelu` / `gelu_grad` (identical code).
# relu2 = relu(x)^2 (modded-nanogpt): same shapes and parameters, backward reads
# the same saved pre-activation.
comptime MLP_ACT = get_defined_string["LLMM_MLP_ACT", "gelu"]()
comptime MLP_RELU2 = MLP_ACT == "relu2"


# ===----------------------------------------------------------------------=== #
# GELU Forward
# ===----------------------------------------------------------------------=== #


@always_inline
def gelu[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    comptime assert (
        dtype.is_floating_point()
    ), "gelu requires a floating point dtype"
    var u = SIMD[dtype, width](SQRT_TWO_OVER_PI) * (
        x + GELU_CONSTANT * x * x * x
    )
    var tanh_u = tanh(u)
    return 0.5 * x * (1.0 + tanh_u)


@always_inline
def relu2[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    """Squared ReLU, relu(x)^2."""
    comptime assert (
        dtype.is_floating_point()
    ), "relu2 requires a floating point dtype"
    var r = max(x, SIMD[dtype, width](0))
    return r * r


@always_inline
def mlp_act[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    """The trainer's MLP activation (build constant LLMM_MLP_ACT)."""
    comptime assert (
        MLP_ACT == "gelu" or MLP_ACT == "relu2"
    ), "LLMM_MLP_ACT must be gelu or relu2"
    comptime if MLP_RELU2:
        return relu2(x)
    else:
        return gelu(x)


@always_inline
def _act_fwd[
    act_relu2: Bool, width: Int
](x: SIMD[DType.float32, width]) -> SIMD[DType.float32, width]:
    comptime if act_relu2:
        return relu2(x)
    else:
        return gelu(x)


@always_inline
def _act_bwd[
    act_relu2: Bool, width: Int
](x: SIMD[DType.float32, width]) -> SIMD[DType.float32, width]:
    comptime if act_relu2:
        return relu2_grad(x)
    else:
        return gelu_grad(x)


@always_inline
def _gelu_fwd[
    dtype: DType,
    width: Int,
    aligned: Bool = False,
    act_relu2: Bool = False,
](
    idx: Int,
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
) -> None:
    # `aligned` is opt-in: the CPU caller's worker-chunk offset isn't
    # provably width-aligned (chunk = ceildiv(num_params, max_workers) is a
    # runtime value, not a multiple of width in general), but the GPU
    # caller's idx = global_tid*width IS (same proof as adamw's idx).
    comptime if aligned:
        comptime align = align_of[SIMD[dtype, width]]()
        var x = (
            (x_ptr.unsafe_offset(idx))
            .unsafe_load[width=width, alignment=align]()
            .cast[DType.float32]()
        )
        (out_ptr.unsafe_offset(idx)).unsafe_store[width=width, alignment=align](
            _act_fwd[act_relu2](x).cast[dtype]()
        )
    else:
        var x = (
            (x_ptr.unsafe_offset(idx))
            .unsafe_load[width=width]()
            .cast[DType.float32]()
        )
        (out_ptr.unsafe_offset(idx)).unsafe_store(
            _act_fwd[act_relu2](x).cast[dtype]()
        )


def gelu_fwd_gpu[
    dtype: DType,
    width: Int,
    act_relu2: Bool = False,
](
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
    num_params_arg: Int64,
) -> None:
    var num_params = Int(num_params_arg)
    var idx = Int((block_idx.x * block_dim.x + thread_idx.x) * width)
    if idx + width <= num_params:
        _gelu_fwd[dtype, width, aligned=True, act_relu2=act_relu2](
            idx, out_ptr, x_ptr
        )
    elif idx < num_params:
        # Last vector straddles num_params so handle the remainder one element at a time.
        for i in range(idx, num_params):
            _gelu_fwd[dtype, 1, act_relu2=act_relu2](i, out_ptr, x_ptr)


def gelu_fwd_cpu[
    dtype: DType,
    width: Int,
    act_relu2: Bool = False,
](
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
    num_params: Int,
) raises -> None:
    var max_workers = parallelism_level()
    var chunk = ceildiv(num_params, max_workers)
    var num_workers = ceildiv(num_params, chunk)

    def _worker(w: Int) {imm}:
        var base = w * chunk
        var count = min(chunk, num_params - base)

        @always_inline
        def _simd[
            w: Int,
        ](local: Int) {out_ptr, x_ptr, base}:
            _gelu_fwd[dtype, w, act_relu2=act_relu2](
                base + local, out_ptr, x_ptr
            )

        vectorize[width, unroll_factor=UNROLL](count, _simd)

    traced_parallelize["gelu_fwd"](_worker, num_workers)


def gelu_fwd[
    dtype: DType,
    target: StaticString,
    act_relu2: Bool = False,
](
    output: MutableInputTensor[dtype=dtype, rank=2, static_spec=...],
    x: InputTensor[dtype=dtype, rank=2, static_spec=...],
    ctx: DeviceContext,
) raises -> None:
    comptime width = simd_width_of[dtype]()
    comptime if is_cpu[target]():
        gelu_fwd_cpu[dtype, width, act_relu2](
            output.unsafe_ptr(), x.unsafe_ptr(), x.size()
        )
    elif is_gpu[target]():
        comptime BLOCK_SIZE = 256
        var device_ctx = ctx
        # Each thread handles `width` elements with no grid-stride loop, so
        # the grid must cover every width-wide tile.
        var num_threads = ceildiv(x.size(), width)
        var num_blocks = ceildiv(num_threads, BLOCK_SIZE)

        comptime gpu_kernel = gelu_fwd_gpu[dtype, width, act_relu2]
        var compiled = device_ctx.compile_function[gpu_kernel]()
        device_ctx.enqueue_function(
            compiled,
            output.unsafe_ptr(),
            x.unsafe_ptr(),
            Int64(x.size()),
            grid_dim=(num_blocks,),
            block_dim=(BLOCK_SIZE,),
        )
    else:
        raise Error("Invalid target")


# ===----------------------------------------------------------------------=== #
# Fused bias (+ optional GELU) epilogue — Metal route-around for matmul_fwd.
#
# GOTCHA (Metal): linalg.matmul's fused `elementwise_lambda_fn` epilogue
# produces WRONG results on Apple GPU (probe_matmul_bias.mojo: has_bias=False
# passes with max_abs=0, has_bias=True fails with max_abs≈74; see also
# docs/ai/ai_assisted_optimizations_and_benchmarks.md). Root cause is a bug in
# how the Metal backend lowers the elementwise lambda into the GEMM kernel.
#
# On NVIDIA, matmul_fwd uses the cuBLASLt BIAS (and optionally GELU_AUX_BIAS)
# epilogue directly inside the GEMM, so this function is not called from the
# NVIDIA path when USE_GELU_FUSION=True (see matmul.mojo). On Metal, matmul_fwd
# runs a plain GEMM (no epilogue) and then calls bias_gelu_fwd in a separate
# pass to apply the bias and GELU, matching the CPU epilogue exactly.
# ===----------------------------------------------------------------------=== #


@always_inline
def _bias_gelu_kernel_vec[
    dtype: DType,
    has_bias: Bool,
    use_gelu: Bool,
    vec: Int,
](
    out_ptr: MutKernelPtr[dtype],
    pre_gelu_ptr: MutKernelPtr[dtype],
    bias_ptr: ImmutKernelPtr[dtype],
    rows_arg: Int64,
    out_channels_arg: Int64,
) -> None:
    var rows = Int(rows_arg)
    var out_channels = Int(out_channels_arg)
    # 2D grid following the encoder_fwd_gpu_kernel convention:
    #   grid_dim = (rows, num_col_tiles),  block_dim = (BLOCK_SIZE,)
    #   block_idx.x = row,  block_idx.y = column-tile
    # col_base is the first column this thread owns; the bias index equals
    # col_base with NO i % out_channels modulo — the row coordinate lives in
    # block_idx.x, not encoded in a flat linear index.
    var row = Int(block_idx.x)
    var col_base = (
        Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    ) * vec
    if row >= rows or col_base >= out_channels:
        return
    var i_base = row * out_channels + col_base
    if col_base + vec <= out_channels:
        # Full vector: all vec elements are within the row.
        var v = (
            (out_ptr.unsafe_offset(i_base))
            .unsafe_load[width=vec]()
            .cast[DType.float32]()
        )
        comptime if has_bias:
            v = (
                v
                + (bias_ptr.unsafe_offset(col_base))
                .unsafe_load[width=vec]()
                .cast[DType.float32]()
            )
        comptime if use_gelu:
            (pre_gelu_ptr.unsafe_offset(i_base)).unsafe_store(v.cast[dtype]())
            (out_ptr.unsafe_offset(i_base)).unsafe_store(
                mlp_act[DType.float32, vec](v).cast[dtype]()
            )
        else:
            (out_ptr.unsafe_offset(i_base)).unsafe_store(v.cast[dtype]())
    else:
        # Tail: fewer than vec columns remain before the row boundary.
        # Guarded generically; never reached when out_channels % vec == 0
        # (all real OC values — 768, 2304, 3072 — are divisible by 8).
        for k in range(out_channels - col_base):
            var v = ((out_ptr.unsafe_offset(i_base)).unsafe_offset(k))[].cast[
                DType.float32
            ]()
            comptime if has_bias:
                v = (
                    v
                    + (
                        (bias_ptr.unsafe_offset(col_base)).unsafe_offset(k)
                    )[].cast[DType.float32]()
                )
            comptime if use_gelu:
                (
                    (pre_gelu_ptr.unsafe_offset(i_base)).unsafe_offset(k)
                )[] = v.cast[dtype]()
                ((out_ptr.unsafe_offset(i_base)).unsafe_offset(k))[] = mlp_act[
                    DType.float32, 1
                ](v).cast[dtype]()
            else:
                ((out_ptr.unsafe_offset(i_base)).unsafe_offset(k))[] = v.cast[
                    dtype
                ]()


def bias_gelu_fwd[
    dtype: DType,
    target: StaticString,
    has_bias: Bool = True,
    use_gelu: Bool = False,
](
    out_ptr: MutKernelPtr[dtype],
    pre_gelu_ptr: MutKernelPtr[dtype],
    bias_ptr: ImmutKernelPtr[dtype],
    rows: Int,
    out_channels: Int,
    ctx: DeviceContext,
) raises -> None:
    var n = rows * out_channels
    comptime if is_cpu[target]():
        for i in range(n):
            var v = out_ptr[unsafe_offset=i].cast[DType.float32]()
            comptime if has_bias:
                v = (
                    v
                    + bias_ptr[unsafe_offset=i % out_channels].cast[
                        DType.float32
                    ]()
                )
            comptime if use_gelu:
                pre_gelu_ptr[unsafe_offset=i] = v.cast[dtype]()
                out_ptr[unsafe_offset=i] = mlp_act[DType.float32, 1](v).cast[
                    dtype
                ]()
            else:
                out_ptr[unsafe_offset=i] = v.cast[dtype]()
    elif is_gpu[target]():
        # Vectorized 2D-grid dispatch: rows × column-tiles, each thread
        # handles `VEC` contiguous columns.  Eliminates the per-element
        # `i % out_channels` modulo (row index lives in block_idx.x) and
        # issues vec-wide SIMD loads/stores instead of scalar ones.
        comptime BLOCK_SIZE = 256
        comptime VEC = simd_width_of[dtype]()
        var device_ctx = ctx
        var num_col_tiles = ceildiv(out_channels, BLOCK_SIZE * VEC)
        comptime gpu_kernel = _bias_gelu_kernel_vec[
            dtype, has_bias, use_gelu, VEC
        ]
        var compiled = device_ctx.compile_function[gpu_kernel]()
        device_ctx.enqueue_function(
            compiled,
            out_ptr,
            pre_gelu_ptr,
            bias_ptr,
            Int64(rows),
            Int64(out_channels),
            grid_dim=(rows, num_col_tiles),
            block_dim=(BLOCK_SIZE,),
        )
    else:
        raise Error("Invalid target")


@register("gelu_fwd")
struct GeluFwd:
    @staticmethod
    def execute(
        output_arg: Some[MutableInput & TileTensorable],
        x_arg: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output_arg).dtype
        var output = as_mutable_tensor[dtype, 2](output_arg)
        var x = as_input_tensor[dtype, 2](x_arg)
        comptime target = ctx_target_name[ctx.target]()
        if output.size() != x.size():
            raise Error("output and x must have the same size")
        gelu_fwd[dtype, target](output, x, ctx)


# ===----------------------------------------------------------------------=== #
# GELU Backward
# ===----------------------------------------------------------------------=== #


@always_inline
def gelu_grad[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    comptime assert (
        dtype.is_floating_point()
    ), "gelu_grad requires a floating point dtype"
    var u = SIMD[dtype, width](SQRT_TWO_OVER_PI) * (
        x + GELU_CONSTANT * x * x * x
    )
    var tanh_u = tanh(u)
    var du_dx = SIMD[dtype, width](SQRT_TWO_OVER_PI) * (
        1.0 + 3.0 * GELU_CONSTANT * x * x
    )
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u * tanh_u) * du_dx


@always_inline
def relu2_grad[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    """Derivative of relu(x)^2: 2 * relu(x), 0 at x <= 0 like torch autograd."""
    comptime assert (
        dtype.is_floating_point()
    ), "relu2_grad requires a floating point dtype"
    return SIMD[dtype, width](2) * max(x, SIMD[dtype, width](0))


@always_inline
def mlp_act_grad[
    dtype: DType,
    width: Int,
](x: SIMD[dtype, width],) -> SIMD[dtype, width]:
    """Derivative of the trainer's MLP activation (build constant LLMM_MLP_ACT).
    """
    comptime if MLP_RELU2:
        return relu2_grad(x)
    else:
        return gelu_grad(x)


@always_inline
def _gelu_bwd[
    dtype: DType,
    width: Int,
    aligned: Bool = False,
    act_relu2: Bool = False,
](
    idx: Int,
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
) -> None:
    # `aligned` is opt-in — see _gelu_fwd for the CPU-vs-GPU offset proof.
    comptime if aligned:
        comptime align = align_of[SIMD[dtype, width]]()
        var x = (
            (x_ptr.unsafe_offset(idx))
            .unsafe_load[width=width, alignment=align]()
            .cast[DType.float32]()
        )
        (out_ptr.unsafe_offset(idx)).unsafe_store[width=width, alignment=align](
            _act_bwd[act_relu2](x).cast[dtype]()
        )
    else:
        var x = (
            (x_ptr.unsafe_offset(idx))
            .unsafe_load[width=width]()
            .cast[DType.float32]()
        )
        (out_ptr.unsafe_offset(idx)).unsafe_store(
            _act_bwd[act_relu2](x).cast[dtype]()
        )


def gelu_bwd_gpu[
    dtype: DType,
    width: Int,
    act_relu2: Bool = False,
](
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
    num_params_arg: Int64,
) -> None:
    var num_params = Int(num_params_arg)
    var idx = Int((block_idx.x * block_dim.x + thread_idx.x) * width)
    if idx + width <= num_params:
        _gelu_bwd[dtype, width, aligned=True, act_relu2=act_relu2](
            idx, out_ptr, x_ptr
        )
    elif idx < num_params:
        # Last vector straddles num_params so handle the remainder one element at a time.
        for i in range(idx, num_params):
            _gelu_bwd[dtype, 1, act_relu2=act_relu2](i, out_ptr, x_ptr)


def gelu_bwd_cpu[
    dtype: DType,
    width: Int,
    act_relu2: Bool = False,
](
    out_ptr: MutKernelPtr[dtype],
    x_ptr: ImmutKernelPtr[dtype],
    num_params: Int,
) raises -> None:
    var max_workers = parallelism_level()
    var chunk = ceildiv(num_params, max_workers)
    var num_workers = ceildiv(num_params, chunk)

    def _worker(w: Int) {imm}:
        var base = w * chunk
        var count = min(chunk, num_params - base)

        @always_inline
        def _simd[
            w: Int,
        ](local: Int) {out_ptr, x_ptr, base}:
            _gelu_bwd[dtype, w, act_relu2=act_relu2](
                base + local, out_ptr, x_ptr
            )

        vectorize[width, unroll_factor=UNROLL](count, _simd)

    traced_parallelize["gelu_bwd"](_worker, num_workers)


def gelu_bwd[
    dtype: DType,
    target: StaticString,
    act_relu2: Bool = False,
](
    output: MutableInputTensor[dtype=dtype, rank=2, static_spec=...],
    x: InputTensor[dtype=dtype, rank=2, static_spec=...],
    ctx: DeviceContext,
) raises -> None:
    comptime width = simd_width_of[dtype]()
    comptime if is_cpu[target]():
        gelu_bwd_cpu[dtype, width, act_relu2](
            output.unsafe_ptr(), x.unsafe_ptr(), x.size()
        )
    elif is_gpu[target]():
        comptime BLOCK_SIZE = 256
        var device_ctx = ctx
        # Each thread handles `width` elements with no grid-stride loop, so
        # the grid must cover every width-wide tile.
        var num_threads = ceildiv(x.size(), width)
        var num_blocks = ceildiv(num_threads, BLOCK_SIZE)

        comptime gpu_kernel = gelu_bwd_gpu[dtype, width, act_relu2]
        var compiled = device_ctx.compile_function[gpu_kernel]()
        device_ctx.enqueue_function(
            compiled,
            output.unsafe_ptr(),
            x.unsafe_ptr(),
            Int64(x.size()),
            grid_dim=(num_blocks,),
            block_dim=(BLOCK_SIZE,),
        )
    else:
        raise Error("Invalid target")


@register("gelu_bwd")
struct GeluBwd:
    @staticmethod
    def execute(
        output_arg: Some[MutableInput & TileTensorable],
        x_arg: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output_arg).dtype
        var output = as_mutable_tensor[dtype, 2](output_arg)
        var x = as_input_tensor[dtype, 2](x_arg)
        comptime target = ctx_target_name[ctx.target]()
        if output.size() != x.size():
            raise Error("output and x must have the same size")
        gelu_bwd[dtype, target](output, x, ctx)


# relu2 siblings of the registered ops: always compiled (independent of
# LLMM_MLP_ACT) so tests/test_gelu_equivalence.py covers them in the default
# build; same signatures as gelu_fwd / gelu_bwd.
@register("relu2_fwd")
struct Relu2Fwd:
    @staticmethod
    def execute(
        output_arg: Some[MutableInput & TileTensorable],
        x_arg: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output_arg).dtype
        var output = as_mutable_tensor[dtype, 2](output_arg)
        var x = as_input_tensor[dtype, 2](x_arg)
        comptime target = ctx_target_name[ctx.target]()
        if output.size() != x.size():
            raise Error("output and x must have the same size")
        gelu_fwd[dtype, target, True](output, x, ctx)


@register("relu2_bwd")
struct Relu2Bwd:
    @staticmethod
    def execute(
        output_arg: Some[MutableInput & TileTensorable],
        x_arg: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output_arg).dtype
        var output = as_mutable_tensor[dtype, 2](output_arg)
        var x = as_input_tensor[dtype, 2](x_arg)
        comptime target = ctx_target_name[ctx.target]()
        if output.size() != x.size():
            raise Error("output and x must have the same size")
        gelu_bwd[dtype, target, True](output, x, ctx)
