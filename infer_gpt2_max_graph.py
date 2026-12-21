"""GPT-2 inference on MAX's graph API (max.graph + max.engine).

The module tree, checkpoint loading, graph construction, compilation and the
sampling loop are wired up; the forward math (every `__call__` marked TODO) is
left to implement, optionally on llmm's own kernels via llmm_attention and
llmm_gelu. The eager-API twin is
`infer_gpt2_max_eager.py`; both share `max_gpt2_common.py`.

How the pieces fit:

    load_checkpoint()  -> float32 numpy weights keyed by canonical names
    GPT2(...)          -> Module tree (below) whose state-dict keys match them
    build_graph()      -> traces GPT2.__call__ over a symbolic [1, seq_len]
                          int64 input into a max.graph.Graph
    session.load()     -> compiles the graph, binding weights by name
    generate()         -> sampling loop calling the compiled model

Run:

    make infer-max-graph                         # CPU, gpt2_124M.bin
    make infer-max-graph ARGS='--device gpu -n 128 --prompt "Hello"'

Acceptance test: tests/test_max_gpt2.py compares logits against a tiny random
Hugging Face GPT-2. It is marked xfail while the forward raises
NotImplementedError and turns into a hard failure (strict xfail) the moment
the forward runs, so drop the marker once it passes.
"""

from __future__ import annotations

import numpy as np
from max.driver import CPU, Accelerator, Buffer, Device, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import (
    AlgebraicDim,
    BufferType,
    DeviceRef,
    Dim,
    Graph,
    TensorType,
    TensorValue,
    Weight,
    ops,
)

from max_gpt2_common import (
    ATTENTION_OP,
    ATTENTION_PARAMETERS,
    GELU_ALGEBRAIC_ROWS,
    GELU_OP,
    GPT2Config,
    Tokenizer,
    base_arg_parser,
    llmm_package,
    load_checkpoint,
    run_generation,
)

# Compute dtype for weights and activations. The loader hands back float32;
# a bf16 path would cast the weights in `load_weights` and the logits back
# to float32 before sampling.
DTYPE = DType.float32
LAYERNORM_EPS = 1e-5


# --- llmm's Mojo kernels as graph ops (the rules they follow are in
# max_gpt2_common). build_graph loads the package; each helper allocates the
# kernel's in-place outputs with ops.buffer_create and reads them back with
# ops.buffer_load.


def _host_scalar(dim: Dim) -> TensorValue:
    """A dimension, symbolic or static, as the 0-d int64 host tensor a
    kernel's Int64 argument takes (host-only: see max_gpt2_common)."""
    return ops.reshape(ops.shape_to_tensor([dim]), []).to(DeviceRef.CPU())


def llmm_attention(q: TensorValue, k: TensorValue, v: TensorValue) -> TensorValue:
    """Causal self-attention on llmm's `attention_fwd` kernel.

    q, k, v: [B, NH, T, HS] on one device, in the kernel dtype; T may be
    symbolic. The kernel applies the causal mask and the 1/sqrt(HS) scale.
    Returns [B, NH, T, HS]. The log-sum-exp it also writes (for the backward)
    is discarded.
    """
    b, nh, t, hs = q.shape
    device = q.device
    out = ops.buffer_create(BufferType(q.dtype, [b, nh, t, hs], device))
    lse = ops.buffer_create(BufferType(DType.float32, [b, nh, t], device))
    ops.inplace_custom(
        name=ATTENTION_OP,
        device=device,
        values=[out, q, k, v, lse, *(_host_scalar(d) for d in (b, nh, t, hs))],
        parameters=dict(ATTENTION_PARAMETERS),
    )
    return ops.buffer_load(out)


# --- Graph-API layers. MAX 26.8 moved its graph-API layer classes to
# max.nn.legacy (deprecated, removal slated for MAX 27.1); max.nn is now the
# eager API used by infer_gpt2_max_eager.py. These few layers are all this
# scaffold needs, built directly on max.graph.Weight and ops. Weight names are
# the dotted attribute paths (list elements by index: `h.0.ln_1.weight`), the
# same keys load_checkpoint produces, and load_state_dict is strict, as the
# legacy Module was.


class Module:
    """Tree of graph-API layers whose `Weight`s are named by attribute path."""

    def _named_weights(self, prefix: str = ""):
        for attr, value in vars(self).items():
            if isinstance(value, Weight):
                yield prefix + attr, value
            elif isinstance(value, Module):
                yield from value._named_weights(f"{prefix}{attr}.")

    def raw_state_dict(self) -> dict[str, Weight]:
        """Weight name -> the `max.graph.Weight` it names in the graph."""
        named = dict(self._named_weights())
        for name, weight in named.items():
            weight.name = name  # what session.load binds weights_registry by
        return named

    def load_state_dict(self, weights: dict[str, np.ndarray]) -> None:
        """Strict: every weight must be present with its exact shape and dtype."""
        expected = self.raw_state_dict()
        missing = sorted(set(expected) - set(weights))
        extra = sorted(set(weights) - set(expected))
        if missing or extra:
            raise ValueError(
                f"state dict mismatch: missing {missing}, unexpected {extra}"
            )
        for name, weight in expected.items():
            array = weights[name]
            shape = tuple(int(d) for d in weight.shape)
            if (
                tuple(array.shape) != shape
                or DType.from_numpy(array.dtype) != weight.dtype
            ):
                raise ValueError(
                    f"{name}: checkpoint has {array.dtype}{list(array.shape)},"
                    f" model expects {weight.dtype}{list(shape)}"
                )
        self._values = dict(weights)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Weight name -> loaded array: the weights_registry for session.load."""
        self.raw_state_dict()
        return self._values


class LayerList(Module):
    """Indexed children: weights named `<attr>.<i>.<name>`."""

    def __init__(self, layers: list[Module]) -> None:
        self.layers = layers

    def _named_weights(self, prefix: str = ""):
        for i, layer in enumerate(self.layers):
            yield from layer._named_weights(f"{prefix}{i}.")

    def __iter__(self):
        return iter(self.layers)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, i: int) -> Module:
        return self.layers[i]


class Linear(Module):
    """y = x @ weight^T + bias, weight [out_dim, in_dim] (PyTorch layout)."""

    def __init__(
        self, in_dim: int, out_dim: int, dtype: DType, device: DeviceRef, has_bias: bool
    ) -> None:
        self.weight = Weight("weight", dtype, (out_dim, in_dim), device)
        self.bias = Weight("bias", dtype, (out_dim,), device) if has_bias else None

    def __call__(self, x: TensorValue) -> TensorValue:
        y = x @ self.weight.to(x.device).T
        return y + self.bias.to(x.device) if self.bias is not None else y


class LayerNorm(Module):
    """Layer norm over the last dim, computed in float32."""

    def __init__(self, dims: int, dtype: DType, device: DeviceRef, eps: float) -> None:
        self.weight = Weight("weight", dtype, (dims,), device)
        self.bias = Weight("bias", dtype, (dims,), device)
        self.eps = eps

    def __call__(self, x: TensorValue) -> TensorValue:
        return ops.layer_norm(
            x.cast(DType.float32),
            gamma=ops.cast(self.weight, DType.float32),
            beta=ops.cast(self.bias, DType.float32),
            epsilon=self.eps,
        ).cast(x.dtype)


class Embedding(Module):
    """Row lookup: weight [vocab_size, hidden_dim] gathered by index."""

    def __init__(
        self, vocab_size: int, hidden_dim: int, dtype: DType, device: DeviceRef
    ) -> None:
        self.device = device
        self.weight = Weight("weight", dtype, (vocab_size, hidden_dim), device)

    def __call__(self, indices: TensorValue) -> TensorValue:
        weight = TensorValue(self.weight).to(self.device)
        return ops.gather(weight, TensorValue(indices).to(self.device), axis=0)


def llmm_gelu(x: TensorValue) -> TensorValue:
    """GELU (tanh approximation, as GPT-2) on llmm's `gelu_fwd` kernel.

    The kernel works on [rows, cols], so leading dims are flattened into rows
    and the input's shape is restored on the way out. They must flatten to
    one static or symbolic dim ([T, C], [1, T, C], [B, C] with B static);
    see GELU_ALGEBRAIC_ROWS for why [2, T, C] cannot.
    """
    shape = list(x.shape)
    x2d = ops.reshape(x, [-1, shape[-1]])
    rows = x2d.shape[0]
    if isinstance(rows, AlgebraicDim):
        raise NotImplementedError(
            GELU_ALGEBRAIC_ROWS.format(dims=shape[:-1], rows=rows)
        )
    out = ops.buffer_create(BufferType(x.dtype, list(x2d.shape), x.device))
    ops.inplace_custom(name=GELU_OP, device=x.device, values=[out, x2d])
    return ops.reshape(ops.buffer_load(out), shape)


class CausalSelfAttention(Module):
    """Multi-head causal self-attention with fused QKV projection."""

    def __init__(self, config: GPT2Config, device: DeviceRef) -> None:
        c = config.channels
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.c_attn = Linear(c, 3 * c, DTYPE, device, has_bias=True)
        self.c_proj = Linear(c, c, DTYPE, device, has_bias=True)

    def __call__(self, x: TensorValue) -> TensorValue:
        """x: [B, T, C] -> [B, T, C].

        TODO: qkv = c_attn(x) split into q, k, v; reshape each to
        [B, num_heads, T, head_dim]; scores = q @ k^T / sqrt(head_dim);
        mask j > i to -inf (ops.band_part or a constant upper-triangular
        mask); softmax; @ v; merge heads back to [B, T, C]; c_proj.
        Or replace the scores-through-@-v steps with llmm_attention(q, k, v).
        """
        raise NotImplementedError("CausalSelfAttention.__call__")


class MLP(Module):
    """Position-wise feed-forward: c_fc -> GELU (tanh approx) -> c_proj."""

    def __init__(self, config: GPT2Config, device: DeviceRef) -> None:
        c = config.channels
        self.c_fc = Linear(c, 4 * c, DTYPE, device, has_bias=True)
        self.c_proj = Linear(4 * c, c, DTYPE, device, has_bias=True)

    def __call__(self, x: TensorValue) -> TensorValue:
        """x: [B, T, C] -> [B, T, C].

        TODO: c_proj(gelu(c_fc(x))). GPT-2 uses the tanh approximation
        (ops.gelu(..., approximate="tanh")), same as llmm/gelu.mojo, which
        llmm_gelu(x) calls.
        """
        raise NotImplementedError("MLP.__call__")


class Block(Module):
    """Pre-LN transformer block."""

    def __init__(self, config: GPT2Config, device: DeviceRef) -> None:
        c = config.channels
        self.ln_1 = LayerNorm(c, DTYPE, device, eps=LAYERNORM_EPS)
        self.attn = CausalSelfAttention(config, device)
        self.ln_2 = LayerNorm(c, DTYPE, device, eps=LAYERNORM_EPS)
        self.mlp = MLP(config, device)

    def __call__(self, x: TensorValue) -> TensorValue:
        """x: [B, T, C] -> [B, T, C].

        TODO: x = x + attn(ln_1(x)); x = x + mlp(ln_2(x)).
        """
        raise NotImplementedError("Block.__call__")


class GPT2(Module):
    """GPT-2 with the LM head tied to the token embedding."""

    def __init__(self, config: GPT2Config, device: DeviceRef) -> None:
        self.config = config
        c = config.channels
        # Padded vocab rows are real rows in the checkpoint (zeros); keeping
        # them means the weights load without reshaping.
        self.wte = Embedding(config.padded_vocab_size, c, DTYPE, device)
        self.wpe = Embedding(config.max_seq_len, c, DTYPE, device)
        self.h = LayerList([Block(config, device) for _ in range(config.num_layers)])
        self.ln_f = LayerNorm(c, DTYPE, device, eps=LAYERNORM_EPS)

    def __call__(self, tokens: TensorValue) -> TensorValue:
        """tokens: int64 [B, T] -> logits: float32 [B, T, padded_vocab_size].

        TODO: x = wte(tokens) + wpe(arange(T)); run every block in self.h;
        ln_f; logits = x @ wte.weight^T (tied head, no bias). Returning the
        padded width is fine: the sampler slices to vocab_size.
        """
        raise NotImplementedError("GPT2.__call__")


def pick_device(name: str) -> Device:
    if name == "gpu":
        if accelerator_count() == 0:
            raise SystemExit("--device gpu: MAX sees no accelerator on this host")
        return Accelerator()
    return CPU()


def build_graph(model: GPT2, device: DeviceRef) -> Graph:
    """Trace the model over a dynamic sequence length into a MAX graph."""
    tokens_type = TensorType(DType.int64, [1, "seq_len"], device=device)
    with Graph(
        "gpt2", input_types=[tokens_type], custom_extensions=[llmm_package()]
    ) as graph:
        graph.output(model(graph.inputs[0].tensor))
    return graph


def load_weights(model: GPT2, weights: dict[str, np.ndarray]) -> None:
    """Bind checkpoint arrays to the module's Weights (strict: names must match)."""
    model.load_state_dict(weights)


def compile_model(
    config: GPT2Config, weights: dict[str, np.ndarray], device: Device
) -> Model:
    device_ref = DeviceRef.from_device(device)
    model = GPT2(config, device_ref)
    load_weights(model, weights)
    graph = build_graph(model, device_ref)
    session = InferenceSession(devices=[device])
    return session.load(graph, weights_registry=model.state_dict())


def make_forward(compiled: Model, device: Device):
    """Adapt the compiled model to the ForwardFn the sampling loop expects."""

    def forward(tokens: np.ndarray) -> np.ndarray:
        (logits,) = compiled.execute(Buffer.from_numpy(tokens).to(device))
        assert isinstance(logits, Buffer)
        return logits.to(CPU()).to_numpy()

    return forward


def main() -> None:
    args = base_arg_parser(__doc__.splitlines()[0]).parse_args()
    config, weights = load_checkpoint(args.checkpoint)
    device = pick_device(args.device)
    print(f"[max-graph] checkpoint: {args.checkpoint}")
    print(f"[max-graph] device: {args.device}, config: {config}")
    compiled = compile_model(config, weights, device)
    run_generation(
        make_forward(compiled, device),
        config,
        Tokenizer(args.tokenizer),
        args.max_tokens,
        args.seed,
        args.prompt,
    )


if __name__ == "__main__":
    main()
