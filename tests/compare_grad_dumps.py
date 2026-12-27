#!/usr/bin/env python3
"""Compare two grad-dump dirs (raw fp32 .bin per tensor). Reference = dir B.

Usage: compare_grad_dumps.py <dir_test> <dir_ref> --criteria backward|reference
                             [--gate NAME] [--csv out.csv]

The fp8 gradient gate is two comparisons, because no single one can be both
tight and stable (docs/ai/fp8_grad_gate_batch_dependence.md):

--criteria backward   test = fp8, ref = the SAME build with
    -D LLMM_FP8_FWD_ONLY=1 (fp8 forward, bf16 backward). Both arms run the
    identical forward, so every difference is the backward GEMMs' quantization
    and nothing else. That error is small and nearly batch-independent
    (per-tensor cosine >= 0.951 and >= 0.986 outside LayerNorm gamma, over 14
    batches at two shapes), so the envelope can sit close enough to catch a
    per-site bug:
      (a) per-tensor cosine floor: > 0.97, or > 0.90 for LayerNorm gamma.
      (b) relL2: median < 0.12; per tensor < 0.25, or < 0.50 for gamma.
      (c) depth spike: outside gamma, no layer's relL2 above 3x the median
          of its two neighbours in the same class. A wgrad fault touches one
          tensor, so it stands out against its own class.
    LayerNorm gamma gets its own bounds: dgamma[c] is a sum over B*T tokens
    of signed terms that mostly cancel, so the same absolute error is a much
    larger fraction of what is left.

--criteria reference  test = fp8, ref = bf16. The fp8 forward rounds weights
    and activations, so the two arms differentiate slightly different
    functions. For most tensors that is a 15-20% relL2 difference, but for the
    cancellation-heavy ones the size of the difference depends on the batch:
    across nine 256-token batches the worst per-tensor cosine of a healthy
    build ranged from 0.675 to 0.938. A per-tensor floor on this comparison
    is therefore a statement about the batch, not the code, and min/max
    statistics cannot be gated. What is stable is the bulk:
      (a) cosine: median > 0.96, 10th percentile > 0.88.
      (b) relL2: median < 0.30, 90th percentile < 0.55.
    This catches gross faults (an operand dequantized by the wrong factor,
    heavy saturation), in the forward or the backward. It does NOT see a mild
    forward saturation; the per-GEMM kernel tests and the loss gates cover
    the forward.

Both profiles also require:
  (d) no NaN/Inf in either dump.
  (e) non-triviality: no tensor is all-zero in either dump. Every criterion
      above is RELATIVE -- it asks whether two dumps agree, and a tensor that
      is all-zero in BOTH scores the best possible value on every one of them
      (cosine 1.0, relL2 0.0, no depth spike, finite). That is the failure
      that let a dead bias-gradient kernel ship in six trained checkpoints
      (docs/ai/dbias_scratch_overrun_silent_zero_bug.md). A dead tensor has
      to be the loudest result here, not the quietest.

Thresholds sit 1.35-2.2x outside the worst healthy value measured, and
`make verify-fp8-grads-selftest` checks that injected scale faults still fail
them. Change a threshold only together with that evidence: a gate tuned until
it passes catches nothing.

Exits 1 if any criterion is violated, with a per-criterion report and a final
`result gate=NAME status=pass|fail` line. Exit 2 on usage/setup errors
(missing files, shape mismatch, tensor set mismatch, no --criteria).
"""

import glob
import os
import re
import sys

import numpy as np

# Healthy ranges quoted beside each threshold are the worst value over the
# calibration set in docs/ai/fp8_grad_gate_batch_dependence.md: dynamic scales
# on nine B=4,T=64 batches and five B=4,T=1024 batches, static scales on four
# B=4,T=1024 batches.
BACKWARD = {
    "cos_floor": 0.97,  # healthy min 0.9863 (wpe)
    "cos_floor_gamma": 0.90,  # healthy min 0.9510
    "rel_median": 0.12,  # healthy max 0.083
    "rel_max": 0.25,  # healthy max 0.165 (wpe)
    "rel_max_gamma": 0.50,  # healthy max 0.3225
    "depth_ratio": 3.0,  # healthy max 2.04x
}
REFERENCE = {
    "cos_median": 0.96,  # healthy min 0.9800
    "cos_p10": 0.88,  # healthy min 0.9320
    "rel_median": 0.30,  # healthy max 0.2222
    "rel_p90": 0.55,  # healthy max 0.3815
}
# Classes whose gradient is a heavily cancelling sum over tokens.
GAMMA_CLASSES = ("ln_1_gamma", "ln_2_gamma", "ln_f_gamma")
# Local trend uses relL2 values themselves; guard against dividing by a
# near-zero local trend on otherwise-tiny tensors (spurious spike flags).
DEPTH_TREND_FLOOR = 0.01

LAYER_RE = re.compile(r"^(.*)_layer(\d+)$")


def load(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.bin"))):
        name = os.path.basename(p)[:-4]
        out[name] = np.fromfile(p, dtype=np.float32)
    return out


def cosine_rel_l2(x, y):
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    cos = (
        float(np.dot(x, y) / (nx * ny))
        if nx > 0 and ny > 0
        else (1.0 if nx == ny else 0.0)
    )
    rel = float(np.linalg.norm(x - y) / ny) if ny > 0 else float(nx)
    return cos, rel


def local_trend(values, i, radius=1):
    """Median of up to `radius` neighbors on each side of index i (excludes
    i itself). Falls back to whatever neighbors exist near a boundary.

    radius=1 (immediate neighbors only) is the tightest, most standard
    reading of "local" -- a small-window spike filter. A wider radius pulls
    in layers further from i, which on this curve (monotonic-with-noise,
    corr -0.68..-0.97 per docs/ai/low_precision_gotchas.md E5, NOT perfectly
    smooth) dilutes the comparison with points less representative of i's
    immediate neighborhood and can flag ordinary local noise near curvature
    changes as a false spike."""
    lo = max(0, i - radius)
    hi = min(len(values), i + radius + 1)
    neigh = [values[j] for j in range(lo, hi) if j != i]
    if not neigh:
        return values[i]
    return float(np.median(neigh))


def tensor_class(name):
    m = LAYER_RE.match(name)
    return m.group(1) if m else name


def _arg(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        print(f"ERROR: {flag} needs a value")
        sys.exit(2)
    return None


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    dt, dr = sys.argv[1], sys.argv[2]
    csv = _arg("--csv")
    criteria = _arg("--criteria")
    gate = _arg("--gate") or f"fp8-grads-{criteria}"
    if criteria not in ("backward", "reference"):
        # No default: the two profiles answer different questions, and a
        # silent fallback to the looser one would pass a backward bug.
        print("ERROR: --criteria backward|reference is required")
        sys.exit(2)

    a, b = load(dt), load(dr)
    keys = sorted(set(a) & set(b))
    missing = sorted(set(a) ^ set(b))
    if missing:
        # A tensor present on one side only is never compared, so it would
        # pass by omission: the quiet failure this gate exists to prevent.
        print(
            "ERROR: tensors present in only one dump:",
            missing[:10],
            "..." if len(missing) > 10 else "",
        )
        sys.exit(2)
    if not keys:
        print("ERROR: no matching tensors found")
        sys.exit(2)

    rows = []  # (name, cosine, relL2, nonfinite_test, nonfinite_ref, size, |x|, |y|)
    for k in keys:
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print(f"SHAPE MISMATCH {k}: {x.shape} vs {y.shape}")
            sys.exit(2)
        cos, rel = cosine_rel_l2(x, y)
        nnan_x = int(np.sum(~np.isfinite(x)))
        nnan_y = int(np.sum(~np.isfinite(y)))
        # Norms are carried through so criterion (e) can distinguish "these two
        # tensors agree" from "there is nothing here to disagree about".
        rows.append(
            (
                k,
                cos,
                rel,
                nnan_x,
                nnan_y,
                y.size,
                float(np.linalg.norm(x)),
                float(np.linalg.norm(y)),
            )
        )

    cosv = np.array([r[1] for r in rows])
    relv = np.array([r[2] for r in rows])
    is_gamma = {r[0]: tensor_class(r[0]) in GAMMA_CLASSES for r in rows}

    def cos_floor(name):
        return BACKWARD["cos_floor_gamma" if is_gamma[name] else "cos_floor"]

    def rel_cap(name):
        return BACKWARD["rel_max_gamma" if is_gamma[name] else "rel_max"]

    print(f"{'tensor':32s} {'cosine':>9s} {'relL2':>9s} {'flags':>8s}")
    for k, c, r, nnx, nny, sz, nx, ny in rows:
        flags = []
        if criteria == "backward":
            if c <= cos_floor(k):
                flags.append("COS")
            if r >= rel_cap(k):
                flags.append("REL")
        if nnx or nny:
            flags.append(f"NONFIN={nnx}/{nny}")
        print(f"{k:32s} {c:9.4f} {r:9.4f} {' '.join(flags):>8s}")

    rel_median = float(np.median(relv))
    cos_median = float(np.median(cosv))
    cos_p10 = float(np.percentile(cosv, 10))
    rel_p90 = float(np.percentile(relv, 90))

    print("\n=== SUMMARY ===")
    print(f"tensors: {len(rows)}")
    print(
        f"cosine : min {cosv.min():.4f}  p10 {cos_p10:.4f}  median {cos_median:.4f}  max {cosv.max():.4f}"
    )
    print(
        f"relL2  : min {relv.min():.4f}  median {rel_median:.4f}  p90 {rel_p90:.4f}  max {relv.max():.4f}"
    )

    results = []  # (label, passed, detail, [extra lines])

    if criteria == "backward":
        # --- (a) per-tensor cosine floor, by class ---
        cos_viol = [(k, c) for k, c, *_ in rows if c <= cos_floor(k)]
        results.append(
            (
                f"(a) cosine floor >{BACKWARD['cos_floor']} "
                f"(gamma >{BACKWARD['cos_floor_gamma']})",
                not cos_viol,
                f"{len(cos_viol)} tensor(s) at/below floor",
                [
                    f"{k:32s} cosine={c:.4f}"
                    for k, c in sorted(cos_viol, key=lambda t: t[1])[:10]
                ],
            )
        )

        # --- (b) relL2 envelope: median, and a per-tensor cap by class ---
        rel_viol = [(k, r) for k, c, r, *_ in rows if r >= rel_cap(k)]
        results.append(
            (
                f"(b) relL2 median <{BACKWARD['rel_median']}, per tensor "
                f"<{BACKWARD['rel_max']} (gamma <{BACKWARD['rel_max_gamma']})",
                rel_median < BACKWARD["rel_median"] and not rel_viol,
                f"median={rel_median:.4f}, {len(rel_viol)} tensor(s) at/above cap",
                [
                    f"{k:32s} relL2={r:.4f}"
                    for k, r in sorted(rel_viol, key=lambda t: -t[1])[:10]
                ],
            )
        )

        # --- (c) depth spike within each per-layer class, gamma excluded ---
        # The backward error falls smoothly from the first block to the last
        # (it compounds along the backward path). A fault in one site's wgrad
        # corrupts one tensor only, which shows as a spike against its
        # neighbours long before it reaches the absolute caps above. Gamma
        # classes are left out: their curve is ragged in healthy builds (2-5
        # layers above 2x on every batch measured).
        classes = {}
        for k, c, r, *_ in rows:
            m = LAYER_RE.match(k)
            if m and not is_gamma[k]:
                classes.setdefault(m.group(1), {})[int(m.group(2))] = r
        depth_viol = []
        for cls, layer_rel in sorted(classes.items()):
            layers = sorted(layer_rel)
            values = [layer_rel[layer] for layer in layers]
            for idx, layer in enumerate(layers):
                trend = max(local_trend(values, idx), DEPTH_TREND_FLOOR)
                if values[idx] > BACKWARD["depth_ratio"] * trend:
                    depth_viol.append(
                        (cls, layer, values[idx], trend, values[idx] / trend)
                    )
        results.append(
            (
                f"(c) depth spike >{BACKWARD['depth_ratio']}x neighbours "
                "(gamma excluded)",
                not depth_viol,
                f"{len(depth_viol)} violation(s)",
                [
                    f"{cls}_layer{layer:02d}: relL2={val:.4f} "
                    f"local_trend={trend:.4f} ratio={ratio:.2f}x"
                    for cls, layer, val, trend, ratio in depth_viol
                ],
            )
        )
    else:
        # Bulk statistics only: see the module docstring for why no per-tensor
        # floor or maximum can be gated on this comparison.
        results.append(
            (
                f"(a) cosine median >{REFERENCE['cos_median']}, "
                f"p10 >{REFERENCE['cos_p10']}",
                cos_median > REFERENCE["cos_median"] and cos_p10 > REFERENCE["cos_p10"],
                f"median={cos_median:.4f}, p10={cos_p10:.4f}",
                [],
            )
        )
        results.append(
            (
                f"(b) relL2 median <{REFERENCE['rel_median']}, "
                f"p90 <{REFERENCE['rel_p90']}",
                rel_median < REFERENCE["rel_median"] and rel_p90 < REFERENCE["rel_p90"],
                f"median={rel_median:.4f}, p90={rel_p90:.4f}",
                [],
            )
        )

    # --- (d) NaN/Inf sentinel ---
    nonfin_total = sum(nnx + nny for _, _, _, nnx, nny, _, _, _ in rows)
    results.append(
        (
            "(d) NaN/Inf sentinel",
            nonfin_total == 0,
            f"{nonfin_total} nonfinite element(s) total",
            [],
        )
    )

    # --- (e) non-triviality ---
    # Every criterion above is RELATIVE: it asks whether two dumps agree. None
    # of them can distinguish "these agree" from "there is nothing here to
    # disagree about". A tensor that is all-zero in BOTH dumps scores the best
    # possible result on every one of them: cosine_rel_l2 returns 1.0 for
    # cosine (the `nx == ny` branch, taken when both norms are 0) and 0.0 for
    # relL2 (the `ny > 0` guard falls through to `float(nx)` == 0.0), the depth
    # check sees 0 <= ratio*trend_floor, and zero is finite.
    #
    # That is exactly the failure this gate was written to replace. A scratch
    # overrun left every matmul bias gradient bit-exactly zero for months, and
    # the test guarding it passed by comparing 0 to 0
    # (docs/ai/dbias_scratch_overrun_silent_zero_bug.md). A dead tensor must
    # therefore be the gate's loudest result, not its quietest.
    empty_ref = [k for k, c, r, nnx, nny, sz, nx, ny in rows if ny == 0.0]
    empty_test = [k for k, c, r, nnx, nny, sz, nx, ny in rows if nx == 0.0 and ny > 0.0]
    extra = []
    if empty_ref:
        extra.append(
            "All-zero in the REFERENCE dump. The relative criteria score these"
            " as a perfect match against anything, so the gate above is blind"
            " to them. A gradient that is bit-exactly zero after a real step"
            " never got written:"
        )
        extra += empty_ref[:10]
    if empty_test:
        extra.append(
            "All-zero in the TEST dump while the reference is non-zero"
            " -- the test arm produced no gradient at all for:"
        )
        extra += empty_test[:10]
    results.append(
        (
            "(e) non-triviality",
            not empty_ref and not empty_test,
            f"{len(empty_ref)} all-zero reference tensor(s), "
            f"{len(empty_test)} all-zero test tensor(s)",
            extra,
        )
    )

    print(f"\n=== GATE CRITERIA ({criteria}) ===")
    for label, ok, detail, lines in results:
        print(f"{label}: {'PASS' if ok else 'FAIL'} ({detail})")
        for line in lines:
            print(f"      {line}")

    overall = all(ok for _, ok, _, _ in results)
    print(f"\nOVERALL GATE: {'PASS' if overall else 'FAIL'}")
    # One machine-readable verdict line (AGENTS.md, "Run output: LLM mode").
    print(
        f"result gate={gate} status={'pass' if overall else 'fail'} "
        f"tensors={len(rows)} cos_min={cosv.min():.4f} cos_p10={cos_p10:.4f} "
        f"cos_median={cos_median:.4f} rel_median={rel_median:.4f} "
        f"rel_p90={rel_p90:.4f} rel_max={relv.max():.4f}"
    )

    if csv:
        with open(csv, "w") as f:
            f.write("tensor,cosine,relL2,nonfinite_test,nonfinite_ref,size\n")
            for k, c, r, nnx, nny, sz, nx, ny in rows:
                f.write(f"{k},{c:.6f},{r:.6f},{nnx},{nny},{sz}\n")
        print("wrote", csv)

    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
