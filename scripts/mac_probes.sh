#!/usr/bin/env bash
# One-command Apple-Silicon probe pack. Run on the Mac with
# `make mac-probes`; paste the whole block between the "BEGIN/END mac_probes" markers.
#
# Builds and runs each probe in tests/mac/ under a timeout, so a hang (the Metal
# counter pipeline spins on another simdgroup) is reported as status=hang instead of
# blocking the run. Output is LLM-mode key=value lines (see AGENTS.md).
#
# Environment (all optional):
#   PIXI                    pixi command, may carry flags (default: pixi; the Makefile
#                           passes "pixi -q")
#   MAC_PROBES_ONLY         space-separated probe names to run (default: all)
#   MAC_PROBES_BUILD_TIMEOUT / MAC_PROBES_RUN_TIMEOUT   seconds (default 900 / 60)
#   MAC_PROBES_ALLOW_NONMAC=1   run on a non-Darwin host (script-logic testing only)
#   MAC_PROBES_CROSS=1      Linux/any host: only cross-compile each probe with
#                           --target-accelerator $MAC_PROBES_CROSS_TARGET (default
#                           apple-m4-metal4) --emit asm; no run
#   MAC_PROBES_METAL4_TARGET  override the accelerator for the "@METAL4" probes
#                           (default: apple-<chip>-metal4 from the brand string)
#   MAC_PROBES_RUN_PREFIX   command prefix for running each probe binary, e.g. a lock
#                           wrapper on a shared machine (default: none)
#   MAC_PROBES_LOGDIR       keep full logs here (default: a fresh temp dir)
#
# NOTE: plain `metal:4` is NOT a Metal 4 deployment target (release/acquire atomics are
# rejected there); the Metal 4 targets are apple-mN-metal4 (mojo build
# --print-supported-accelerators).
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 2
PIXI=${PIXI:-pixi}
# The Makefile hands us PIXI="pixi -q": split it into words once, so every call runs
# `pixi -q ...` and not a program literally named "pixi -q".
read -ra PIXI_CMD <<<"$PIXI"
BUILD_TIMEOUT=${MAC_PROBES_BUILD_TIMEOUT:-900}
RUN_TIMEOUT=${MAC_PROBES_RUN_TIMEOUT:-60}
RUN_PREFIX=${MAC_PROBES_RUN_PREFIX:-}   # e.g. a lock wrapper on shared machines
CROSS=${MAC_PROBES_CROSS:-0}
CROSS_TARGET=${MAC_PROBES_CROSS_TARGET:-apple-m4-metal4}
LOGDIR=${MAC_PROBES_LOGDIR:-$(mktemp -d -t mac-probes-XXXXXX)}
mkdir -p "$LOGDIR"
export LLMM_LOG=llm

# name | source | extra mojo build flags
# @XFAIL in the flags: failure is the documented outcome on Apple (relaxed atomics are
# wrong on all lanes there); it is reported as status=xfail and does not fail the pack.
# An unexpected pass is reported as status=xpass, also without failing.
PROBES=(
  "pa_mma_apple|tests/mac/pa_mma_apple.mojo|-I ."
  "pc_reduce|tests/mac/pc_reduce.mojo|"
  "pd_tileio|tests/mac/pd_tileio.mojo|"
  "pd_tileio_masked|tests/mac/pd_tileio.mojo|-D MASKED=1"
  "pb_pipe_own_relaxed|tests/mac/pb_pipe_own.mojo|@XFAIL"
  "pb_pipe_own_acqrel|tests/mac/pb_pipe_own.mojo|-D ACQREL=1 @METAL4"
)
# Extra entries (hal tests, kernel checks) use the form:
#   "t:<name>|<tests/test_hal_x.mojo>|<flags>" builds with -I . and runs as a test file.
EXTRA_PROBES=(
  "t:test_hal_mma|tests/test_hal_mma.mojo|-I tests"
  "t:test_hal_gemm|tests/test_hal_gemm.mojo|-I tests"
  "t:test_hal_tile_io|tests/test_hal_tile_io.mojo|-I tests"
  "t:test_hal_reduce|tests/test_hal_reduce.mojo|-I tests"
  "t:test_hal_pipeline|tests/test_hal_pipeline.mojo|-I tests @METAL4"
  "t:test_hal_launch|tests/test_hal_launch.mojo|-I tests"
  "t:test_attention_flash|tests/test_attention_flash.mojo|-I tests @METAL4"
  "t:test_attention_gemm|tests/test_attention_gemm.mojo|-I tests"
  "t:test_attention_gemm_hal|tests/test_attention_gemm.mojo|-I tests -D LLMM_HAL_ATTN_GEMM=1"
)

# CROSS mode also builds every hal kernel for real through tests/mac/hal_xc.mojo (a
# host program that instantiates each kernel via ctx.compile_function, so cross builds of
# it contain GPU code), once for the Metal 4 target and once for sm_120a.
if [ "$CROSS" = 1 ]; then
  EXTRA_PROBES+=("t:hal_xc|tests/mac/hal_xc.mojo|-I tests")
fi

# ---- helpers --------------------------------------------------------------

kill_tree() { # kill_tree <pid> <signal>
  local p c
  p=$1
  for c in $(pgrep -P "$p" 2>/dev/null); do kill_tree "$c" "$2"; done
  kill "-$2" "$p" 2>/dev/null
}

# run_timed <secs> <outfile> <cmd...>: portable timeout (macOS has no `timeout`).
# Returns the command's rc, or 124 if it was killed for exceeding <secs>.
run_timed() {
  local secs=$1 out=$2 pid waited=0 timed_out=0
  shift 2
  "$@" >"$out" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$waited" -ge "$((secs * 2))" ]; then
      timed_out=1
      kill_tree "$pid" TERM
      sleep 2
      kill_tree "$pid" KILL
      break
    fi
    sleep 0.5
    waited=$((waited + 1))
  done
  wait "$pid" 2>/dev/null
  local rc=$?
  [ "$timed_out" = 1 ] && return 124
  return "$rc"
}

oneline() { tr '\n\r' '  ' | sed -e 's/  */ /g' -e 's/^ //' -e 's/ $//' | cut -c1-300; }

passed=0
failed=0
hung=0
xfail=0
FAIL_LOGS=()

record() { # record <name> <status> <detail> <logfile>
  echo "probe=$1 status=$2 detail=$3"
  case "$2" in
    pass) passed=$((passed + 1)) ;;
    xfail | xpass) xfail=$((xfail + 1)) ;;
    hang) hung=$((hung + 1)); FAIL_LOGS+=("$1|$4") ;;
    *) failed=$((failed + 1)); FAIL_LOGS+=("$1|$4") ;;
  esac
}

run_probe() { # run_probe <name> <src> <flags>
  local name=$1 src=$2 flags=$3 bin="$LOGDIR/$1.bin" blog="$LOGDIR/$1.build.log" rlog="$LOGDIR/$1.run.log"
  local kind=probe xf=0
  if [[ "$flags" == *@XFAIL* ]]; then
    xf=1
    flags=${flags//@XFAIL/}
  fi
  case "$name" in t:*) kind='test'; name=${name#t:}; bin="$LOGDIR/$name.bin"; blog="$LOGDIR/$name.build.log"; rlog="$LOGDIR/$name.run.log" ;; esac
  if [[ "$flags" == *@METAL4* ]]; then
    flags=${flags//@METAL4/--target-accelerator $METAL4_TARGET}
  fi
  local inc=""
  [ "$kind" = test ] && inc="-I ."
  [ "$CROSS" = 1 ] && flags=${flags//--target-accelerator $METAL4_TARGET/}
  if [ ! -f "$src" ]; then
    record "$name" fail "missing_source=$src" /dev/null
    return
  fi
  if [ "$CROSS" = 1 ]; then
    # shellcheck disable=SC2086
    if run_timed "$BUILD_TIMEOUT" "$blog" "${PIXI_CMD[@]}" run -q mojo build --target-accelerator $CROSS_TARGET --emit asm $inc $flags -o "$LOGDIR/$name.s" "$src"; then
      record "$name" pass "cross_compile_only=$CROSS_TARGET (not run)" "$blog"
    else
      record "$name" fail "cross_compile_failed: $(tail -n 3 "$blog" | oneline)" "$blog"
    fi
    return
  fi
  # shellcheck disable=SC2086
  run_timed "$BUILD_TIMEOUT" "$blog" "${PIXI_CMD[@]}" run -q mojo build $inc $flags -o "$bin" "$src"
  local brc=$? note=""
  if [ "$brc" -ne 0 ] && [[ "$flags" == *--target-accelerator* ]]; then
    # The explicit Metal 4 target may not be accepted for a host executable build:
    # retry with the default target and say so.
    cp "$blog" "$blog.first_try"
    # shellcheck disable=SC2086
    run_timed "$BUILD_TIMEOUT" "$blog" "${PIXI_CMD[@]}" run -q mojo build $inc ${flags/--target-accelerator $METAL4_TARGET/} -o "$bin" "$src"
    brc=$?
    note="[retried_without_target_flag] "
    if [ "$brc" -ne 0 ]; then
      # Both attempts failed. The retry drops the target the probe needs, so its error
      # (e.g. "release ordering only with a Metal 4 deployment target") is a symptom of
      # the retry, not the cause: report the first attempt and keep the retry's log aside.
      mv "$blog" "$blog.retry"
      mv "$blog.first_try" "$blog"
      note="[first_try_error; retry_without_target_also_failed, see $(basename "$blog").retry] "
    fi
  fi
  if [ "$brc" -ne 0 ] || [ ! -x "$bin" ]; then
    local why=build_failed
    [ "$brc" = 124 ] && why=build_timeout
    record "$name" fail "$note$why rc=$brc: $(grep -iE 'error' "$blog" | head -n 2 | oneline)" "$blog"
    return
  fi
  # shellcheck disable=SC2086
  run_timed "$RUN_TIMEOUT" "$rlog" $RUN_PREFIX "$bin"
  local rrc=$?
  local line
  line=$(grep -m1 '^probe=' "$rlog")
  if [ "$rrc" = 124 ]; then
    record "$name" hang "no result within ${RUN_TIMEOUT}s (killed)" "$rlog"
  elif [ "$kind" = test ]; then
    if [ "$rrc" = 0 ]; then
      record "$name" pass "$(grep -iE 'passed|summary|result' "$rlog" | tail -n 1 | oneline)" "$rlog"
    else
      record "$name" fail "rc=$rrc $(tail -n 3 "$rlog" | oneline)" "$rlog"
    fi
  elif [ -n "$line" ]; then
    # The probe printed its own verdict: re-emit it, counting by its status.
    local st detail
    st=$(echo "$line" | sed -n 's/.*status=\([a-z]*\).*/\1/p')
    detail=$(echo "$line" | sed -n 's/.*detail=//p')
    [ "$rrc" -ne 0 ] && st=fail && detail="rc=$rrc $detail"
    if [ "$xf" = 1 ]; then
      case "${st:-fail}" in
        fail) st=xfail; detail="expected_on_apple(informational) $detail" ;;
        pass) st=xpass; detail="unexpected_pass(informational) $detail" ;;
      esac
    fi
    record "$name" "${st:-fail}" "$note$detail" "$rlog"
  else
    record "$name" fail "no_probe_line rc=$rrc: $(tail -n 3 "$rlog" | oneline)" "$rlog"
  fi
}

# ---- header ---------------------------------------------------------------

os=$(uname -s)
if [ "$os" != Darwin ] && [ "${MAC_PROBES_ALLOW_NONMAC:-0}" != 1 ] && [ "$CROSS" != 1 ]; then
  echo "mac_probes result=fail passed=0 failed=0 xfail=0 hung=0 detail=not_macos(uname=$os); this pack must run on the Apple-Silicon Mac"
  exit 2
fi

echo "=== BEGIN mac_probes ==="
if [ "$os" = Darwin ]; then
  macos=$(sw_vers -productVersion 2>/dev/null)
  chip=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
  arch=$(uname -m)
  major=${macos%%.*}
  if [ "${major:-0}" -ge 26 ] 2>/dev/null && [ "$arch" = arm64 ]; then
    metal4=likely_yes_macos26_apple_silicon
  else
    metal4=no_macos_${macos:-unknown}_${arch}
  fi
  metal_cc=$(xcrun -sdk macosx --find metal 2>/dev/null || echo none)
  gpu=$(system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset Model|Metal Support|Total Number of Cores' | sed 's/^ *//' | oneline)
else
  macos=n/a; chip=n/a; arch=$(uname -m); metal4=n/a; metal_cc=n/a; gpu=n/a
fi
chipgen=$(echo "$chip" | sed -n 's/^Apple M\([0-9][0-9]*\).*/\1/p')
METAL4_TARGET=${MAC_PROBES_METAL4_TARGET:-apple-m${chipgen:-4}-metal4}
echo "host os=$os macos=$macos arch=$arch chip=\"$chip\" metal4=$metal4 metal_compiler=$metal_cc metal4_target=$METAL4_TARGET"
echo "host gpu=\"$gpu\""
echo "repo commit=$(git rev-parse --short HEAD 2>/dev/null) branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) dirty=$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
echo "toolchain pixi=\"$("${PIXI_CMD[@]}" --version 2>&1 | head -n 1)\" mojo=\"$("${PIXI_CMD[@]}" run -q mojo --version 2>&1 | tail -n 1)\" max=\"$("${PIXI_CMD[@]}" list -q max 2>/dev/null | grep -E '^max ' | head -n 1 | awk '{print $2}')\""
echo "settings build_timeout=${BUILD_TIMEOUT}s run_timeout=${RUN_TIMEOUT}s cross_only=$CROSS logdir=$LOGDIR"

# ---- run ------------------------------------------------------------------

only=" ${MAC_PROBES_ONLY:-} "
for entry in "${PROBES[@]}" ${EXTRA_PROBES[@]+"${EXTRA_PROBES[@]}"}; do
  IFS='|' read -r name src flags <<<"$entry"
  base=${name#t:}
  if [ -n "${MAC_PROBES_ONLY:-}" ] && [[ "$only" != *" $base "* ]]; then continue; fi
  run_probe "$name" "$src" "$flags"
done

if [ "$CROSS" = 1 ]; then
  CROSS_TARGET=sm_120a
  run_probe "t:hal_xc_sm120a" "tests/mac/hal_xc.mojo" "-I tests"
fi

# ---- summary --------------------------------------------------------------

if [ "$failed" -eq 0 ] && [ "$hung" -eq 0 ] && [ "$passed" -gt 0 ]; then result=pass; else result=fail; fi
for fl in ${FAIL_LOGS[@]+"${FAIL_LOGS[@]}"}; do
  n=${fl%%|*}; f=${fl#*|}
  echo "--- log tail: $n ($f) ---"
  tail -n 15 "$f" 2>/dev/null
done
echo "mac_probes result=$result passed=$passed failed=$failed xfail=$xfail hung=$hung"
echo "=== END mac_probes ==="
[ "$result" = pass ]
