#!/usr/bin/env bash
# Run build/profile_gpt2 with libpython wired up, mirroring run_train_gpt2.sh.
# train_gpt2 links Python interop (DataLoader's glob), so the profile harness —
# which imports GPT2 from it — needs MOJO_PYTHON_LIBRARY resolved the same way,
# especially on iCloud paths with spaces where auto-discovery breaks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -z "${MOJO_PYTHON_LIBRARY:-}" ]; then
	# Prints its own error and exits 1 if nothing is found (set -e aborts).
	MOJO_PYTHON_LIBRARY="$("$ROOT/scripts/_find_libpython.sh" "$ROOT")"
	export MOJO_PYTHON_LIBRARY
fi

# Default to the standard profiling binary; profile-threads-cpu overrides this
# with the -D LLMM_TRACE build via PROFILE_EXE.
PROFILE_EXE="${PROFILE_EXE:-$ROOT/build/profile_gpt2}"

if [ ! -x "$PROFILE_EXE" ]; then
	echo "error: $PROFILE_EXE not found (run: make build-profile)" >&2
	exit 1
fi

exec "$PROFILE_EXE" "$@"
