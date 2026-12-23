#!/usr/bin/env bash
# Run train_gpt2 with libpython wired for DataLoader's Python interop.
# Use this instead of ./build/train_gpt2 directly — especially on iCloud paths
# with spaces, where an unset MOJO_PYTHON_LIBRARY breaks auto-discovery.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -z "${MOJO_PYTHON_LIBRARY:-}" ]; then
	# Prints its own error and exits 1 if nothing is found (set -e aborts).
	MOJO_PYTHON_LIBRARY="$("$ROOT/scripts/_find_libpython.sh" "$ROOT")"
	export MOJO_PYTHON_LIBRARY
fi

if [ ! -x "$ROOT/build/train_gpt2" ]; then
	echo "error: $ROOT/build/train_gpt2 not found (run: make build)" >&2
	exit 1
fi

# TODO: Race condition fix: Enable device-sync-mode
# export MODULAR_DEBUG="${MODULAR_DEBUG:-device-sync-mode}"

exec "$ROOT/build/train_gpt2" "$@"
