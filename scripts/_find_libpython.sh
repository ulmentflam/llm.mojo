#!/usr/bin/env bash
# Print the path to libpython (for MOJO_PYTHON_LIBRARY) on stdout, or exit 1.
# Shared by run_train_gpt2.sh, run_profile_gpt2.sh and the Makefile.
#
# Usage: scripts/_find_libpython.sh [REPO_ROOT]
#
# Lookup order (first hit wins):
#   1. $MOJO_PYTHON_LIBRARY, if set and non-empty
#   2. REPO_ROOT/.pixi/envs/default/lib (fast, no subprocess); printed relative
#      to REPO_ROOT, since absolute iCloud paths contain spaces
#   3. $CONDA_PREFIX/lib (set by `pixi run` / `pixi shell`)
#   4. the default env's prefix from `pixi info --json` (covers pixi
#      `detached-environments`, where the env lives outside the repo)
# On failure, prints the directories it searched to stderr.
#
# LLMM_LIBPYTHON_SKIP_LOCAL=1 skips step 2 (testing hook for simulating a
# detached env).
set -u

ROOT="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

if [ -n "${MOJO_PYTHON_LIBRARY:-}" ]; then
	printf '%s\n' "$MOJO_PYTHON_LIBRARY"
	exit 0
fi

# Print the first libpython3* in directory $1, return 1 if none.
probe() {
	local lib
	for lib in "$1"/libpython3*.dylib "$1"/libpython3*.so; do
		if [ -f "$lib" ]; then
			printf '%s\n' "$lib"
			return 0
		fi
	done
	return 1
}

searched=""
if [ -z "${LLMM_LIBPYTHON_SKIP_LOCAL:-}" ]; then
	cd "$ROOT" || exit 1
	probe .pixi/envs/default/lib && exit 0
	searched="$ROOT/.pixi/envs/default/lib"
fi

if [ -n "${CONDA_PREFIX:-}" ]; then
	probe "$CONDA_PREFIX/lib" && exit 0
	searched="$searched, $CONDA_PREFIX/lib"
fi

if command -v pixi >/dev/null 2>&1; then
	# First "prefix" after the environment named "default" in the pretty JSON;
	# avoids requiring jq. Run from ROOT so pixi finds the project manifest.
	prefix="$(cd "$ROOT" 2>/dev/null && pixi info --json 2>/dev/null | awk '
		/"name": *"default"/ { seen = 1 }
		seen && /"prefix":/ {
			sub(/^[^:]*: *"/, ""); sub(/",? *$/, ""); print; exit
		}')"
	if [ -n "$prefix" ]; then
		probe "$prefix/lib" && exit 0
		searched="$searched, $prefix/lib"
	else
		searched="$searched, (pixi info --json: no default env prefix)"
	fi
else
	searched="$searched, (pixi not on PATH)"
fi

echo "error: libpython not found; looked in: ${searched#, }" >&2
echo "hint: run 'make install' from the repo root, or set MOJO_PYTHON_LIBRARY" >&2
exit 1
