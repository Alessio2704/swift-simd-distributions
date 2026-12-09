#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH_BASE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --scratch-path)
            if [ "$#" -lt 2 ]; then
                echo "error: --scratch-path requires a directory argument" >&2
                exit 1
            fi
            SCRATCH_BASE="$2"
            shift 2
            ;;
        *)
            echo "error: Unknown option '$1'. Usage: $0 [--scratch-path <dir>]" >&2
            exit 1
            ;;
    esac
done

cd "$REPO_ROOT"

ROOT_SCRATCH_ARGS=()
INDEX_STORE="$REPO_ROOT/.build/out"
if [ -n "$SCRATCH_BASE" ]; then
    ROOT_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/root")
    INDEX_STORE="$SCRATCH_BASE/root/out"
fi

echo "Running SwiftSIMDDistributionsTests (release)..."
swift build ${ROOT_SCRATCH_ARGS[@]+"${ROOT_SCRATCH_ARGS[@]}"} \
    -c release --build-tests -Xswiftc -warnings-as-errors -Xswiftc -index-store-path -Xswiftc "$INDEX_STORE"
swift test ${ROOT_SCRATCH_ARGS[@]+"${ROOT_SCRATCH_ARGS[@]}"} -c release --skip-build

echo "✓ All test suites passed."
