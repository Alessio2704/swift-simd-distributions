#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS="$(uname -s)"
FIX_FORMAT=0
STAGE_FORMATTED=0
SCRATCH_BASE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --fix) FIX_FORMAT=1; shift ;;
        --stage-formatted) STAGE_FORMATTED=1; shift ;;
        --scratch-path)
            if [ "$#" -lt 2 ]; then
                echo "error: --scratch-path requires a directory argument" >&2
                exit 1
            fi
            SCRATCH_BASE="$2"
            shift 2
            ;;
        *)
            echo "error: Unknown option '$1'. Usage: $0 [--fix] [--stage-formatted] [--scratch-path <dir>]" >&2
            exit 1
            ;;
    esac
done

cd "$REPO_ROOT"

FORMAT_PATHS=(
    "Sources"
    "Tests"
    "Tools/StatAudit/Sources/StatAuditCore"
    "Tools/StatAudit/Sources/StatAudit"
    "Tools/StatAudit/Tests"
    "Tools/DistQuality/Sources/DistQualityCore"
    "Tools/DistQuality/Sources/DistQuality"
    "Tools/DistQuality/Tests"
    "Tools/DistBench/Sources/DistBenchCore"
    "Tools/DistBench/Sources/DistBench"
    "Tools/DistBench/Tests"
)

echo "Running build & static verification checks..."

if [ "$FIX_FORMAT" -eq 1 ]; then
    swift format --in-place --recursive "${FORMAT_PATHS[@]}"
fi
swift format lint --strict --recursive "${FORMAT_PATHS[@]}"

if command -v swiftlint >/dev/null 2>&1; then
    swiftlint lint --strict
elif [ "$OS" = "Darwin" ]; then
    echo "error: swiftlint is required on macOS" >&2
    exit 1
fi

if [ "$STAGE_FORMATTED" -eq 1 ]; then
    git add -u
fi

ROOT_SCRATCH_ARGS=()
INDEX_STORE="$REPO_ROOT/.build/out"
if [ -n "$SCRATCH_BASE" ]; then
    ROOT_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/root")
    INDEX_STORE="$SCRATCH_BASE/root/out"
fi

swift build ${ROOT_SCRATCH_ARGS[@]+"${ROOT_SCRATCH_ARGS[@]}"} \
    -c release --build-tests -Xswiftc -warnings-as-errors -Xswiftc -index-store-path -Xswiftc "$INDEX_STORE"

if command -v periphery >/dev/null 2>&1; then
    echo "Running Periphery unused code analysis (SwiftSIMDDistributions)..."
    periphery scan --index-store-path "$INDEX_STORE" --skip-build
elif [ "$OS" = "Darwin" ]; then
    echo "error: periphery is required on macOS" >&2
    exit 1
fi

STAT_AUDIT_SCRATCH_ARGS=()
DIST_QUALITY_SCRATCH_ARGS=()
DIST_BENCH_SCRATCH_ARGS=()
if [ -n "$SCRATCH_BASE" ]; then
    STAT_AUDIT_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/stat-audit")
    DIST_QUALITY_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/dist-quality")
    DIST_BENCH_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/dist-bench")
fi

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr gmp; then
    echo "Compile-checking Tools/StatAudit..."
    swift build ${STAT_AUDIT_SCRATCH_ARGS[@]+"${STAT_AUDIT_SCRATCH_ARGS[@]}"} \
        -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$REPO_ROOT/Tools/StatAudit"
else
    echo "error: GMP/MPFR via pkg-config is required (run ./scripts/setup.sh)" >&2
    exit 1
fi

echo "Compile-checking Tools/DistQuality..."
swift build ${DIST_QUALITY_SCRATCH_ARGS[@]+"${DIST_QUALITY_SCRATCH_ARGS[@]}"} \
    -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$REPO_ROOT/Tools/DistQuality"

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gsl; then
    echo "Compile-checking Tools/DistBench..."
    swift build ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} \
        -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$REPO_ROOT/Tools/DistBench"
else
    echo "error: GSL via pkg-config is required (run ./scripts/setup.sh)" >&2
    exit 1
fi

echo "✓ Build & static verification checks passed."
