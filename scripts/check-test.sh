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
STAT_AUDIT_SCRATCH_ARGS=()
DIST_QUALITY_SCRATCH_ARGS=()
DIST_BENCH_SCRATCH_ARGS=()
INDEX_STORE="$REPO_ROOT/.build/out"
if [ -n "$SCRATCH_BASE" ]; then
    ROOT_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/root")
    STAT_AUDIT_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/stat-audit")
    DIST_QUALITY_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/dist-quality")
    DIST_BENCH_SCRATCH_ARGS=(--scratch-path "$SCRATCH_BASE/dist-bench")
    INDEX_STORE="$SCRATCH_BASE/root/out"
fi

echo "Running SwiftSIMDDistributionsTests (release)..."
swift build ${ROOT_SCRATCH_ARGS[@]+"${ROOT_SCRATCH_ARGS[@]}"} \
    -c release --build-tests -Xswiftc -warnings-as-errors -Xswiftc -index-store-path -Xswiftc "$INDEX_STORE"
swift test ${ROOT_SCRATCH_ARGS[@]+"${ROOT_SCRATCH_ARGS[@]}"} -c release --skip-build

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr gmp; then
    STAT_AUDIT_TOOL="$REPO_ROOT/Tools/StatAudit"
    swift build ${STAT_AUDIT_SCRATCH_ARGS[@]+"${STAT_AUDIT_SCRATCH_ARGS[@]}"} \
        -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$STAT_AUDIT_TOOL"
    echo "Running Tools/StatAudit unit test suite (CBoostMPFRBridge, samplers, fault injection, emitter)..."
    swift test ${STAT_AUDIT_SCRATCH_ARGS[@]+"${STAT_AUDIT_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$STAT_AUDIT_TOOL"
    if [ -n "${CI:-}" ]; then
        echo "Running Boost.Math + MPFR exhaustive certification across all SpecialFunctionIDs..."
        swift run ${STAT_AUDIT_SCRATCH_ARGS[@]+"${STAT_AUDIT_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$STAT_AUDIT_TOOL" StatAudit --exhaustive
    else
        echo "Running Boost.Math + MPFR quick certification across all SpecialFunctionIDs..."
        swift run ${STAT_AUDIT_SCRATCH_ARGS[@]+"${STAT_AUDIT_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$STAT_AUDIT_TOOL" StatAudit --quick
    fi
else
    echo "error: GMP/MPFR via pkg-config is required (run ./scripts/setup.sh)" >&2
    exit 1
fi

DIST_QUALITY_TOOL="$REPO_ROOT/Tools/DistQuality"
swift build ${DIST_QUALITY_SCRATCH_ARGS[@]+"${DIST_QUALITY_SCRATCH_ARGS[@]}"} \
    -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$DIST_QUALITY_TOOL"
echo "Running Tools/DistQuality unit test suite (StatQualityMetrics, fault injection, stream emitter)..."
swift test ${DIST_QUALITY_SCRATCH_ARGS[@]+"${DIST_QUALITY_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_QUALITY_TOOL"
if [ -n "${CI:-}" ]; then
    echo "Running deep LLN statistical quality certification (exhaustive)..."
    swift run ${DIST_QUALITY_SCRATCH_ARGS[@]+"${DIST_QUALITY_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_QUALITY_TOOL" DistQuality --exhaustive
else
    echo "Running deep LLN statistical quality certification (quick)..."
    swift run ${DIST_QUALITY_SCRATCH_ARGS[@]+"${DIST_QUALITY_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_QUALITY_TOOL" DistQuality --quick
fi

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gsl; then
    DIST_BENCH_TOOL="$REPO_ROOT/Tools/DistBench"
    swift build ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} \
        -c release --build-tests -Xswiftc -warnings-as-errors --package-path "$DIST_BENCH_TOOL"
    echo "Running Tools/DistBench unit test suite (catalog coverage, GSL/Boost parity, fault injection)..."
    swift test ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_BENCH_TOOL"
    if [ -n "${CI:-}" ]; then
        echo "Running head-to-head throughput & parity benchmark (coherent + divergent)..."
        swift run ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_BENCH_TOOL" DistBench
        swift run ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_BENCH_TOOL" DistBench --divergent
    else
        echo "Running head-to-head throughput & parity benchmark (quick)..."
        swift run ${DIST_BENCH_SCRATCH_ARGS[@]+"${DIST_BENCH_SCRATCH_ARGS[@]}"} -c release --skip-build --package-path "$DIST_BENCH_TOOL" DistBench --quick
    fi
else
    echo "error: GSL via pkg-config is required (run ./scripts/setup.sh)" >&2
    exit 1
fi

echo "✓ All test suites passed."
