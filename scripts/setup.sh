#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS="$(uname -s)"
CI_MODE=0

for arg in "$@"; do
    case "$arg" in
        --ci) CI_MODE=1 ;;
        *)
            echo "error: Unknown option '$arg'. Usage: $0 [--ci]" >&2
            exit 1
            ;;
    esac
done

echo "=== swift-simd-distributions Environment Setup ==="

# 1. Configure repository git hooks (developer mode only)
if [ "$CI_MODE" -eq 0 ] && git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$REPO_ROOT" config core.hooksPath .githooks
    chmod +x "$REPO_ROOT/.githooks/pre-commit" "$REPO_ROOT/.githooks/pre-push"
    if [ -d "$REPO_ROOT/scripts" ]; then
        chmod +x "$REPO_ROOT/scripts/"*.sh
    fi
    echo "✓ Configured git core.hooksPath = .githooks"
fi

# 2. Install missing dependencies (GMP, MPFR, Boost, GSL, plus SwiftLint & Periphery on macOS)
install_macos() {
    if ! command -v brew >/dev/null 2>&1; then
        echo "error: Homebrew is required on macOS to install missing packages." >&2
        echo "Install Homebrew from https://brew.sh and re-run ./scripts/setup.sh" >&2
        exit 1
    fi

    local missing=()
    command -v pkg-config >/dev/null 2>&1 || missing+=("pkg-config")
    if ! (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gmp); then
        brew list --formula gmp >/dev/null 2>&1 || missing+=("gmp")
    fi
    if ! (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr); then
        brew list --formula mpfr >/dev/null 2>&1 || missing+=("mpfr")
    fi
    brew list --formula boost >/dev/null 2>&1 || missing+=("boost")
    if ! (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gsl); then
        brew list --formula gsl >/dev/null 2>&1 || missing+=("gsl")
    fi
    command -v swiftlint >/dev/null 2>&1 || missing+=("swiftlint")
    command -v periphery >/dev/null 2>&1 || missing+=("periphery")

    if [ "${#missing[@]}" -eq 0 ]; then
        echo "✓ All macOS dependencies already installed (pkg-config, gmp, mpfr, boost, gsl, swiftlint, periphery)"
    else
        echo "Installing missing Homebrew packages: ${missing[*]}"
        if [ "$CI_MODE" -eq 1 ]; then
            HOMEBREW_NO_AUTO_UPDATE=1 brew install "${missing[@]}"
        else
            brew install "${missing[@]}"
        fi
    fi
}

install_linux() {
    local sudo_cmd=""
    if [ "${EUID:-$(id -u)}" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
        sudo_cmd="sudo"
    fi

    local has_pkg=0
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr gmp gsl; then
        has_pkg=1
    fi
    local has_boost=0
    if [ -f /usr/include/boost/math/special_functions.hpp ] || [ -f /usr/local/include/boost/math/special_functions.hpp ]; then
        has_boost=1
    fi
    local has_cxx=0
    if command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1; then
        has_cxx=1
    fi

    if [ "$has_pkg" -eq 1 ] && [ "$has_boost" -eq 1 ] && [ "$has_cxx" -eq 1 ]; then
        echo "✓ System GMP, MPFR, Boost, GSL, and C++ toolchain already installed"
    else
        if command -v apt-get >/dev/null 2>&1; then
            echo "Installing pkg-config, g++, libgmp-dev, libmpfr-dev, libboost-dev, and libgsl-dev via apt-get..."
            $sudo_cmd apt-get update -y
            $sudo_cmd apt-get install -y --no-install-recommends \
                pkg-config g++ libgmp-dev libmpfr-dev libboost-dev libgsl-dev
        elif command -v dnf >/dev/null 2>&1; then
            echo "Installing pkgconf-pkg-config, gcc-c++, gmp-devel, mpfr-devel, boost-devel, and gsl-devel via dnf..."
            $sudo_cmd dnf install -y pkgconf-pkg-config gcc-c++ gmp-devel mpfr-devel boost-devel gsl-devel
        elif command -v yum >/dev/null 2>&1; then
            echo "Installing pkgconfig, gcc-c++, gmp-devel, mpfr-devel, boost-devel, and gsl-devel via yum..."
            $sudo_cmd yum install -y pkgconfig gcc-c++ gmp-devel mpfr-devel boost-devel gsl-devel
        else
            echo "error: Unsupported Linux package manager. Install pkg-config, g++, GMP, MPFR, Boost, and GSL dev packages manually." >&2
            exit 1
        fi
    fi

    if [ "$CI_MODE" -eq 0 ]; then
        if ! command -v swiftlint >/dev/null 2>&1; then
            echo "note: swiftlint not found (optional on Linux; pre-commit skips it when absent)"
        fi
        if ! command -v periphery >/dev/null 2>&1; then
            echo "note: periphery not found (optional on Linux; pre-commit skips it when absent)"
        fi
    fi
}

case "$OS" in
    Darwin) install_macos ;;
    Linux) install_linux ;;
    *)
        echo "error: Unsupported OS '$OS'. Install pkg-config, GMP, MPFR, Boost, and GSL manually." >&2
        exit 1
        ;;
esac

# 3. Verify toolchain & native library visibility
echo ""
echo "--- Verification Summary ---"
if command -v swift >/dev/null 2>&1; then
    echo "✓ Swift:      $(swift --version 2>&1 | head -n 1) ($(uname -m))"
else
    echo "✗ Swift:      not found on PATH" >&2
    exit 1
fi

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists mpfr gmp; then
    echo "✓ GMP:        $(pkg-config --modversion gmp)"
    echo "✓ MPFR:       $(pkg-config --modversion mpfr)"
else
    echo "✗ GMP/MPFR:   pkg-config could not locate mpfr/gmp" >&2
    exit 1
fi

boost_header=""
for inc_dir in /opt/homebrew/include /usr/local/include /usr/include; do
    if [ -f "$inc_dir/boost/math/special_functions.hpp" ]; then
        boost_header="$inc_dir/boost/math/special_functions.hpp"
        break
    fi
done
if [ -n "$boost_header" ]; then
    echo "✓ Boost:      $boost_header"
else
    echo "✗ Boost:      boost/math/special_functions.hpp not found" >&2
    exit 1
fi

if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists gsl; then
    echo "✓ GSL:        $(pkg-config --modversion gsl)"
else
    echo "✗ GSL:        pkg-config could not locate gsl" >&2
    exit 1
fi

if command -v RNG_test >/dev/null 2>&1; then
    echo "✓ PractRand:  $(command -v RNG_test)"
else
    echo "○ PractRand:  optional RNG_test not on PATH (DistQuality --stream can pipe into it if installed)"
fi

if command -v swiftlint >/dev/null 2>&1; then
    echo "✓ SwiftLint:  $(swiftlint version)"
elif [ "$OS" = "Darwin" ]; then
    echo "✗ SwiftLint:  not found on macOS" >&2
    exit 1
fi

if command -v periphery >/dev/null 2>&1; then
    echo "✓ Periphery:  $(periphery version)"
elif [ "$OS" = "Darwin" ]; then
    echo "✗ Periphery:  not found on macOS" >&2
    exit 1
fi

if [ "$CI_MODE" -eq 0 ]; then
    echo ""
    echo "Setup complete. Run './scripts/check-test.sh' or 'swift test -c release'."
fi
