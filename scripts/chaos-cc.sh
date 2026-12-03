#!/usr/bin/env bash
set -euo pipefail

# chaos-cc.sh — Host-tuned optimizing compiler driver for chaOS Ring-0 appliances.
#
# Sets optimal LLVM / rustc codegen flags for direct-boot PVH ELF (`x86_64-unknown-none`)
# or UEFI (`x86_64-unknown-uefi`) builds:
#   - On stable `x86_64-unknown-none`: enables scalar hardware ISA features (BMI1/2, POPCNT,
#     LZCNT, MOVBE, ADX, ERMSB) + 32-byte I-cache function alignment without violating
#     the soft-float target ABI. Hardware PCLMULQDQ CRC32 runs automatically via runtime CPUID.
#   - On `--simd-std` (requires nightly + `rust-src`): compiles `core` + `alloc` with full
#     hard-float SSE2/AVX2/AVX-512 auto-vectorization using `targets/x86_64-chaos-pvh.json`.
#
# Usage:
#   ./scripts/chaos-cc.sh [--mode pvh|uefi] [--cpu portable|v2|v3|v4|native|<rustc-cpu>] \
#       [--simd-std] [--linker-script <path/to/pvh.ld>] [--manifest-path <Cargo.toml>] \
#       -- <cargo-build-args...>

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="pvh"
CPU_PROFILE="portable"
SIMD_STD=0
LINKER_SCRIPT=""
MANIFEST_PATH=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --cpu) CPU_PROFILE="$2"; shift 2 ;;
        --simd-std) SIMD_STD=1; shift ;;
        --linker-script) LINKER_SCRIPT="$2"; shift 2 ;;
        --manifest-path) MANIFEST_PATH="$2"; shift 2 ;;
        --) shift; break ;;
        -h|--help)
            sed -n '3,19p' "$0"
            exit 0
            ;;
        *)
            echo "chaos-cc: unknown option '$1' (pass cargo args after '--')" >&2
            exit 2
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "chaos-cc: missing cargo build arguments after '--'" >&2
    exit 2
fi

META_ARGS=(--format-version 1)
if [[ -n "$MANIFEST_PATH" ]]; then
    META_ARGS+=(--manifest-path "$MANIFEST_PATH")
fi

CARGO_PREFIX=(cargo)
EXTRA_CARGO_ARGS=()

if [[ "$MODE" == "pvh" ]]; then
    if [[ "$SIMD_STD" -eq 1 ]]; then
        TARGET="${ROOT_DIR}/targets/x86_64-chaos-pvh.json"
        CARGO_PREFIX=(cargo +nightly)
        EXTRA_CARGO_ARGS=(-Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem)
    else
        TARGET="x86_64-unknown-none"
    fi
    if [[ -z "$LINKER_SCRIPT" ]]; then
        LINKER_SCRIPT="$(cargo metadata "${META_ARGS[@]}" | python3 -c 'import sys,json,os; pkgs=json.load(sys.stdin)["packages"]; p=[x["manifest_path"] for x in pkgs if x["name"]=="chaos"][0]; print(os.path.join(os.path.dirname(p),"pvh.ld"))')"
    fi
    BASE_FLAGS="-C link-arg=-T${LINKER_SCRIPT} -C relocation-model=static"
elif [[ "$MODE" == "uefi" ]]; then
    TARGET="x86_64-unknown-uefi"
    BASE_FLAGS=""
else
    echo "chaos-cc: invalid --mode '$MODE' (expected pvh or uefi)" >&2
    exit 2
fi

if [[ "$MODE" == "pvh" && "$SIMD_STD" -eq 0 ]]; then
    # Stable x86_64-unknown-none uses soft-float ABI; enable only integer/memory ISA extensions.
    case "$CPU_PROFILE" in
        portable) CPU_FLAGS="" ;;
        v2)       CPU_FLAGS="-C target-feature=+popcnt,+cmpxchg16b" ;;
        v3)       CPU_FLAGS="-C target-feature=+popcnt,+cmpxchg16b,+bmi1,+bmi2,+lzcnt,+movbe" ;;
        v4)       CPU_FLAGS="-C target-feature=+popcnt,+cmpxchg16b,+bmi1,+bmi2,+lzcnt,+movbe,+adx" ;;
        native)   CPU_FLAGS="-C target-feature=+popcnt,+cmpxchg16b,+bmi1,+bmi2,+lzcnt,+movbe,+adx" ;;
        *)        CPU_FLAGS="-C target-feature=${CPU_PROFILE}" ;;
    esac
else
    # Full SIMD / vectorization enabled (UEFI or hard-float x86_64-chaos-pvh.json).
    case "$CPU_PROFILE" in
        portable) CPU_FLAGS="" ;;
        v2)       CPU_FLAGS="-C target-cpu=x86-64-v2 -C target-feature=+pclmulqdq" ;;
        v3)       CPU_FLAGS="-C target-cpu=x86-64-v3 -C target-feature=+pclmulqdq" ;;
        v4)       CPU_FLAGS="-C target-cpu=x86-64-v4 -C target-feature=+pclmulqdq,+sha" ;;
        native)   CPU_FLAGS="-C target-cpu=native" ;;
        *)        CPU_FLAGS="-C target-cpu=${CPU_PROFILE}" ;;
    esac
fi

# Align hot functions to 32-byte I-cache boundaries.
OPT_FLAGS="-C llvm-args=-align-all-functions=5"
FINAL_RUSTFLAGS="${BASE_FLAGS} ${CPU_FLAGS} ${OPT_FLAGS} ${RUSTFLAGS:-}"

CARGO_ARGS=(build --release --target "$TARGET")
if [[ -n "$MANIFEST_PATH" ]]; then
    CARGO_ARGS+=(--manifest-path "$MANIFEST_PATH")
fi

echo "[chaos-cc] mode=${MODE} target=${TARGET} cpu=${CPU_PROFILE} simd_std=${SIMD_STD}"
RUSTC_WRAPPER="" RUSTFLAGS="$FINAL_RUSTFLAGS" exec "${CARGO_PREFIX[@]}" "${CARGO_ARGS[@]}" "${EXTRA_CARGO_ARGS[@]}" "$@"
