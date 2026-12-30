#!/usr/bin/env bash
set -euo pipefail

# Live QEMU `virt` AArch64 Milestone 1 selftest gate (`aarch64-unknown-none`).
# Proves:
#   Case 1 (nominal): EL2->EL1 drop, CPACR_EL1 FP/NEON, 4-level identity MMU,
#                     PL011 UART, VBAR_EL1, FDT parsing, linked_list_allocator heap,
#                     CNTVCT_EL0/CNTFRQ_EL0 monotonic clock, GICv3 timer WFI wakeup,
#                     PSCI CPU_ON secondary core wakeup + CPU_OFF, chaos-dma NEON +
#                     dc cvac/civac cache sync, chaos-crc32 ARMv8 FEAT_CRC32 + FEAT_PMULL
#                     IEEE 802.3 + 64-bit fused MPEG-2, GPEX PCIe ECAM + BAR assignment, virtio-rng-pci,
#                     virtio-net-pci + smoltcp IPv6/UDP (PING <-> PONG), PSCI SYSTEM_OFF.
#   Case 2 (fault):   `-append "fault=da"` unmapped VA 0x40_4000_0000 -> VBAR_EL1
#                     Data Abort (ESR_EL1 EC=0x25, FAR_EL1) + clean PSCI SYSTEM_OFF.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"
WORK_DIR="$(mktemp -d /tmp/chaos-aarch64-selftest.XXXXXX)"
QEMU_PID=""
CLIENT_PID=""

cleanup() {
    local rc=$?
    if [[ -n "$CLIENT_PID" ]] && kill -0 "$CLIENT_PID" 2>/dev/null; then
        kill "$CLIENT_PID" 2>/dev/null || true
        wait "$CLIENT_PID" 2>/dev/null || true
    fi
    if [[ -n "$QEMU_PID" ]] && kill -0 "$QEMU_PID" 2>/dev/null; then
        kill "$QEMU_PID" 2>/dev/null || true
        wait "$QEMU_PID" 2>/dev/null || true
    fi
    if [[ "$rc" -ne 0 ]]; then
        for log in "$WORK_DIR"/serial-*.log; do
            if [[ -f "$log" ]]; then
                echo "--- $(basename "$log") (on error) ---" >&2
                cat "$log" >&2
            fi
        done
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

FEATURES="serial,fdt,alloc,time,rng,idt,smp,pci,dma,ipv6,udp"
LINKER_SCRIPT="${ROOT_DIR}/crates/chaos/aarch64-virt.ld"

echo "[1/4] Building chaOS aarch64_selftest (aarch64-unknown-none guest + host IPv6/UDP peer)..."
RUSTC_WRAPPER="" RUSTFLAGS="-C link-arg=-T${LINKER_SCRIPT} -C relocation-model=static" \
    cargo build \
        --release \
        --manifest-path "$ROOT_DIR/Cargo.toml" \
        -p chaos \
        --example aarch64_selftest \
        --target aarch64-unknown-none \
        --no-default-features \
        --features "$FEATURES"

cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example aarch64_selftest \
    --no-default-features \
    --features "$FEATURES"

ELF_BIN="$TARGET_DIR/aarch64-unknown-none/release/examples/aarch64_selftest"
IMG_BIN="$WORK_DIR/aarch64_selftest.bin"
HOST_PEER="$TARGET_DIR/debug/examples/aarch64_selftest"

llvm-objcopy -O binary "$ELF_BIN" "$IMG_BIN"
ls -lh "$ELF_BIN" "$IMG_BIN"

echo "[2/4] Case 1 (nominal): QEMU virt EL2->EL1 + MMU + PCIe VirtIO + IPv6/UDP + PSCI SYSTEM_OFF..."
SERIAL_NOMINAL="$WORK_DIR/serial-nominal.log"
HOST_SOCK="$WORK_DIR/host.sock"
GUEST_SOCK="$WORK_DIR/guest.sock"
PEER_OUT="$WORK_DIR/peer.out"

"$HOST_PEER" "$HOST_SOCK" "$GUEST_SOCK" >"$PEER_OUT" &
CLIENT_PID=$!
for _ in $(seq 1 80); do
    [[ -f "${HOST_SOCK}.ready" ]] && break
    sleep 0.05
done

timeout 30s qemu-system-aarch64 \
    -nodefaults \
    -machine virt,gic-version=3,virtualization=on \
    -cpu cortex-a72 \
    -smp 2 \
    -m 512M \
    -display none \
    -monitor none \
    -serial "file:${SERIAL_NOMINAL}" \
    -kernel "$IMG_BIN" \
    -device virtio-rng-pci,disable-legacy=on \
    -netdev "dgram,id=net0,local.type=unix,local.path=${GUEST_SOCK},remote.type=unix,remote.path=${HOST_SOCK}" \
    -device "virtio-net-pci,netdev=net0,disable-legacy=on,host_mtu=1500,romfile=" \
    -no-reboot &
QEMU_PID=$!

ready=0
for _ in $(seq 1 200); do
    if [[ -f "$SERIAL_NOMINAL" ]] && grep -F "[selftest] ipv6=READY" "$SERIAL_NOMINAL" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$QEMU_PID" 2>/dev/null; then
        break
    fi
    sleep 0.05
done

if [[ "$ready" -ne 1 ]]; then
    echo "FAIL [nominal]: guest never reached ipv6=READY" >&2
    exit 1
fi

touch "${GUEST_SOCK}.ready"
wait "$CLIENT_PID"
CLIENT_PID=""

wait "$QEMU_PID"
QEMU_RC=$?
QEMU_PID=""

echo "--- Case 1 PL011 serial log ---"
cat "$SERIAL_NOMINAL"
echo "--- end Case 1 serial log ---"

if [[ "$QEMU_RC" -ne 0 ]]; then
    echo "FAIL [nominal]: QEMU exited with $QEMU_RC (expected 0 via PSCI SYSTEM_OFF)" >&2
    exit 1
fi

PEER_REPLY="$(tr -d '\r\n' < "$PEER_OUT")"
if [[ "$PEER_REPLY" != "CHAOS-AARCH64-PONG" ]]; then
    echo "FAIL [nominal]: expected CHAOS-AARCH64-PONG, got '$PEER_REPLY'" >&2
    exit 1
fi

for pat in \
    "chaOS 0.1.0 (aarch64-virt)" \
    "module: chaos-aarch64-selftest" \
    "[boot] EL2->EL1 OK (MMU=on, CPACR_EL1.FPEN=3," \
    "[idt]  VBAR_EL1 active (vectors=16," \
    "[gicv3] ready (" \
    "[heap] global allocator ready" \
    "[time] monotonic clock ready: tsc_hz=62500000 Hz (source=arm-generic-timer)" \
    "[rng]  virtio-rng" \
    "[ipv6] virtio-net" \
    "[selftest] alloc=OK" \
    "[selftest] time=OK" \
    "[selftest] gicv3_timer=OK" \
    "[selftest] smp=OK cores=2 enabled=2" \
    "[selftest] psci_cpu_on=OK target=1 online=1 mpidr=0x1 vbar=0x0000000040200800 gicr=0x080c0000 affinity_info=OFF" \
    "[selftest] mmu_nc_split=OK nc_attr=0x44 neighbor_attr=0xff guard=OK" \
    "[selftest] dma_neon=OK" \
    "[selftest] crc32_hw=OK hw=true pmull=true ieee=0xcbf43926 mpeg2=0xfe172f9f" \
    "[selftest] rng=OK source=virtio-rng hw=true" \
    "[selftest] udp_ipv6=OK rx=18 tx=18" \
    "[selftest] PASS_SHUTDOWN"
do
    if ! grep -F -- "$pat" "$SERIAL_NOMINAL" >/dev/null; then
        echo "FAIL [nominal]: missing pattern: $pat" >&2
        exit 1
    fi
done

DELTA_MS="$(sed -n 's/.*\[selftest\] time=OK.*delta_ms=\([0-9][0-9]*\).*/\1/p' "$SERIAL_NOMINAL" | head -n1)"
if [[ -z "$DELTA_MS" || "$DELTA_MS" -lt 15 ]]; then
    echo "FAIL [nominal]: unexpected monotonic delay delta_ms='${DELTA_MS}' (expected >= 15)" >&2
    exit 1
fi

echo "PASS [nominal] (QEMU exit=0, UDP reply=${PEER_REPLY}, delta_ms=${DELTA_MS})"

echo "[3/4] Case 2 (fault=da): VBAR_EL1 Data Abort on unmapped 0x40_4000_0000 + PSCI SYSTEM_OFF..."
SERIAL_FAULT="$WORK_DIR/serial-fault.log"

timeout 30s qemu-system-aarch64 \
    -nodefaults \
    -machine virt,gic-version=3,virtualization=on \
    -cpu cortex-a72 \
    -smp 2 \
    -m 512M \
    -display none \
    -monitor none \
    -serial "file:${SERIAL_FAULT}" \
    -kernel "$IMG_BIN" \
    -append "fault=da" \
    -no-reboot
FAULT_RC=$?

echo "--- Case 2 PL011 serial log ---"
cat "$SERIAL_FAULT"
echo "--- end Case 2 serial log ---"

if [[ "$FAULT_RC" -ne 0 ]]; then
    echo "FAIL [fault=da]: QEMU exited with $FAULT_RC (expected 0 via PSCI SYSTEM_OFF)" >&2
    exit 1
fi

for pat in \
    "[selftest] fault_mode=da target_va=0x0000004040000000" \
    "==================== [chaOS EL1 FAULT] ====================" \
    "Data Abort (same EL) (EC=0x25," \
    "FAR_EL1=0x0000004040000000" \
    "ESR_EL1=" \
    "ELR_EL1="
do
    if ! grep -F -- "$pat" "$SERIAL_FAULT" >/dev/null; then
        echo "FAIL [fault=da]: missing pattern: $pat" >&2
        exit 1
    fi
done

echo "PASS [fault=da] (QEMU exit=0, VBAR_EL1 EC=0x25 Data Abort verified)"
echo "[4/4] ALL QEMU VIRT AARCH64 MILESTONE 1 SELFTESTS PASSED."
