#!/usr/bin/env bash
set -euo pipefail

# Live QEMU PVH (`-kernel`, NO OVMF) example proof for `l2_blobd`:
#   - Zero IP, zero TCP, zero HTTP inside Ring-0
#   - Raw Layer-2 Ethernet fabric (`0x88B5`, MTU 9000 jumbo frames, CRC32)
#   - Live host hot-append to `share=on` `virtio-pmem` with zero VM restart

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"
WORK_DIR="$(mktemp -d /tmp/chaos-l2-blobd-example.XXXXXX)"
SERIAL_LOG="$WORK_DIR/serial.log"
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
    if [[ "$rc" -ne 0 && -f "$SERIAL_LOG" ]]; then
        echo "--- COM1 serial log (on error) ---" >&2
        cat "$SERIAL_LOG" >&2
        echo "--- end COM1 serial log ---" >&2
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

FEATURES="serial,acpi,pvh,alloc,time,rng,idt,virtio-pmem,l2-fabric"

echo "[1/4] Building chaOS l2_blobd example (PVH ELF + host L2 client)..."
RUSTC_WRAPPER="" RUSTFLAGS="-C link-arg=-T${ROOT_DIR}/crates/chaos/pvh.ld -C relocation-model=static -C llvm-args=-align-all-functions=5" \
    cargo build \
        --manifest-path "$ROOT_DIR/Cargo.toml" \
        -p chaos \
        --example l2_blobd \
        --target x86_64-unknown-none \
        --no-default-features \
        --features "$FEATURES"

cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example l2_blobd \
    --no-default-features \
    --features "$FEATURES"

ELF_BIN="$TARGET_DIR/x86_64-unknown-none/debug/examples/l2_blobd"
HOST_BIN="$TARGET_DIR/debug/examples/l2_blobd"

PMEM_IMG="$WORK_DIR/blobs.pmem"
HOST_SOCK="$WORK_DIR/host.sock"
GUEST_SOCK="$WORK_DIR/guest.sock"
CLIENT_OUT="$WORK_DIR/client.out"

echo "[2/4] Starting host L2 client (initializes CHABLOG1 sparse pmem + Blob A)..."
"$HOST_BIN" "$HOST_SOCK" "$GUEST_SOCK" "$PMEM_IMG" >"$CLIENT_OUT" &
CLIENT_PID=$!
for _ in $(seq 1 50); do
    [[ -f "${HOST_SOCK}.ready" ]] && break
    sleep 0.05
done
test -f "${HOST_SOCK}.ready"

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu host,host-phys-bits=true)
else
    ACCEL_ARGS=(-cpu qemu64)
fi

echo "[3/4] Booting QEMU PVH (-kernel, NO OVMF) with virtio-pmem (share=on) + virtio-net (MTU 9000)..."
qemu-system-x86_64 \
    -machine q35 \
    "${ACCEL_ARGS[@]}" \
    -smp 1 \
    -m 256M,slots=4,maxmem=512M \
    -kernel "$ELF_BIN" \
    -nographic \
    -display none \
    -monitor none \
    -serial "file:$SERIAL_LOG" \
    -object "memory-backend-file,id=pmem0,share=on,mem-path=$PMEM_IMG,size=16M" \
    -device "virtio-pmem-pci,memdev=pmem0,id=vpmem0" \
    -device "virtio-rng-pci" \
    -netdev "dgram,id=net0,local.type=unix,local.path=$GUEST_SOCK,remote.type=unix,remote.path=$HOST_SOCK" \
    -device "virtio-net-pci,netdev=net0,disable-legacy=on,host_mtu=9000" \
    -no-reboot &
QEMU_PID=$!

ready=0
for _ in $(seq 1 100); do
    if [[ -f "$SERIAL_LOG" ]] && grep -F "[l2-blobd] READY" "$SERIAL_LOG" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$QEMU_PID" 2>/dev/null; then
        break
    fi
    sleep 0.05
done
[[ "$ready" -eq 1 ]] || { echo "FAIL: l2_blobd never reached READY" >&2; exit 1; }

echo "[4/4] Running live L2 0x88B5 fetch + hot-append proof..."
touch "${GUEST_SOCK}.ready"
wait "$CLIENT_PID"
CLIENT_PID=""

sleep 0.1
kill "$QEMU_PID" 2>/dev/null || true
wait "$QEMU_PID" 2>/dev/null || true
QEMU_PID=""

echo "--- COM1 serial highlights ---"
grep -E "\[l2-blobd\]|\[l2\]|\[pmem\]" "$SERIAL_LOG"
echo "--- Host L2 client output ---"
cat "$CLIENT_OUT"

grep -F "[l2-blobd] HOT_PUBLISH +1 blobs total=2" "$SERIAL_LOG" >/dev/null
grep -F "ALL 4 chaOS L2-BLOBD EXAMPLE PROOFS PASSED." "$CLIENT_OUT" >/dev/null
