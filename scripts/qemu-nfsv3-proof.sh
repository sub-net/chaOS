#!/usr/bin/env bash
set -euo pipefail

# Live QEMU PVH (`-kernel`, MTU 9000) end-to-end proof for `chaOS` `nfsv3`:
#   1. RPCBIND v3 (`tcp6`, port 111) discovery of `mountd` port
#   2. MOUNT v3 (`MNT` + `UMNT`) from Ring-0 privileged source port (< 1024)
#   3. NFS v3 (`FSINFO`, `READDIRPLUS`, `LOOKUP`, `READLINK`, `read_all`, pipelined 4 MiB `stream_file`)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

WORK_DIR="$(mktemp -d /tmp/chaos-nfsv3-proof.XXXXXX)"
SERIAL_LOG="$WORK_DIR/serial.log"
SERVER_OUT="$WORK_DIR/server.out"
HOST_SOCK="$WORK_DIR/host.sock"
GUEST_SOCK="$WORK_DIR/guest.sock"
QEMU_PID=""
SERVER_PID=""

cleanup() {
    local rc=$?
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "$QEMU_PID" ]] && kill -0 "$QEMU_PID" 2>/dev/null; then
        kill "$QEMU_PID" 2>/dev/null || true
        wait "$QEMU_PID" 2>/dev/null || true
    fi
    if [[ "$rc" -ne 0 ]]; then
        if [[ -f "$SERIAL_LOG" ]]; then
            echo "--- COM1 serial log (on error) ---" >&2
            cat "$SERIAL_LOG" >&2
            echo "--- end COM1 serial log ---" >&2
        fi
        if [[ -f "$SERVER_OUT" ]]; then
            echo "--- host NFSv3 server output (on error) ---" >&2
            cat "$SERVER_OUT" >&2
            echo "--- end host NFSv3 server output ---" >&2
        fi
    fi
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

FEATURES="serial,acpi,pvh,alloc,time,rng,idt,ipv6,nfsv3"

echo "[1/3] Building chaOS nfsv3_smoke (PVH ELF guest + host IPv6 NFSv3 server)..."
RUSTC_WRAPPER="" RUSTFLAGS="-C link-arg=-T${ROOT_DIR}/crates/chaos/pvh.ld -C relocation-model=static -C llvm-args=-align-all-functions=5" \
    cargo build \
        --release \
        --manifest-path "$ROOT_DIR/Cargo.toml" \
        -p chaos \
        --example nfsv3_smoke \
        --target x86_64-unknown-none \
        --no-default-features \
        --features "$FEATURES"

cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example nfsv3_smoke \
    --no-default-features \
    --features "$FEATURES"

ELF_BIN="$TARGET_DIR/x86_64-unknown-none/release/examples/nfsv3_smoke"
HOST_SERVER="$TARGET_DIR/debug/examples/nfsv3_smoke"

echo "[2/3] Starting host IPv6 MTU-9000 RPCBIND + MOUNT v3 + NFSv3 server..."
"$HOST_SERVER" "$HOST_SOCK" "$GUEST_SOCK" >"$SERVER_OUT" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 50); do
    [[ -f "${HOST_SOCK}.ready" ]] && break
    sleep 0.05
done

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu host,host-phys-bits=true,+invtsc)
else
    ACCEL_ARGS=(-cpu qemu64)
fi

echo "[3/3] Booting chaOS PVH ELF guest and streaming 4 MiB shard over IPv6 NFSv3..."
qemu-system-x86_64 \
    -nodefaults \
    -machine q35,sata=off,hpet=off,graphics=off \
    "${ACCEL_ARGS[@]}" \
    -smp 2 \
    -m 512M \
    -display none \
    -monitor none \
    -serial "file:$SERIAL_LOG" \
    -kernel "$ELF_BIN" \
    -device virtio-rng-pci \
    -netdev "dgram,id=net0,local.type=unix,local.path=$GUEST_SOCK,remote.type=unix,remote.path=$HOST_SOCK" \
    -device "virtio-net-pci,netdev=net0,disable-legacy=on,host_mtu=9000,romfile=" \
    -no-reboot &
QEMU_PID=$!

done_guest=0
for _ in $(seq 1 150); do
    if [[ -f "$SERIAL_LOG" ]] && grep -F "[nfsv3] PROOF_OK" "$SERIAL_LOG" >/dev/null 2>&1; then
        done_guest=1
        break
    fi
    if [[ -f "$SERIAL_LOG" ]] && grep -F "[nfsv3] FAIL:" "$SERIAL_LOG" >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$QEMU_PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
done

wait "$SERVER_PID"
SERVER_PID=""

kill "$QEMU_PID" 2>/dev/null || true
wait "$QEMU_PID" 2>/dev/null || true
QEMU_PID=""

echo "--- COM1 serial log ---"
cat "$SERIAL_LOG"
echo "--- end COM1 serial log ---"
echo "--- host NFSv3 server output ---"
cat "$SERVER_OUT"
echo "--- end host NFSv3 server output ---"

if [[ "$done_guest" -ne 1 ]]; then
    echo "FAIL: guest did not report [nfsv3] PROOF_OK" >&2
    exit 1
fi

grep -F "[nfsv3] readdirplus=OK" "$SERIAL_LOG" >/dev/null
grep -F "[nfsv3] config_json=OK" "$SERIAL_LOG" >/dev/null
grep -F "[nfsv3] PROOF_OK bytes=4194304" "$SERIAL_LOG" >/dev/null
grep -F "HOST_NFSV3_SERVER_OK" "$SERVER_OUT" >/dev/null

echo "LIVE QEMU PVH IPv6 NFSv3 PROOF PASSED (MTU 9000, privileged ports, symlink, pipelined 4 MiB stream)."
