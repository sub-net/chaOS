#!/usr/bin/env bash
set -euo pipefail

# Live QEMU q35 + OVMF end-to-end proof for the 5 chaOS-blobd base features:
#   1. alloc      (#[global_allocator] Vec/BTreeMap + heap smoltcp buffers)
#   2. time       (calibrated monotonic now_ns())
#   3. rng        (hardware RDSEED/RDRAND + virtio-rng-pci)
#   4. virtio-pmem & nvdimm (mapped &'static [u8] zero-copy apertures)
#   5. ipv6       (virtio-net-pci RX/TX virtqueues + smoltcp IPv6/NDP/plain TCP)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS_SRC="${OVMF_VARS_SRC:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
WORK_DIR="$(mktemp -d /tmp/chaos-blobd-proof.XXXXXX)"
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

FEATURES="serial,acpi,alloc,time,rng,idt,nvdimm,virtio-pmem,ipv6"

echo "[1/4] Building chaOS blobd_smoke (UEFI unikernel + host IPv6/NDP/TCP client)..."
RUSTC_WRAPPER="" cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example blobd_smoke \
    --target x86_64-unknown-uefi \
    --no-default-features \
    --features "$FEATURES"

cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example blobd_smoke \
    --no-default-features \
    --features "$FEATURES"

EFI_BIN="$TARGET_DIR/x86_64-unknown-uefi/debug/examples/blobd_smoke.efi"
HOST_CLIENT="$TARGET_DIR/debug/examples/blobd_smoke"

echo "[2/4] Preparing ESP, 16 MiB virtio-pmem blob, and 16 MiB ACPI NFIT NVDIMM blob..."
mkdir -p "$WORK_DIR/esp/EFI/BOOT"
cp "$EFI_BIN" "$WORK_DIR/esp/EFI/BOOT/BOOTX64.EFI"
cp "$OVMF_VARS_SRC" "$WORK_DIR/OVMF_VARS.fd"

PMEM_IMG="$WORK_DIR/virtio-pmem.bin"
NVDIMM_IMG="$WORK_DIR/nvdimm.bin"
HOST_SOCK="$WORK_DIR/host.sock"
GUEST_SOCK="$WORK_DIR/guest.sock"
CLIENT_OUT="$WORK_DIR/client.out"

truncate -s 16M "$PMEM_IMG"
truncate -s 16M "$NVDIMM_IMG"
printf 'CHAOS-PMEM-ZERO-COPY-BLOB-OK\n' | dd of="$PMEM_IMG" bs=1 conv=notrunc status=none
printf 'CHAOS-NVDIMM-ZERO-COPY-BLOB-OK\n' | dd of="$NVDIMM_IMG" bs=1 conv=notrunc status=none

# Bind host UNIX datagram socket BEFORE QEMU starts so `-netdev dgram` connects cleanly.
"$HOST_CLIENT" "$HOST_SOCK" "$GUEST_SOCK" /pmem /nvdimm >"$CLIENT_OUT" &
CLIENT_PID=$!
for _ in $(seq 1 50); do
    [[ -f "${HOST_SOCK}.ready" ]] && break
    sleep 0.05
done

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu host,host-phys-bits=true)
else
    ACCEL_ARGS=(-cpu qemu64)
fi

echo "[3/4] Booting QEMU q35 + OVMF with virtio-net (raw Ethernet dgram), virtio-pmem, nvdimm, virtio-rng..."
qemu-system-x86_64 \
    -machine q35,nvdimm=on \
    "${ACCEL_ARGS[@]}" \
    -smp 2 \
    -m 512M,slots=4,maxmem=1G \
    -nographic \
    -display none \
    -monitor none \
    -serial "file:$SERIAL_LOG" \
    -drive "if=pflash,format=raw,readonly=on,file=$OVMF_CODE" \
    -drive "if=pflash,format=raw,file=$WORK_DIR/OVMF_VARS.fd" \
    -drive "format=raw,file=fat:rw:$WORK_DIR/esp" \
    -object "memory-backend-file,id=nvdimm0,share=on,mem-path=$NVDIMM_IMG,size=16M" \
    -device "nvdimm,id=nv0,memdev=nvdimm0" \
    -object "memory-backend-file,id=pmem0,share=on,mem-path=$PMEM_IMG,size=16M" \
    -device "virtio-pmem-pci,memdev=pmem0,id=vpmem0" \
    -device "virtio-rng-pci" \
    -netdev "dgram,id=net0,local.type=unix,local.path=$GUEST_SOCK,remote.type=unix,remote.path=$HOST_SOCK" \
    -device "virtio-net-pci,netdev=net0,disable-legacy=on,host_mtu=${CHAOS_MTU:-1500}" \
    -no-reboot &
QEMU_PID=$!

ready=0
for _ in $(seq 1 120); do
    if [[ -f "$SERIAL_LOG" ]] && grep -F "[blobd] ipv6=READY" "$SERIAL_LOG" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "$QEMU_PID" 2>/dev/null; then
        break
    fi
    sleep 0.1
done

if [[ "$ready" -ne 1 ]]; then
    echo "FAIL: guest never reached ipv6=READY" >&2
    exit 1
fi

echo "[4/4] Fetching /pmem and /nvdimm over real IPv6 NDP + TCP to [fd00:dead:beef::10]:8080..."
touch "${GUEST_SOCK}.ready"
wait "$CLIENT_PID"
CLIENT_PID=""

sleep 0.15
kill "$QEMU_PID" 2>/dev/null || true
wait "$QEMU_PID" 2>/dev/null || true
QEMU_PID=""

echo "--- COM1 serial log ---"
cat "$SERIAL_LOG"
echo "--- end COM1 serial log ---"

echo "--- IPv6 TCP client responses ---"
cat "$CLIENT_OUT"
echo "--- end responses ---"

grep -Fx "/pmem=CHAOS-PMEM-ZERO-COPY-BLOB-OK" "$CLIENT_OUT" >/dev/null
grep -Fx "/nvdimm=CHAOS-NVDIMM-ZERO-COPY-BLOB-OK" "$CLIENT_OUT" >/dev/null
grep -F "[blobd] alloc=OK" "$SERIAL_LOG" >/dev/null
grep -F "[blobd] time=OK" "$SERIAL_LOG" >/dev/null
grep -F "[blobd] rng=OK" "$SERIAL_LOG" >/dev/null
grep -F "hw=true" "$SERIAL_LOG" >/dev/null

echo "ALL 5 chaOS-blobd BASE FEATURES PROVEN LIVE OVER IPv6 NDP + TCP IN QEMU + OVMF."
