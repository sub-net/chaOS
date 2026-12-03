#!/usr/bin/env bash
set -euo pipefail

# Live QEMU PVH (`-kernel`) direct boot proof + cold-boot latency benchmark (NO OVMF!).
# Verifies both the 1 GiB huge-page fast path (host CPU) and the 2 MiB fallback path (qemu64).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"
WORK_DIR="$(mktemp -d /tmp/chaos-pvh-proof.XXXXXX)"
SHM_PATH="/dev/shm/chaos-pvh-ipc-$$"
trap 'rm -rf "$WORK_DIR" "$SHM_PATH"' EXIT

FEATURES="serial,acpi,pvh,alloc,time,rng,idt,nvdimm,smp,pci,dma,ivshmem,virtio-pmem,ipv6"

echo "[1/3] Building chaOS pvh_bench (release, x86_64-unknown-none, PVH ELF)..."
RUSTC_WRAPPER="" RUSTFLAGS="-C link-arg=-T${ROOT_DIR}/crates/chaos/pvh.ld -C relocation-model=static -C llvm-args=-align-all-functions=5" \
    cargo build \
        --release \
        --manifest-path "$ROOT_DIR/Cargo.toml" \
        -p chaos \
        --example pvh_bench \
        --target x86_64-unknown-none \
        --no-default-features \
        --features "$FEATURES"

ELF_BIN="$TARGET_DIR/x86_64-unknown-none/release/examples/pvh_bench"
ls -lh "$ELF_BIN"
readelf -n "$ELF_BIN" | grep -A3 -i xen || true

echo "[2/3] Preparing 16 MiB NVDIMM, 16 MiB virtio-pmem, 16 MiB ivshmem, and initrd..."
PMEM_IMG="$WORK_DIR/pmem.bin"
NVDIMM_IMG="$WORK_DIR/nvdimm.bin"
INITRD_IMG="$WORK_DIR/initrd.bin"
truncate -s 16M "$PMEM_IMG" "$NVDIMM_IMG" "$SHM_PATH"
printf 'CHAOS-PVH-PMEM-OK\n' | dd of="$PMEM_IMG" bs=1 conv=notrunc status=none
printf 'CHAOS-PVH-NVDIMM-OK\n' | dd of="$NVDIMM_IMG" bs=1 conv=notrunc status=none
printf 'CHAOS-INITRD-PAYLOAD' > "$INITRD_IMG"

echo "[3/3] Measuring live cold VM boot latency (QEMU exec -> Ring-0 READY)..."
python3 - "$ELF_BIN" "$PMEM_IMG" "$NVDIMM_IMG" "$SHM_PATH" "$INITRD_IMG" <<'PY'
import os, subprocess, sys, time

elf, pmem, nvdimm, shm, initrd = sys.argv[1:6]
has_kvm = os.access("/dev/kvm", os.R_OK | os.W_OK)

modes = []
if has_kvm:
    modes.append(("seabios-pvh-1g-kvm", ["-enable-kvm", "-cpu", "host,host-phys-bits=true,+invtsc"], True))
    modes.append(("seabios-pvh-2m-fallback", ["-enable-kvm", "-cpu", "qemu64,-pdpe1gb"], False))
else:
    modes.append(("seabios-pvh-2m-tcg", ["-cpu", "qemu64"], False))

for name, accel, expect_hw_rng in modes:
    cmd = [
        "qemu-system-x86_64",
        "-nodefaults",
        "-machine", "q35,nvdimm=on,sata=off,hpet=off,graphics=off",
        *accel,
        "-smp", "4",
        "-m", "512M,slots=4,maxmem=1G",
        "-display", "none", "-monitor", "none",
        "-serial", "stdio",
        "-kernel", elf,
        "-initrd", initrd,
        "-append", "chaos.mode=fast",
        "-object", f"memory-backend-file,id=nvdimm0,share=on,mem-path={nvdimm},size=16M",
        "-device", "nvdimm,id=nv0,memdev=nvdimm0",
        "-object", f"memory-backend-file,id=pmem0,share=on,mem-path={pmem},size=16M",
        "-device", "virtio-pmem-pci,memdev=pmem0,id=vpmem0",
        "-object", f"memory-backend-file,id=ivshm0,share=on,mem-path={shm},size=16M",
        "-device", "ivshmem-plain,memdev=ivshm0",
        "-device", "virtio-rng-pci",
        "-netdev", "user,id=net0,ipv4=off,ipv6=on",
        "-device", "virtio-net-pci,netdev=net0,disable-legacy=on,host_mtu=9000,romfile=",
        "-no-reboot",
    ]

    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = []
    ready_ms = None
    first_byte_ms = None
    buf = b""
    deadline = t0 + 30.0
    while time.monotonic() < deadline:
        ch = p.stdout.read(1)
        if not ch:
            break
        if first_byte_ms is None:
            first_byte_ms = (time.monotonic() - t0) * 1000.0
        buf += ch
        if ch == b"\n":
            line = buf.decode(errors="ignore").rstrip("\r\n")
            buf = b""
            lines.append(line)
            if "[pvh-bench] READY" in line:
                ready_ms = (time.monotonic() - t0) * 1000.0
                break
    p.terminate()
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()

    print(f"\n=== [{name}] first_byte={first_byte_ms or -1:.1f} ms | TOTAL_COLD_BOOT={ready_ms or -1:.1f} ms ===")
    for l in lines:
        print(l)
    if ready_ms is None:
        err = p.stderr.read().decode(errors="ignore")
        print("STDERR:", err, file=sys.stderr)
        sys.exit(1)

    ready_line = [l for l in lines if "[pvh-bench] READY" in l][0]
    required = ["cores=4", "mtu=9000", "pmem=true", "nvdimm=true", "ivshmem=true", 'cmdline="chaos.mode=fast"', "initrd_len=20"]
    if expect_hw_rng:
        required.append("rng_hw=true")
    for must in required:
        assert must in ready_line, f"{name}: missing {must} in {ready_line}"
    print(f"PASS [{name}] ({ready_ms:.1f} ms cold VM boot)")
PY
