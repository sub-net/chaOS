#!/usr/bin/env bash
set -euo pipefail

# Live QEMU q35 + OVMF proof for chaOS `idt`, `nvdimm`, and `smp` features.
#
# Runs five scenarios against the same compiled `selftest` BOOTX64.EFI:
#   1. none : 4-vCPU MADT discovery + 64 MiB NFIT NVDIMM DAX read/write back to host file
#   2. ud   : Ring-0 #UD (vector 6) COM1 fault dump
#   3. gp   : Ring-0 #GP (vector 13) COM1 fault dump
#   4. pf   : Ring-0 #PF (vector 14) COM1 fault dump with CR2=0x0000400000000000
#   5. df   : Ring-0 #DF (vector 8) COM1 fault dump on dedicated TSS IST1 stack

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$(cargo metadata --manifest-path "$ROOT_DIR/Cargo.toml" --format-version 1 --no-deps | python3 -c 'import sys,json; print(json.load(sys.stdin)["target_directory"])')}"

OVMF_CODE="${OVMF_CODE:-/usr/share/OVMF/OVMF_CODE_4M.fd}"
OVMF_VARS_SRC="${OVMF_VARS_SRC:-/usr/share/OVMF/OVMF_VARS_4M.fd}"
WORK_DIR="$(mktemp -d /tmp/chaos-proof.XXXXXX)"
trap 'rm -rf "$WORK_DIR"' EXIT

echo "[build] Compiling chaOS selftest (x86_64-unknown-uefi) with idt,nvdimm,smp..."
RUSTC_WRAPPER="" cargo build \
    --manifest-path "$ROOT_DIR/Cargo.toml" \
    -p chaos \
    --example selftest \
    --target x86_64-unknown-uefi \
    --no-default-features \
    --features "serial,acpi,esp-fs,idt,nvdimm,smp"

EFI_BIN="$TARGET_DIR/x86_64-unknown-uefi/debug/examples/selftest.efi"
if [[ ! -f "$EFI_BIN" ]]; then
    echo "error: expected UEFI binary at $EFI_BIN" >&2
    exit 1
fi

ACCEL_ARGS=()
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    ACCEL_ARGS=(-enable-kvm -cpu host,host-phys-bits=true)
else
    ACCEL_ARGS=(-cpu qemu64)
fi

run_case() {
    local mode="$1"
    local expect_pattern="$2"
    local case_dir="$WORK_DIR/case-$mode"
    local serial_log="$case_dir/serial.log"
    local nvdimm_img="$case_dir/nvdimm.bin"

    mkdir -p "$case_dir/esp/EFI/BOOT" "$case_dir/esp/EFI/CHAOS"
    cp "$EFI_BIN" "$case_dir/esp/EFI/BOOT/BOOTX64.EFI"
    cp "$OVMF_VARS_SRC" "$case_dir/OVMF_VARS.fd"
    printf '%s\n' "$mode" > "$case_dir/esp/EFI/CHAOS/FAULT.TXT"

    truncate -s 64M "$nvdimm_img"
    printf 'CHAOS-NVDIMM-OK' | dd of="$nvdimm_img" bs=1 conv=notrunc status=none

    echo
    echo "==================== [QEMU CASE: $mode] ===================="
    qemu-system-x86_64 \
        -machine q35,nvdimm=on \
        "${ACCEL_ARGS[@]}" \
        -smp 4 \
        -m 512M,slots=2,maxmem=1G \
        -nographic \
        -display none \
        -monitor none \
        -serial "file:$serial_log" \
        -drive "if=pflash,format=raw,readonly=on,file=$OVMF_CODE" \
        -drive "if=pflash,format=raw,file=$case_dir/OVMF_VARS.fd" \
        -drive "format=raw,file=fat:rw:$case_dir/esp" \
        -object "memory-backend-file,id=nvdimm0,share=on,mem-path=$nvdimm_img,size=64M" \
        -device "nvdimm,id=nv0,memdev=nvdimm0" \
        -no-reboot &
    local qpid=$!

    local ok=0
    for _ in $(seq 1 100); do
        if [[ -f "$serial_log" ]] && grep -F -- "$expect_pattern" "$serial_log" >/dev/null 2>&1; then
            ok=1
            break
        fi
        if ! kill -0 "$qpid" 2>/dev/null; then
            break
        fi
        sleep 0.1
    done

    sleep 0.15
    kill "$qpid" 2>/dev/null || true
    wait "$qpid" 2>/dev/null || true

    cat "$serial_log"

    if [[ "$ok" -ne 1 ]]; then
        echo "FAIL [$mode]: expected pattern not seen: $expect_pattern" >&2
        exit 1
    fi

    if [[ "$mode" == "none" ]]; then
        grep -F "[test] smp=OK cores=4 enabled=4" "$serial_log" >/dev/null
        grep -F "[test] nvdimm_read_magic=OK" "$serial_log" >/dev/null
        grep -F "[test] nvdimm_write_ack=OK" "$serial_log" >/dev/null
        local ack
        ack="$(dd if="$nvdimm_img" bs=1 skip=32 count=15 status=none)"
        if [[ "$ack" != "CHAOS-RING0-ACK" ]]; then
            echo "FAIL [none]: host NVDIMM backing file missing guest writeback (got '$ack')" >&2
            exit 1
        fi
        echo "[verify] host NVDIMM backing file offset +32 verified: '$ack'"
    fi
    echo "PASS [$mode]"
}

run_case "none" "[test] SELFTEST_COMPLETE"
run_case "ud"   "EXCEPTION : #UD Invalid Opcode (vector 6)"
run_case "gp"   "EXCEPTION : #GP General Protection Fault (vector 13)"
run_case "pf"   "CR2=0x0000400000000000"
run_case "df"   "EXCEPTION : #DF Double Fault (vector 8)"

echo
echo "ALL 5 LIVE QEMU + OVMF PROOFS PASSED (smp, nvdimm, idt #UD/#GP/#PF/#DF)."
