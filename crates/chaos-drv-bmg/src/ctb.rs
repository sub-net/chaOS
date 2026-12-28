//! Clean-room Intel Battlemage (Xe2-HPG) GuC Command Transport Buffer (CTB) channel.
//!
//! Implements coherent H2G (Host-to-GuC) and G2H (GuC-to-Host) descriptors and ring buffers
//! in GGTT, registration via GuC `SELF_CFG` KLVs + `CONTROL_CTB` (`0x4509`) with legacy
//! `REGISTER_COMMAND_TRANSPORT_BUFFER` (`0x4505`) fallback, and HXG request/event transport.
//!
//! ABI constants follow Intel's MIT-licensed Linux `drm/xe` headers
//! (`abi/guc_communication_ctb_abi.h`, `abi/guc_actions_abi.h`, `abi/guc_klvs_abi.h`).

use chaos_dma::{DmaAllocator, DmaBuf, DmaError, PAGE_SIZE};
use chaos_pci::MmioRegion;

use crate::forcewake::{ForcewakeDomain, ForcewakeError, ForcewakeGuard};
use crate::ggtt::{GgttAllocator, GgttError, PAT_IDX_SYSMEM_UC_COH1, clflush_range};
use crate::guc::{
    GUC_HOST_INTERRUPT, GUC_HXG_ORIGIN_GUC, GUC_HXG_TYPE_FAILURE, GUC_HXG_TYPE_MASK,
    GUC_HXG_TYPE_SHIFT, GUC_HXG_TYPE_SUCCESS, GucHxgError, mmio_send_recv,
};

/// `GUC_ACTION_HOST2GUC_SELF_CFG` (`0x0508`) — configure GuC Self-Config KLVs over MMIO HXG.
pub const GUC_ACTION_HOST2GUC_SELF_CFG: u32 = 0x0508;
/// `GUC_ACTION_HOST2GUC_CONTROL_CTB` (`0x4509`) — enable/disable CTB communication over MMIO HXG.
pub const GUC_ACTION_HOST2GUC_CONTROL_CTB: u32 = 0x4509;
/// Legacy `XE_GUC_ACTION_REGISTER_COMMAND_TRANSPORT_BUFFER` (`0x4505`).
pub const XE_GUC_ACTION_REGISTER_GUC_CTB: u32 = 0x4505;
/// `XE_GUC_ACTION_UK_LOG_ENABLE_LOGGING` (`0x0040`) — safe round-trip CTB request.
pub const XE_GUC_ACTION_UK_LOG_ENABLE_LOGGING: u32 = 0x0040;

/// GuC Self-Config KLV keys for CTB registration (`abi/guc_klvs_abi.h`).
pub const KLV_H2G_CTB_ADDR: u16 = 0x0902;
pub const KLV_H2G_CTB_DESC_ADDR: u16 = 0x0903;
pub const KLV_H2G_CTB_SIZE: u16 = 0x0904;
pub const KLV_G2H_CTB_ADDR: u16 = 0x0905;
pub const KLV_G2H_CTB_DESC_ADDR: u16 = 0x0906;
pub const KLV_G2H_CTB_SIZE: u16 = 0x0907;

/// `CONTROL_CTB` enable/disable values.
pub const GUC_CTB_CONTROL_DISABLE: u32 = 0;
pub const GUC_CTB_CONTROL_ENABLE: u32 = 1;

/// Legacy `REGISTER_GUC_CTB` channel type selectors.
pub const GUC_CTB_TYPE_HOST2GUC: u32 = 0;
pub const GUC_CTB_TYPE_GUC2HOST: u32 = 1;

/// HXG message types (bits `[30:28]`).
pub const GUC_HXG_TYPE_REQUEST: u32 = 0;
pub const GUC_HXG_TYPE_EVENT: u32 = 1;
pub const GUC_HXG_TYPE_FAST_REQUEST: u32 = 2;

/// CTB descriptor size (64 bytes, 16 dwords, aligned to cache line).
pub const CTB_DESC_BYTES: usize = 64;
/// Descriptor area reserved at the front of the CTB buffer (4 KiB = H2G desc @ +0, G2H desc @ +64).
const CTB_DESC_AREA_BYTES: usize = PAGE_SIZE;
/// H2G ring size in bytes (4 KiB = 1024 dwords).
pub const CTB_H2G_BYTES: usize = PAGE_SIZE;
/// G2H ring size in bytes (16 KiB = 4096 dwords — GuC sends async G2H events too).
pub const CTB_G2H_BYTES: usize = PAGE_SIZE * 4;
/// Total contiguous CTB allocation size: 4 KiB descriptors + 4 KiB H2G + 16 KiB G2H = 24 KiB.
const CTB_TOTAL_BYTES: usize = CTB_DESC_AREA_BYTES + CTB_H2G_BYTES + CTB_G2H_BYTES;

const CTB_H2G_DESC_OFF: usize = 0;
const CTB_G2H_DESC_OFF: usize = CTB_DESC_BYTES;
const CTB_H2G_BUF_OFF: usize = CTB_DESC_AREA_BYTES;
const CTB_G2H_BUF_OFF: usize = CTB_DESC_AREA_BYTES + CTB_H2G_BYTES;

const CTB_H2G_DWORDS: u32 = (CTB_H2G_BYTES / 4) as u32;
const CTB_G2H_DWORDS: u32 = (CTB_G2H_BYTES / 4) as u32;

const FORCEWAKE_POLLS: u32 = 100_000;

/// Hardware-shared 64-byte GuC CTB descriptor (`struct guc_ct_buffer_desc`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GucCtBufferDesc {
    /// Offset in dwords of the next dword to be read by receiver.
    pub head: u32,
    /// Offset in dwords of the next dword to be written by sender.
    pub tail: u32,
    /// Error status flags (`0` = `GUC_CTB_STATUS_NO_ERROR`).
    pub status: u32,
    pub reserved: [u32; 13],
}

const _: () = assert!(core::mem::size_of::<GucCtBufferDesc>() == CTB_DESC_BYTES);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtbError {
    Dma(DmaError),
    Ggtt(GgttError),
    Forcewake(ForcewakeError),
    MmioHxg(GucHxgError),
    InvalidActionLen,
    H2gFull,
    ChannelError { h2g_status: u32, g2h_status: u32 },
    Timeout,
    Failure { header: u32, error: u16, hint: u16 },
    MalformedG2h(u32),
}

/// Decoded G2H CTB message (HXG header + payload dwords).
#[derive(Debug, Clone, Copy)]
pub struct G2hMessage {
    pub fence: u16,
    pub msg_type: u32,
    pub len: usize,
    pub dwords: [u32; 16],
}

impl G2hMessage {
    #[inline]
    pub fn action(&self) -> u32 {
        self.dwords[0] & 0xFFFF
    }

    #[inline]
    pub fn data0(&self) -> u32 {
        self.dwords[0] & 0x0FFF_FFFF
    }
}

/// Active H2G + G2H GuC Command Transport Buffer channel.
pub struct GucCtb {
    buf: DmaBuf,
    ggtt_base: u64,
    h2g_tail: u32,
    g2h_head: u32,
    next_fence: u16,
    pub registered_via_self_cfg: bool,
}

impl GucCtb {
    /// Allocate coherent CTB descriptors + H2G/G2H ring buffers, map into GGTT (UC + 1-way coherent),
    /// register with GuC via `SELF_CFG` KLVs + `CONTROL_CTB(ENABLE)` (falling back to `0x4505` if needed).
    pub fn init(
        bar0: &MmioRegion,
        dma: &mut DmaAllocator,
        ggtt: &mut GgttAllocator,
        max_polls: u32,
    ) -> Result<Self, CtbError> {
        let buf = dma
            .alloc_zeroed(CTB_TOTAL_BYTES, PAGE_SIZE)
            .map_err(CtbError::Dma)?;
        clflush_range(buf.ptr(), buf.len());

        let ggtt_base = ggtt
            .map_sysmem(bar0, buf.phys(), buf.len(), PAT_IDX_SYSMEM_UC_COH1)
            .map_err(CtbError::Ggtt)?;

        let h2g_desc_ggtt = ggtt_base + CTB_H2G_DESC_OFF as u64;
        let g2h_desc_ggtt = ggtt_base + CTB_G2H_DESC_OFF as u64;
        let h2g_buf_ggtt = ggtt_base + CTB_H2G_BUF_OFF as u64;
        let g2h_buf_ggtt = ggtt_base + CTB_G2H_BUF_OFF as u64;

        // Primary path for GuC 70 on Xe2/BMG: SELF_CFG KLVs + CONTROL_CTB(ENABLE).
        let self_cfg_res = (|| -> Result<(), GucHxgError> {
            send_self_cfg64(bar0, KLV_H2G_CTB_DESC_ADDR, h2g_desc_ggtt, max_polls)?;
            send_self_cfg64(bar0, KLV_H2G_CTB_ADDR, h2g_buf_ggtt, max_polls)?;
            send_self_cfg32(bar0, KLV_H2G_CTB_SIZE, CTB_H2G_BYTES as u32, max_polls)?;

            send_self_cfg64(bar0, KLV_G2H_CTB_DESC_ADDR, g2h_desc_ggtt, max_polls)?;
            send_self_cfg64(bar0, KLV_G2H_CTB_ADDR, g2h_buf_ggtt, max_polls)?;
            send_self_cfg32(bar0, KLV_G2H_CTB_SIZE, CTB_G2H_BYTES as u32, max_polls)?;

            let ctrl = [GUC_ACTION_HOST2GUC_CONTROL_CTB, GUC_CTB_CONTROL_ENABLE, 0, 0];
            mmio_send_recv(bar0, &ctrl, max_polls)?;
            Ok(())
        })();

        let registered_via_self_cfg = match self_cfg_res {
            Ok(()) => true,
            Err(_self_cfg_err) => {
                // Legacy fallback: XE_GUC_ACTION_REGISTER_GUC_CTB (0x4505) for H2G and G2H.
                let reg_h2g = [
                    XE_GUC_ACTION_REGISTER_GUC_CTB | (GUC_CTB_TYPE_HOST2GUC << 16),
                    h2g_desc_ggtt as u32,
                    h2g_buf_ggtt as u32,
                    CTB_H2G_BYTES as u32,
                ];
                mmio_send_recv(bar0, &reg_h2g, max_polls).map_err(CtbError::MmioHxg)?;
                let reg_g2h = [
                    XE_GUC_ACTION_REGISTER_GUC_CTB | (GUC_CTB_TYPE_GUC2HOST << 16),
                    g2h_desc_ggtt as u32,
                    g2h_buf_ggtt as u32,
                    CTB_G2H_BYTES as u32,
                ];
                mmio_send_recv(bar0, &reg_g2h, max_polls).map_err(CtbError::MmioHxg)?;
                false
            }
        };

        Ok(Self {
            buf,
            ggtt_base,
            h2g_tail: 0,
            g2h_head: 0,
            next_fence: 1,
            registered_via_self_cfg,
        })
    }

    pub const fn ggtt_base(&self) -> u64 {
        self.ggtt_base
    }

    #[inline]
    fn h2g_desc_ptr(&self) -> *mut GucCtBufferDesc {
        unsafe { self.buf.ptr().add(CTB_H2G_DESC_OFF) as *mut GucCtBufferDesc }
    }

    #[inline]
    fn g2h_desc_ptr(&self) -> *mut GucCtBufferDesc {
        unsafe { self.buf.ptr().add(CTB_G2H_DESC_OFF) as *mut GucCtBufferDesc }
    }

    #[inline]
    fn h2g_ring_ptr(&self) -> *mut u32 {
        unsafe { self.buf.ptr().add(CTB_H2G_BUF_OFF) as *mut u32 }
    }

    #[inline]
    fn g2h_ring_ptr(&self) -> *const u32 {
        unsafe { self.buf.ptr().add(CTB_G2H_BUF_OFF) as *const u32 }
    }

    /// Read current `(h2g_head, h2g_tail, h2g_status, g2h_head, g2h_tail, g2h_status)` for diagnostics.
    pub fn snapshot_descs(&self) -> (u32, u32, u32, u32, u32, u32) {
        clflush_range(self.buf.ptr(), CTB_DESC_BYTES * 2);
        unsafe {
            let h = self.h2g_desc_ptr();
            let g = self.g2h_desc_ptr();
            (
                core::ptr::read_volatile(&(*h).head),
                core::ptr::read_volatile(&(*h).tail),
                core::ptr::read_volatile(&(*h).status),
                core::ptr::read_volatile(&(*g).head),
                core::ptr::read_volatile(&(*g).tail),
                core::ptr::read_volatile(&(*g).status),
            )
        }
    }

    /// Check that neither H2G nor G2H descriptor has an error flag set.
    pub fn check_status(&self) -> Result<(), CtbError> {
        let (_, _, hs, _, _, gs) = self.snapshot_descs();
        if hs != 0 || gs != 0 {
            return Err(CtbError::ChannelError {
                h2g_status: hs,
                g2h_status: gs,
            });
        }
        Ok(())
    }

    fn alloc_fence(&mut self) -> u16 {
        let f = self.next_fence;
        self.next_fence = self.next_fence.wrapping_add(1);
        if self.next_fence == 0 {
            self.next_fence = 1;
        }
        f
    }

    /// Write an H2G CTB HXG message (`action[0]` = action + optional data0 in bits 27:16,
    /// `action[1..]` = payload dwords) and ring `GUC_HOST_INTERRUPT`.
    fn write_h2g(
        &mut self,
        bar0: &MmioRegion,
        action: &[u32],
        fence: u16,
        want_response: bool,
    ) -> Result<(), CtbError> {
        if action.is_empty() || action.len() > 255 {
            return Err(CtbError::InvalidActionLen);
        }
        let full_len = (action.len() + 1) as u32; // 1 CTB header DW + action.len() HXG DWs

        clflush_range(self.buf.ptr(), CTB_DESC_BYTES * 2);
        let h2g_status = unsafe { core::ptr::read_volatile(&(*self.h2g_desc_ptr()).status) };
        let g2h_status = unsafe { core::ptr::read_volatile(&(*self.g2h_desc_ptr()).status) };
        if h2g_status != 0 || g2h_status != 0 {
            return Err(CtbError::ChannelError {
                h2g_status,
                g2h_status,
            });
        }

        // Wait briefly for GuC to drain H2G if wrap-around or free space is tight.
        let needs_wrap = self.h2g_tail + full_len > CTB_H2G_DWORDS;
        let mut space_ok = false;
        for _ in 0..100_000u32 {
            clflush_range(self.h2g_desc_ptr() as *const u8, CTB_DESC_BYTES);
            let h2g_head = unsafe { core::ptr::read_volatile(&(*self.h2g_desc_ptr()).head) };
            if needs_wrap {
                // Ensure GuC has moved past the tail end of the ring before zero-padding,
                // and that [0..full_len] is free once we wrap to 0.
                if h2g_head <= self.h2g_tail && h2g_head > full_len {
                    space_ok = true;
                    break;
                }
                // If GuC is completely caught up at h2g_head == h2g_tail, wrapping is safe
                // unless h2g_tail == 0 (already handled by !needs_wrap).
                if h2g_head == self.h2g_tail {
                    space_ok = true;
                    break;
                }
            } else {
                let free = if h2g_head > self.h2g_tail {
                    h2g_head - self.h2g_tail - 1
                } else {
                    (CTB_H2G_DWORDS - self.h2g_tail) + h2g_head - 1
                };
                if full_len <= free {
                    space_ok = true;
                    break;
                }
            }
            core::hint::spin_loop();
        }
        if !space_ok {
            return Err(CtbError::H2gFull);
        }

        // Handle wrap-around by zero-filling (CTB NOPs) to end of ring.
        if needs_wrap {
            let rem = CTB_H2G_DWORDS - self.h2g_tail;
            unsafe {
                let ring = self.h2g_ring_ptr();
                for i in 0..rem {
                    core::ptr::write_volatile(ring.add((self.h2g_tail + i) as usize), 0);
                }
            }
            clflush_range(
                unsafe { self.h2g_ring_ptr().add(self.h2g_tail as usize) as *const u8 },
                (rem as usize) * 4,
            );
            self.h2g_tail = 0;
        }

        let ct_hdr: u32 = ((fence as u32) << 16) | (action.len() as u32);
        let hxg_type = if want_response {
            GUC_HXG_TYPE_REQUEST
        } else {
            GUC_HXG_TYPE_FAST_REQUEST
        };
        let hxg_hdr: u32 = (hxg_type << GUC_HXG_TYPE_SHIFT) | (action[0] & 0x0FFF_FFFF);

        let start = self.h2g_tail as usize;
        unsafe {
            let ring = self.h2g_ring_ptr();
            core::ptr::write_volatile(ring.add(start), ct_hdr);
            core::ptr::write_volatile(ring.add(start + 1), hxg_hdr);
            for (i, &dw) in action[1..].iter().enumerate() {
                core::ptr::write_volatile(ring.add(start + 2 + i), dw);
            }
        }
        clflush_range(
            unsafe { self.h2g_ring_ptr().add(start) as *const u8 },
            (full_len as usize) * 4,
        );

        self.h2g_tail = (self.h2g_tail + full_len) % CTB_H2G_DWORDS;
        unsafe {
            core::ptr::write_volatile(&mut (*self.h2g_desc_ptr()).tail, self.h2g_tail);
        }
        clflush_range(self.h2g_desc_ptr() as *const u8, CTB_DESC_BYTES);

        // Ring GuC host interrupt (caller may or may not hold Forcewake; acquire GT briefly).
        let _fw = ForcewakeGuard::acquire(bar0, ForcewakeDomain::Gt, FORCEWAKE_POLLS)
            .map_err(CtbError::Forcewake)?;
        bar0.write32(GUC_HOST_INTERRUPT, 0);
        let _ = bar0.read32(GUC_HOST_INTERRUPT);
        Ok(())
    }

    /// Send a fire-and-forget `FAST_REQUEST` over H2G CTB.
    pub fn send_fast(&mut self, bar0: &MmioRegion, action: &[u32]) -> Result<(), CtbError> {
        let fence = self.alloc_fence();
        self.write_h2g(bar0, action, fence, false)
    }

    /// Drain any pending asynchronous G2H notifications so the G2H ring cannot fill up.
    pub fn drain_g2h(&mut self) -> usize {
        let mut drained = 0usize;
        while let Ok(Some(_)) = self.poll_g2h() {
            drained += 1;
            if drained >= 64 {
                break;
            }
        }
        drained
    }

    /// Pop one G2H message if available in the G2H ring buffer.
    pub fn poll_g2h(&mut self) -> Result<Option<G2hMessage>, CtbError> {
        // Iteratively skip CTB NOP padding dwords so a long NOP run can never recurse and
        // overflow the bare-metal kernel stack.
        let mut nop_skips = 0u32;
        loop {
            clflush_range(self.g2h_desc_ptr() as *const u8, CTB_DESC_BYTES);
            let (tail, status) = unsafe {
                let g = self.g2h_desc_ptr();
                (
                    core::ptr::read_volatile(&(*g).tail),
                    core::ptr::read_volatile(&(*g).status),
                )
            };
            if status != 0 {
                return Err(CtbError::ChannelError {
                    h2g_status: 0,
                    g2h_status: status,
                });
            }
            if tail >= CTB_G2H_DWORDS {
                return Err(CtbError::MalformedG2h(tail));
            }
            if tail == self.g2h_head {
                return Ok(None);
            }

            let avail = if tail >= self.g2h_head {
                tail - self.g2h_head
            } else {
                (CTB_G2H_DWORDS - self.g2h_head) + tail
            };

            // Flush cache line covering current G2H header dword.
            let hdr_ptr = unsafe { self.g2h_ring_ptr().add(self.g2h_head as usize) };
            clflush_range(hdr_ptr as *const u8, 4);
            let ct_hdr = unsafe { core::ptr::read_volatile(hdr_ptr) };

            let num_dwords = ct_hdr & 0xFF;
            let fence = ((ct_hdr >> 16) & 0xFFFF) as u16;
            let full_len = num_dwords + 1;

            if num_dwords == 0 {
                // NOP padding dword — advance head by 1 and keep reading.
                self.g2h_head = (self.g2h_head + 1) % CTB_G2H_DWORDS;
                unsafe {
                    core::ptr::write_volatile(&mut (*self.g2h_desc_ptr()).head, self.g2h_head);
                }
                clflush_range(self.g2h_desc_ptr() as *const u8, CTB_DESC_BYTES);
                nop_skips += 1;
                if nop_skips >= CTB_G2H_DWORDS {
                    return Ok(None);
                }
                continue;
            }
            if full_len > avail {
                return Err(CtbError::MalformedG2h(ct_hdr));
            }

            let mut dwords = [0u32; 16];
            let copy_len = (num_dwords as usize).min(dwords.len());
            for i in 0..num_dwords {
                let idx = ((self.g2h_head + 1 + i) % CTB_G2H_DWORDS) as usize;
                let p = unsafe { self.g2h_ring_ptr().add(idx) };
                clflush_range(p as *const u8, 4);
                let w = unsafe { core::ptr::read_volatile(p) };
                if (i as usize) < copy_len {
                    dwords[i as usize] = w;
                }
            }

            self.g2h_head = (self.g2h_head + full_len) % CTB_G2H_DWORDS;
            unsafe {
                core::ptr::write_volatile(&mut (*self.g2h_desc_ptr()).head, self.g2h_head);
            }
            clflush_range(self.g2h_desc_ptr() as *const u8, CTB_DESC_BYTES);

            let msg_type = (dwords[0] & GUC_HXG_TYPE_MASK) >> GUC_HXG_TYPE_SHIFT;
            return Ok(Some(G2hMessage {
                fence,
                msg_type,
                len: copy_len,
                dwords,
            }));
        }
    }

    /// Send a synchronous `REQUEST` over H2G CTB and wait for the matching G2H `RESPONSE_SUCCESS`.
    pub fn send_request(
        &mut self,
        bar0: &MmioRegion,
        action: &[u32],
        max_polls: u32,
    ) -> Result<G2hMessage, CtbError> {
        let fence = self.alloc_fence();
        self.write_h2g(bar0, action, fence, true)?;

        for _ in 0..max_polls {
            if let Some(msg) = self.poll_g2h()? {
                if msg.fence == fence && (msg.dwords[0] & GUC_HXG_ORIGIN_GUC) != 0 {
                    match msg.msg_type {
                        GUC_HXG_TYPE_SUCCESS => return Ok(msg),
                        GUC_HXG_TYPE_FAILURE => {
                            let hdr = msg.dwords[0];
                            return Err(CtbError::Failure {
                                header: hdr,
                                error: (hdr & 0xFFFF) as u16,
                                hint: ((hdr >> 16) & 0x0FFF) as u16,
                            });
                        }
                        _ => {}
                    }
                }
            }
            core::hint::spin_loop();
        }
        Err(CtbError::Timeout)
    }

    /// Wait for a GuC-to-Host `EVENT` matching `expected_action` (e.g. `SCHED_CONTEXT_MODE_DONE`).
    pub fn wait_event(
        &mut self,
        expected_action: u32,
        max_polls: u32,
    ) -> Result<G2hMessage, CtbError> {
        for _ in 0..max_polls {
            if let Some(msg) = self.poll_g2h()? {
                if msg.msg_type == GUC_HXG_TYPE_EVENT && msg.action() == expected_action {
                    return Ok(msg);
                }
            }
            core::hint::spin_loop();
        }
        Err(CtbError::Timeout)
    }

    /// Verify live CTB H2G -> G2H round-trip using `XE_GUC_ACTION_UK_LOG_ENABLE_LOGGING` (keep disabled).
    pub fn selftest_roundtrip(
        &mut self,
        bar0: &MmioRegion,
        max_polls: u32,
    ) -> Result<G2hMessage, CtbError> {
        // Payload: [XE_GUC_ACTION_UK_LOG_ENABLE_LOGGING, 0 (logging disabled)].
        self.send_request(bar0, &[XE_GUC_ACTION_UK_LOG_ENABLE_LOGGING, 0], max_polls)
    }
}

/// Send a 32-bit `HOST2GUC_SELF_CFG` KLV over the MMIO HXG mailbox.
pub fn send_self_cfg32(
    bar0: &MmioRegion,
    key: u16,
    val: u32,
    max_polls: u32,
) -> Result<u32, GucHxgError> {
    let req = [
        GUC_ACTION_HOST2GUC_SELF_CFG,
        ((key as u32) << 16) | 1,
        val,
        0,
    ];
    let resp = mmio_send_recv(bar0, &req, max_polls)?;
    Ok(resp[0] & 0x0FFF_FFFF)
}

/// Send a 64-bit `HOST2GUC_SELF_CFG` KLV over the MMIO HXG mailbox.
pub fn send_self_cfg64(
    bar0: &MmioRegion,
    key: u16,
    val: u64,
    max_polls: u32,
) -> Result<u32, GucHxgError> {
    let req = [
        GUC_ACTION_HOST2GUC_SELF_CFG,
        ((key as u32) << 16) | 2,
        val as u32,
        (val >> 32) as u32,
    ];
    let resp = mmio_send_recv(bar0, &req, max_polls)?;
    Ok(resp[0] & 0x0FFF_FFFF)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctb_descriptor_and_constants_match_abi() {
        assert_eq!(core::mem::size_of::<GucCtBufferDesc>(), 64);
        assert_eq!(GUC_ACTION_HOST2GUC_SELF_CFG, 0x0508);
        assert_eq!(GUC_ACTION_HOST2GUC_CONTROL_CTB, 0x4509);
        assert_eq!(XE_GUC_ACTION_REGISTER_GUC_CTB, 0x4505);
        assert_eq!(CTB_H2G_DWORDS, 1024);
        assert_eq!(CTB_G2H_DWORDS, 4096);
    }
}
