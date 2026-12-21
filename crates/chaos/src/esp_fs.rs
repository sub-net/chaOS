//! Generic pre-ExitBootServices UEFI ESP file stager (`feature = "esp-fs"`).
//!
//! Each `Module` declares `STAGED_FILES: &[&str]`. `chaOS` loads every present
//! file from the boot ESP into `EfiLoaderData` pages before `ExitBootServices()`
//! so the module can read them directly from physical memory in Ring 0.

use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;
use r_efi::efi;
use r_efi::protocols::{file, loaded_image, simple_file_system};

pub const MAX_STAGED_FILES: usize = 16;

/// File staged into `EfiLoaderData` physical pages before `ExitBootServices()`.
///
/// `ptr` and `len` are kept private so safe code cannot forge invalid slices via [`Self::as_slice`].
#[derive(Clone, Copy)]
pub struct StagedFile {
    pub path: &'static str,
    ptr: *const u8,
    len: usize,
}

impl StagedFile {
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &'static [u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

pub struct StagedFileTable {
    entries: [Option<StagedFile>; MAX_STAGED_FILES],
    count: usize,
}

impl StagedFileTable {
    pub const fn empty() -> Self {
        Self {
            entries: [None; MAX_STAGED_FILES],
            count: 0,
        }
    }

    pub fn get(&self, path: &str) -> Option<&'static [u8]> {
        for f in self.entries.iter().take(self.count).flatten() {
            if f.path == path {
                return Some(f.as_slice());
            }
        }
        None
    }

    pub fn count(&self) -> usize {
        self.count
    }

    fn push(&mut self, file: StagedFile) {
        if self.count < MAX_STAGED_FILES {
            self.entries[self.count] = Some(file);
            self.count += 1;
        }
    }
}

fn str_to_utf16<const N: usize>(s: &str) -> Option<[u16; N]> {
    if N == 0 {
        return None;
    }
    let mut out = [0u16; N];
    let mut i = 0usize;
    for unit in s.encode_utf16() {
        if i + 1 >= N {
            return None;
        }
        out[i] = unit;
        i += 1;
    }
    out[i] = 0;
    Some(out)
}

unsafe fn read_esp_file(
    bs: *mut efi::BootServices,
    root: *mut file::Protocol,
    path: &'static str,
) -> Option<StagedFile> {
    let mut path16 = str_to_utf16::<96>(path)?;
    let mut handle: *mut file::Protocol = ptr::null_mut();

    let status = unsafe {
        ((*root).open)(
            root,
            &mut handle,
            path16.as_mut_ptr(),
            file::MODE_READ,
            0,
        )
    };
    if status != efi::Status::SUCCESS || handle.is_null() {
        return None;
    }

    let mut info_buf = [0u64; 32];
    let mut info_size = size_of::<[u64; 32]>();
    let mut info_guid = file::INFO_ID;
    let status = unsafe {
        ((*handle).get_info)(
            handle,
            &mut info_guid,
            &mut info_size,
            info_buf.as_mut_ptr() as *mut c_void,
        )
    };
    if status != efi::Status::SUCCESS || info_size < size_of::<file::Info>() {
        let _ = unsafe { ((*handle).close)(handle) };
        return None;
    }

    let info = unsafe { core::ptr::read_unaligned(info_buf.as_ptr() as *const file::Info) };
    let Ok(file_size) = usize::try_from(info.file_size) else {
        let _ = unsafe { ((*handle).close)(handle) };
        return None;
    };
    if file_size == 0 {
        let _ = unsafe { ((*handle).close)(handle) };
        return None;
    }

    let pages = file_size.div_ceil(4096);
    let mut addr: efi::PhysicalAddress = 0;
    let status = unsafe {
        ((*bs).allocate_pages)(
            efi::ALLOCATE_ANY_PAGES,
            efi::LOADER_DATA,
            pages,
            &mut addr,
        )
    };
    if status != efi::Status::SUCCESS || addr == 0 {
        let _ = unsafe { ((*handle).close)(handle) };
        return None;
    }

    let mut total_read = 0usize;
    let mut read_ok = true;
    while total_read < file_size {
        let mut chunk_len = file_size - total_read;
        let dst = (addr as *mut u8).wrapping_add(total_read) as *mut c_void;
        let status = unsafe { ((*handle).read)(handle, &mut chunk_len, dst) };
        if status != efi::Status::SUCCESS || chunk_len == 0 {
            read_ok = false;
            break;
        }
        total_read = total_read.saturating_add(chunk_len);
    }
    let _ = unsafe { ((*handle).close)(handle) };

    if !read_ok || total_read != file_size {
        let _ = unsafe { ((*bs).free_pages)(addr, pages) };
        return None;
    }

    Some(StagedFile {
        path,
        ptr: addr as *const u8,
        len: file_size,
    })
}

/// Stage files from the UEFI boot ESP into `LOADER_DATA` pages before `ExitBootServices()`.
///
/// # Safety
/// `image_handle` and `system_table` must be valid UEFI handles before `ExitBootServices()`.
pub unsafe fn stage_files(
    image_handle: efi::Handle,
    system_table: *mut efi::SystemTable,
    paths: &'static [&'static str],
) -> StagedFileTable {
    let mut table = StagedFileTable::empty();
    if paths.is_empty() || system_table.is_null() {
        return table;
    }

    let bs = unsafe { (*system_table).boot_services };
    if bs.is_null() {
        return table;
    }

    let mut li_guid = loaded_image::PROTOCOL_GUID;
    let mut li_iface: *mut c_void = ptr::null_mut();
    if unsafe { ((*bs).handle_protocol)(image_handle, &mut li_guid, &mut li_iface) }
        != efi::Status::SUCCESS
        || li_iface.is_null()
    {
        return table;
    }
    let li = unsafe { &*(li_iface as *const loaded_image::Protocol) };

    let mut sfs_guid = simple_file_system::PROTOCOL_GUID;
    let mut sfs_iface: *mut c_void = ptr::null_mut();
    if unsafe { ((*bs).handle_protocol)(li.device_handle, &mut sfs_guid, &mut sfs_iface) }
        != efi::Status::SUCCESS
        || sfs_iface.is_null()
    {
        return table;
    }
    let sfs = sfs_iface as *mut simple_file_system::Protocol;

    let mut root: *mut file::Protocol = ptr::null_mut();
    if unsafe { ((*sfs).open_volume)(sfs, &mut root) } != efi::Status::SUCCESS || root.is_null() {
        return table;
    }

    for &path in paths.iter().take(MAX_STAGED_FILES) {
        if let Some(f) = unsafe { read_esp_file(bs, root, path) } {
            crate::kprintln!("[esp]  staged {} ({} bytes)", f.path, f.len());
            table.push(f);
        }
    }

    let _ = unsafe { ((*root).close)(root) };
    table
}
