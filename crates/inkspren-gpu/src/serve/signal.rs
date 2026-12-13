//! POSIX signal watcher (`SIGINT` and `SIGTERM`) for save-on-stop (`--parking-store`).
//!
//! The first signal wakes the server's stop flag via a self-pipe so it can flush pending
//! checkpoints to the store. A second signal terminates immediately via `_exit(130)`.

use std::io;
use std::os::unix::io::RawFd;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

static STOP_COUNT: AtomicUsize = AtomicUsize::new(0);
static WAKE_FD: AtomicI32 = AtomicI32::new(-1);

extern "C" fn handle_stop(_sig: libc::c_int) {
    if STOP_COUNT.fetch_add(1, Ordering::SeqCst) >= 1 {
        // SAFETY: async-signal-safe immediate exit on second SIGINT/SIGTERM.
        unsafe { libc::_exit(130) };
    }
    let fd = WAKE_FD.load(Ordering::Relaxed);
    if fd >= 0 {
        let byte = 1u8;
        // SAFETY: `write` on a non-blocking pipe fd is async-signal-safe.
        unsafe {
            let _ = libc::write(fd, (&byte as *const u8).cast::<libc::c_void>(), 1);
        }
    }
}

fn install_handler(sig: libc::c_int) -> io::Result<libc::sigaction> {
    // SAFETY: zero-initialized `sigaction` with valid handler and flags.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handle_stop as *const () as usize;
        libc::sigemptyset(&mut action.sa_mask);
        action.sa_flags = libc::SA_RESTART;
        let mut old: libc::sigaction = std::mem::zeroed();
        if libc::sigaction(sig, &action, &mut old) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(old)
    }
}

pub(super) struct StopGuard {
    write_fd: RawFd,
    old_int: libc::sigaction,
    old_term: libc::sigaction,
    watcher: Option<JoinHandle<()>>,
}

impl StopGuard {
    pub(super) fn install(stop: inkspren_serve::Stop) -> io::Result<Self> {
        let mut fds = [-1 as RawFd; 2];
        // SAFETY: `fds` is a valid 2-element array for `pipe2`.
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let read_fd = fds[0];
        let write_fd = fds[1];
        // SAFETY: `write_fd` is a valid pipe fd; set O_NONBLOCK so the signal handler never blocks.
        let flags = unsafe { libc::fcntl(write_fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(write_fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } != 0 {
            let err = io::Error::last_os_error();
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
            }
            return Err(err);
        }

        STOP_COUNT.store(0, Ordering::SeqCst);
        WAKE_FD.store(write_fd, Ordering::Release);

        let old_int = match install_handler(libc::SIGINT) {
            Ok(old) => old,
            Err(err) => {
                WAKE_FD.store(-1, Ordering::Release);
                unsafe {
                    libc::close(read_fd);
                    libc::close(write_fd);
                }
                return Err(err);
            }
        };
        let old_term = match install_handler(libc::SIGTERM) {
            Ok(old) => old,
            Err(err) => {
                unsafe {
                    libc::sigaction(libc::SIGINT, &old_int, std::ptr::null_mut());
                    WAKE_FD.store(-1, Ordering::Release);
                    libc::close(read_fd);
                    libc::close(write_fd);
                }
                return Err(err);
            }
        };

        let watcher = thread::Builder::new()
            .name("inkling-signal".into())
            .spawn(move || {
                let mut buf = [0u8; 16];
                loop {
                    // SAFETY: `read_fd` is owned exclusively by this thread until close.
                    let n = unsafe {
                        libc::read(read_fd, buf.as_mut_ptr().cast::<libc::c_void>(), buf.len())
                    };
                    if n > 0 {
                        stop.trigger();
                    } else if n == 0 {
                        break;
                    } else {
                        let err = io::Error::last_os_error();
                        if err.kind() != io::ErrorKind::Interrupted {
                            break;
                        }
                    }
                }
                // SAFETY: `read_fd` is no longer used.
                unsafe {
                    libc::close(read_fd);
                }
            })
            .inspect_err(|_| unsafe {
                libc::sigaction(libc::SIGTERM, &old_term, std::ptr::null_mut());
                libc::sigaction(libc::SIGINT, &old_int, std::ptr::null_mut());
                WAKE_FD.store(-1, Ordering::Release);
                libc::close(read_fd);
                libc::close(write_fd);
            })?;

        Ok(Self {
            write_fd,
            old_int,
            old_term,
            watcher: Some(watcher),
        })
    }
}

impl Drop for StopGuard {
    fn drop(&mut self) {
        // SAFETY: restoring previously saved `sigaction` structs and closing our write pipe fd.
        unsafe {
            libc::sigaction(libc::SIGINT, &self.old_int, std::ptr::null_mut());
            libc::sigaction(libc::SIGTERM, &self.old_term, std::ptr::null_mut());
            WAKE_FD.store(-1, Ordering::Release);
            libc::close(self.write_fd);
        }
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }
}
