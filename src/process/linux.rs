use std::{
    collections::BTreeSet,
    fs, io,
    mem::MaybeUninit,
    os::unix::process::ExitStatusExt,
    process::ExitStatus,
    sync::atomic::{AtomicBool, Ordering},
};

static SUPERVISING: AtomicBool = AtomicBool::new(false);

/// The single-command CLI exclusively owns its child tree. A subreaper also
/// adopts workers whose launcher used a separate session (as torchrun does).
pub(super) struct ChildScope {
    previous: libc::c_int,
}

impl ChildScope {
    pub(super) fn enter() -> io::Result<Self> {
        if SUPERVISING
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(io::Error::other(
                "a training supervisor is already active in this process",
            ));
        }
        let mut previous = 0;
        let result = (|| {
            if !child_pids()?.is_empty() {
                return Err(io::Error::other(
                    "training supervision requires a process with no other children",
                ));
            }
            // SAFETY: prctl writes one c_int through the live pointer; other arguments are unused.
            cvt(unsafe {
                libc::prctl(
                    libc::PR_GET_CHILD_SUBREAPER,
                    &mut previous as *mut libc::c_int,
                    0,
                    0,
                    0,
                )
            })?;
            // SAFETY: this flag affects only the current CLI process and is restored on Drop.
            cvt(unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) })?;
            Ok(Self { previous })
        })();
        if result.is_err() {
            SUPERVISING.store(false, Ordering::Release);
        }
        result
    }
}

impl Drop for ChildScope {
    fn drop(&mut self) {
        // SAFETY: restore the value obtained from this same process before spawning.
        let _ = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.previous, 0, 0, 0) };
        SUPERVISING.store(false, Ordering::Release);
    }
}

fn cvt(result: libc::c_int) -> io::Result<()> {
    if result == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub(super) fn child_pids() -> io::Result<Vec<libc::pid_t>> {
    let mut children = BTreeSet::new();
    // Children can belong to the spawning thread or be adopted by the group leader.
    for task in fs::read_dir("/proc/self/task")? {
        let path = task?.path().join("children");
        let contents = match fs::read_to_string(path) {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for value in contents.split_whitespace() {
            let pid = value
                .parse::<libc::pid_t>()
                .map_err(|_| io::Error::other("invalid child PID in procfs"))?;
            if pid <= 1 {
                return Err(io::Error::other("invalid child PID in procfs"));
            }
            children.insert(pid);
        }
    }
    Ok(children.into_iter().collect())
}

pub(super) fn exited(pid: libc::pid_t) -> io::Result<bool> {
    let mut info = MaybeUninit::<libc::siginfo_t>::zeroed();
    // SAFETY: pid is an owned, unreaped child; info is a valid output buffer.
    cvt(unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            info.as_mut_ptr(),
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    })?;
    // SAFETY: successful waitid initialized info; Linux zeros si_pid for WNOHANG.
    Ok(unsafe { info.assume_init().si_pid() } != 0)
}

pub(super) fn reap(pid: libc::pid_t) -> io::Result<ExitStatus> {
    let mut status = 0;
    // SAFETY: the caller already observed this owned child exit with WNOWAIT.
    let result = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    if result == pid {
        Ok(ExitStatus::from_raw(status))
    } else if result == -1 {
        Err(io::Error::last_os_error())
    } else {
        Err(io::Error::other("child became non-waitable during reap"))
    }
}

pub(super) fn signal_pid(pid: libc::pid_t, signal: libc::c_int) -> io::Result<()> {
    if pid <= 1 {
        return Err(io::Error::other("refusing to signal an invalid child PID"));
    }
    // SAFETY: only direct, unreaped children are passed here, so their PID cannot be reused.
    let result = unsafe { libc::kill(pid, signal) };
    if result == -1 && io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn signal_group(leader: libc::pid_t, signal: libc::c_int) -> io::Result<()> {
    // SAFETY: getpgrp has no arguments or memory preconditions.
    if leader <= 1 || leader == unsafe { libc::getpgrp() } {
        return Err(io::Error::other(
            "refusing to signal the watcher's process group",
        ));
    }
    // SAFETY: process_group(0) made this owned child the leader. It remains
    // unreaped until all signaling is complete, preventing numeric PGID reuse.
    let result = unsafe { libc::kill(-leader, signal) };
    if result == -1 && io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH) {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn process_group(pid: libc::pid_t) -> io::Result<libc::pid_t> {
    // SAFETY: querying an owned child's process group is a read-only operation.
    let group = unsafe { libc::getpgid(pid) };
    if group == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(group)
    }
}
