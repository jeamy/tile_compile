#pragma once
// Files and sockets of the backend are no business of the programs it starts. A runner that inherited the
// listening socket would keep the port taken after the backend has ended, until the run is over.
#ifndef _WIN32

#include <algorithm>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif

/// Upper bound for the loops below, where the kernel has no close_range.
inline int descriptor_limit() {
    rlimit limit{};
    if (getrlimit(RLIMIT_NOFILE, &limit) != 0) return 1024;
    return static_cast<int>(std::min<rlim_t>(limit.rlim_cur, 65536));
}

/// For the child between fork and exec: closes everything but stdin, stdout and stderr. Only calls that
/// are allowed there.
inline void close_inherited_descriptors() {
#if defined(__linux__) && defined(SYS_close_range)
    if (syscall(SYS_close_range, 3U, ~0U, 0U) == 0) return;
#endif
    for (int fd = 3, end = descriptor_limit(); fd < end; ++fd) close(fd);
}

/// For the backend before a posix_spawn, which has no step in the child: nothing open now is passed on.
inline void keep_descriptors_private() {
#if defined(__linux__) && defined(SYS_close_range)
    constexpr unsigned kCloseOnExec = 1U << 2;  // CLOSE_RANGE_CLOEXEC
    if (syscall(SYS_close_range, 3U, ~0U, kCloseOnExec) == 0) return;
#endif
    for (int fd = 3, end = descriptor_limit(); fd < end; ++fd) {
        const int flags = fcntl(fd, F_GETFD);
        if (flags >= 0) fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    }
}

#endif  // _WIN32
