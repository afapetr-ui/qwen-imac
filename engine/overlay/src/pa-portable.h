#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
// File identity is sent by the launcher only after it has validated both GGUF digests.
// Inode numbers and modification times are properties of this installation.
static inline bool pa_file_matches(int fd, int part) {
    if (part != 1 && part != 2) return false;
    struct stat st{};
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || fstat(fd, &st) ||
        !S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != getuid() ||
        (st.st_mode & 0777) != 0600 ||
        st.st_size != (part == 1 ? 16161538144LL : 11520258240LL)) return false;
    const char * expected = std::getenv(part == 1 ? "QWEN_PIN_1" : "QWEN_PIN_2");
    char value[192];
    const int n = std::snprintf(value, sizeof(value), "%llu:%llu:%lld:%lld:%lld",
        (unsigned long long) st.st_dev, (unsigned long long) st.st_ino, (long long) st.st_size,
        (long long) st.st_mtimespec.tv_sec*1000000000LL + st.st_mtimespec.tv_nsec,
        (long long) st.st_ctimespec.tv_sec*1000000000LL + st.st_ctimespec.tv_nsec);
    return expected && n > 0 && n < (int)sizeof(value) && std::strcmp(value, expected) == 0;
}
