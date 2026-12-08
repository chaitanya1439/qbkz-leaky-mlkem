#include <stdint.h>
#include <stddef.h>
#include <fcntl.h>
#include <unistd.h>
void randombytes(uint8_t *out, size_t outlen) {
    int fd = open("/dev/urandom", O_RDONLY);
    size_t done = 0;
    while (done < outlen) {
        ssize_t r = read(fd, out + done, outlen - done);
        if (r <= 0) break;
        done += (size_t)r;
    }
    if (fd >= 0) close(fd);
}
void PQCLEAN_randombytes(uint8_t *out, size_t outlen) { randombytes(out, outlen); }
