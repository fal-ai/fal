/* Makes gethostname() answer with $SANDBOX_HOSTNAME, for one process tree.
 * Claude Code names the machine in claude.ai/code after the hostname, which
 * on a runner is a UUID. Loaded with LD_PRELOAD, so the container is untouched. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

int gethostname(char *name, size_t len) {
    const char *host = getenv("SANDBOX_HOSTNAME");
    struct utsname real;
    if (host == NULL || *host == '\0') {
        /* A child that lost the variable keeps the real name. */
        if (syscall(SYS_uname, &real) != 0)
            return -1;
        host = real.nodename;
    }
    if (strlen(host) >= len) {
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(name, host);
    return 0;
}
