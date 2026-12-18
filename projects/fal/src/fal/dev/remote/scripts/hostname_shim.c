/* Makes gethostname() answer with $SANDBOX_HOSTNAME, for one process.
 * Claude Code names the machine in claude.ai/code after the hostname, which
 * on a runner is a UUID. Loaded with LD_PRELOAD, so the container is untouched.
 *
 * The constructor copies the name, then removes both variables, so processes
 * claude starts (shell commands, torch.distributed, MPI) see the real hostname
 * and never load this file again. A running claude does not need it, but each
 * restart of claude does. */
#define _GNU_SOURCE
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>

static char sandbox_name[256];

__attribute__((constructor)) static void sandbox_hostname_init(void) {
    const char *host = getenv("SANDBOX_HOSTNAME");
    if (host != NULL && *host != '\0' && strlen(host) < sizeof(sandbox_name))
        strcpy(sandbox_name, host);
    unsetenv("SANDBOX_HOSTNAME");
    unsetenv("LD_PRELOAD");
}

int gethostname(char *name, size_t len) {
    const char *host = sandbox_name;
    struct utsname real;
    if (*host == '\0') {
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
