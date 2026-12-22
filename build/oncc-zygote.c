// oncc: keep one of Apple's Metal tools (applegpu-nt, metallib) loaded and run it once per request in a fork.
//
// Injected (DYLD_INSERT_LIBRARIES) into a tool started with fixed, relative file arguments. The tool starts as
// usual: dyld, its plugins, argument parsing. Its first access to a file named in ONCC_ZYGOTE_PARK (the request's
// inputs, colon separated) parks it: it reads one request directory per line on stdin, forks, and the child changes
// to that directory and carries on from the parked call, so the tool's own code runs every request, as a new process
// in that directory would. The parent answers "rc N" per request on stdout. The child's stdin and stdout are
// /dev/null and its stderr is ONCC_ZYGOTE_ERR in the request directory.
//
// A child's exit() hands its exit status to the parent on a pipe, then ends at once: stdio flushed, no atexit
// handlers or static destructors (the tools have written their outputs by then). The parent answers as soon as it has
// the status and reaps the child later, so a request does not wait for the tool's teardown. A child that ends without
// exit() (a signal, _exit) is waited for.
//
// ONCC_ZYGOTE_TRACE=1 logs file accesses with a timestamp to stderr: every one when nothing is parked
// (ONCC_ZYGOTE_PARK unset, to find where a tool should park), else those of each request.
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DYLD_INTERPOSE(replacement, replacee)                                                                   \
	__attribute__((used)) static struct {                                                                   \
		const void *replacement;                                                                        \
		const void *replacee;                                                                           \
	} interpose_##replacee __attribute__((section("__DATA,__interpose"))) = {(const void *)&replacement,   \
										 (const void *)&replacee};

static int state;  // 0: not parked yet, 1: running a request (child)
static int status_fd = -1;  // in a request's child: where exit() hands its status to the parent
static pid_t status_pid;    // that child: a process it forks does not answer for it
// A request that failed here rather than in the tool (fork, chdir, redirection): above 128, like a signal, so the
// caller retries it instead of refusing the pipeline.
#define FAILED 254

static int listed(const char *path)
{
	const char *list = getenv("ONCC_ZYGOTE_PARK");
	if (!list || !path)
		return 0;
	size_t n = strlen(path);
	for (const char *p = list; *p;) {
		const char *e = strchr(p, ':');
		size_t len = e ? (size_t)(e - p) : strlen(p);
		if (len == n && !strncmp(p, path, n))
			return 1;
		if (!e)
			break;
		p = e + 1;
	}
	return 0;
}

static int line(int fd, char *buf, size_t cap)
{
	size_t n = 0;
	for (;;) {
		char c;
		ssize_t r = read(fd, &c, 1);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return -1;
		if (c == '\n')
			break;
		if (n + 1 >= cap)
			return -1;
		buf[n++] = c;
	}
	buf[n] = 0;
	return 0;
}

static void answer(int fd, int rc)
{
	char text[32];
	int n = snprintf(text, sizeof text, "rc %d\n", rc);
	while (n > 0) {
		ssize_t w = write(fd, text, (size_t)n);
		if (w < 0 && errno == EINTR)
			continue;
		if (w <= 0)
			_exit(0);
		n -= (int)w;
	}
}

// Parks the process. Returns only in a child, in the request's directory.
static void serve(void)
{
	const char *err = getenv("ONCC_ZYGOTE_ERR");
	signal(SIGPIPE, SIG_IGN);
	answer(1, -1);  // "rc -1": loaded and parked
	for (;;) {
		char dir[PATH_MAX];
		while (waitpid(-1, NULL, WNOHANG) > 0)  // children answered from their status, now gone
			;
		if (line(0, dir, sizeof dir))
			_exit(0);
		// The child's exit status: 4 bytes from its exit(), else end of file when it ends.
		int sp[2];
		if (pipe(sp))
			sp[0] = sp[1] = -1;
		else if (fcntl(sp[0], F_SETFD, FD_CLOEXEC) || fcntl(sp[1], F_SETFD, FD_CLOEXEC)) {
			close(sp[0]);
			close(sp[1]);
			sp[0] = sp[1] = -1;
		}
		pid_t pid = fork();
		if (pid == 0) {
			state = 1;
			if (sp[1] >= 0) {
				close(sp[0]);
				status_fd = sp[1];
				status_pid = getpid();
			}
			if (chdir(dir))
				_exit(FAILED);
			int null = open("/dev/null", O_RDWR);
			if (null < 0 || dup2(null, 0) < 0 || dup2(null, 1) < 0)
				_exit(FAILED);
			if (null > 1)
				close(null);
			if (err && *err) {
				int fd = open(err, O_WRONLY | O_CREAT | O_TRUNC, 0600);
				if (fd < 0 || dup2(fd, 2) < 0)
					_exit(FAILED);
				if (fd > 2)
					close(fd);
			}
			return;
		}
		if (sp[1] >= 0)
			close(sp[1]);
		if (sp[0] >= 0) {
			int st = 0;
			size_t got = 0;
			while (pid > 0 && got < sizeof st) {
				ssize_t r = read(sp[0], (char *)&st + got, sizeof st - got);
				if (r < 0 && errno == EINTR)
					continue;
				if (r <= 0)
					break;
				got += (size_t)r;
			}
			close(sp[0]);
			if (got == sizeof st) {  // exit(): answered now, reaped later
				answer(1, st & 0xff);
				continue;
			}
		}
		int status = 0, rc;
		if (pid < 0) {
			rc = FAILED;
		} else {
			while (waitpid(pid, &status, 0) < 0)
				if (errno != EINTR) {
					status = -1;
					break;
				}
			rc = status == -1 ? FAILED : WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
		}
		answer(1, rc);
	}
}

static void check(const char *what, const char *path)
{
	if (getenv("ONCC_ZYGOTE_TRACE") && (state || !getenv("ONCC_ZYGOTE_PARK"))) {
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		fprintf(stderr, "oncc-zygote: %ld.%06ld %s %s\n", (long)ts.tv_sec, ts.tv_nsec / 1000, what, path ? path : "(null)");
	}
	if (state)
		return;
	if (listed(path))
		serve();
}

static int z_open(const char *path, int flags, ...)
{
	int mode = 0;
	if (flags & O_CREAT) {
		va_list ap;
		va_start(ap, flags);
		mode = va_arg(ap, int);
		va_end(ap);
	}
	check("open", path);
	return open(path, flags, mode);
}

static int z_access(const char *path, int how)
{
	check("access", path);
	return access(path, how);
}

static int z_stat(const char *path, struct stat *st)
{
	check("stat", path);
	return stat(path, st);
}

static int z_lstat(const char *path, struct stat *st)
{
	check("lstat", path);
	return lstat(path, st);
}

static FILE *z_fopen(const char *path, const char *mode)
{
	check("fopen", path);
	return fopen(path, mode);
}

static char *z_realpath(const char *path, char *out)
{
	check("realpath", path);
	return realpath(path, out);
}

static char *z_getcwd(char *buf, size_t size)
{
	check("getcwd", "");
	return getcwd(buf, size);
}

// In a request's child: the status to the parent, then the end, without atexit handlers or static destructors.
__attribute__((noreturn)) static void z_exit(int status)
{
	if (state && status_fd >= 0 && getpid() == status_pid) {
		fflush(NULL);
		ssize_t w;
		do
			w = write(status_fd, &status, sizeof status);
		while (w < 0 && errno == EINTR);
		_exit(status);
	}
	exit(status);
}

DYLD_INTERPOSE(z_open, open)
DYLD_INTERPOSE(z_exit, exit)
DYLD_INTERPOSE(z_access, access)
DYLD_INTERPOSE(z_stat, stat)
DYLD_INTERPOSE(z_lstat, lstat)
DYLD_INTERPOSE(z_fopen, fopen)
DYLD_INTERPOSE(z_realpath, realpath)
DYLD_INTERPOSE(z_getcwd, getcwd)
