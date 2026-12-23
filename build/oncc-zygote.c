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
// exit() (a signal, _exit) is waited for. When stdin closes, nobody waits for an answer any more: the caller's time
// limit has passed, or the caller is gone. The parent then kills its child, which may hang, and ends too.
//
// ONCC_ZYGOTE_WARM names a directory with those inputs for one run ahead: before it parks, the tool runs its own main()
// there. What it sets up once per process is then in every fork, which each had to do for itself. That run is held in
// its thread at the first file it removes: its output is written by then, and the end of main() would take LLVM's
// tables down for good. That thread, and the worker threads the tool starts in that run, are in no fork. A run that
// ends in any other way ends the process: the caller parks the tool without it.
//
// applegpu-nt gives each function it compiles an ID, and its back-end library makes that ID by compiling the function
// once more. The IDs go into the lookup tables of Apple's pipeline archives, which nothing here reads. The functions
// that make them are optional: for a library without them the tool takes a digest instead. So dlsym does not find them
// here. The compiled code and all else the generator reads stay the same.
//
// ONCC_ZYGOTE_TRACE=1 logs file accesses with a timestamp to stderr: every one when nothing is parked
// (ONCC_ZYGOTE_PARK unset, to find where a tool should park), else those of each request.
#include <crt_externs.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <poll.h>
#include <pthread.h>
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

static int state;  // 0: not parked yet, 1: running a request (child), 2: running ahead (warm)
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

static pthread_mutex_t warm_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t warm_end = PTHREAD_COND_INITIALIZER;
static int warm_done;

// The run ahead has written its output: its thread stays here.
__attribute__((noreturn)) static void hold(void)
{
	pthread_mutex_lock(&warm_lock);
	warm_done = 1;
	pthread_cond_signal(&warm_end);
	pthread_mutex_unlock(&warm_lock);
	for (;;)
		pause();
}

static void *warm_main(void *entry)
{
	((int (*)(int, char **, char **, char **))entry)(*_NSGetArgc(), *_NSGetArgv(), *_NSGetEnviron(), NULL);
	_exit(FAILED);
}

// Runs the tool's main() in DIR, which is its TMPDIR too, up to hold(). Its output goes nowhere.
static void warm(const char *dir)
{
	const struct mach_header_64 *image = (const struct mach_header_64 *)_dyld_get_image_header(0);
	const struct load_command *command = (const struct load_command *)(image + 1);
	void *entry = NULL;
	for (uint32_t i = 0; i < image->ncmds; i++) {
		if (command->cmd == LC_MAIN)
			entry = (char *)image + ((const struct entry_point_command *)command)->entryoff;
		command = (const struct load_command *)((const char *)command + command->cmdsize);
	}
	char cwd[PATH_MAX], temp[PATH_MAX];
	const char *t = getenv("TMPDIR");
	int out = dup(1), err = dup(2), null = open("/dev/null", O_RDWR);
	if (!entry || !getcwd(cwd, sizeof cwd) || (t && strlcpy(temp, t, sizeof temp) >= sizeof temp) || chdir(dir) ||
	    setenv("TMPDIR", dir, 1) || out < 0 || err < 0 || dup2(null, 1) < 0 || dup2(null, 2) < 0)
		_exit(FAILED);
	pthread_attr_t attr;
	pthread_t thread;
	pthread_attr_init(&attr);
	pthread_attr_setstacksize(&attr, 8 << 20);  // as the main thread's
	state = 2;
	if (pthread_create(&thread, &attr, warm_main, entry))
		_exit(FAILED);
	pthread_attr_destroy(&attr);
	const struct timespec limit = {.tv_sec = 30};  // from now, whatever is done to the clock meanwhile
	pthread_mutex_lock(&warm_lock);
	while (!warm_done)
		if (pthread_cond_timedwait_relative_np(&warm_end, &warm_lock, &limit) == ETIMEDOUT)
			_exit(FAILED);
	pthread_mutex_unlock(&warm_lock);
	state = 0;
	if (chdir(cwd) || (t ? setenv("TMPDIR", temp, 1) : unsetenv("TMPDIR")) || dup2(out, 1) < 0 || dup2(err, 2) < 0)
		_exit(FAILED);
	close(out);
	close(err);
	close(null);
}

// Waits up to MS (-1: without end) until the status pipe FD has something, or its end. When stdin closes first, the
// request's child PID and this process end here.
static int wait_for(int fd, pid_t pid, int ms)
{
	struct pollfd on[2] = {{.fd = fd, .events = POLLIN}, {.fd = 0}};  // 0: only its end is of interest
	int n;
	while ((n = poll(on, 2, ms)) < 0 && errno == EINTR)
		;
	if (n < 0 || (on[1].revents && !on[0].revents)) {
		kill(pid, SIGKILL);
		_exit(0);
	}
	return n;
}

// The exit status of a request's child: 4 bytes on FD from its exit(), or how it ended without.
static int status_of(pid_t pid, int fd)
{
	int st = 0;
	size_t got = 0;
	while (got < sizeof st) {
		wait_for(fd, pid, -1);
		ssize_t r = read(fd, (char *)&st + got, sizeof st - got);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			break;
		got += (size_t)r;
	}
	if (got == sizeof st)  // answered now, reaped later
		return st & 0xff;
	pid_t p;
	while (!(p = waitpid(pid, &st, WNOHANG)) || (p < 0 && errno == EINTR))
		wait_for(-1, pid, 2);
	return p < 0 ? FAILED : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// Parks the process. Returns only in a child, in the request's directory.
static void serve(void)
{
	const char *err = getenv("ONCC_ZYGOTE_ERR"), *ahead = getenv("ONCC_ZYGOTE_WARM");
	signal(SIGPIPE, SIG_IGN);
	if (ahead && *ahead)
		warm(ahead);
	answer(1, -1);  // "rc -1": loaded and parked
	for (;;) {
		char dir[PATH_MAX];
		while (waitpid(-1, NULL, WNOHANG) > 0)  // children answered from their status, now gone
			;
		if (line(0, dir, sizeof dir))
			_exit(0);
		int sp[2], rc = FAILED;  // the child's exit status goes through the pipe
		if (pipe(sp)) {
			answer(1, rc);
			continue;
		}
		pid_t pid = fcntl(sp[0], F_SETFD, FD_CLOEXEC) || fcntl(sp[1], F_SETFD, FD_CLOEXEC) ? -1 : fork();
		if (pid == 0) {
			state = 1;
			close(sp[0]);
			status_fd = sp[1];
			status_pid = getpid();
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
		close(sp[1]);
		if (pid > 0)
			rc = status_of(pid, sp[0]);
		close(sp[0]);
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
	if (state == 2)
		_exit(FAILED);
	exit(status);
}

static int z_unlink(const char *path)
{
	check("unlink", path);
	if (state == 2)
		hold();
	return unlink(path);
}

static void *z_dlsym(void *handle, const char *name)
{
	static const char get[] = "AIRNTGet", id[] = "FunctionId";
	size_t n = name ? strlen(name) : 0;
	if (n >= sizeof get + sizeof id - 2 && !strncmp(name, get, sizeof get - 1) && !strcmp(name + n - (sizeof id - 1), id))
		return NULL;
	__attribute__((musttail)) return dlsym(handle, name);  // dlsym still sees its caller, which RTLD_NEXT is about
}

DYLD_INTERPOSE(z_open, open)
DYLD_INTERPOSE(z_dlsym, dlsym)
DYLD_INTERPOSE(z_exit, exit)
DYLD_INTERPOSE(z_unlink, unlink)
DYLD_INTERPOSE(z_access, access)
DYLD_INTERPOSE(z_stat, stat)
DYLD_INTERPOSE(z_lstat, lstat)
DYLD_INTERPOSE(z_fopen, fopen)
DYLD_INTERPOSE(z_realpath, realpath)
DYLD_INTERPOSE(z_getcwd, getcwd)
