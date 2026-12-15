// Minimal user-space IP sampler: runs a command with an inherited cpu-clock sampling event
// and prints "pid ip" for every sample. usage: psamp <period_us> <out> cmd args...
#define _GNU_SOURCE
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <signal.h>
#include <errno.h>

#define PAGES 64
#define MAXCPU 64
int main(int argc, char **argv) {
	struct perf_event_attr a = {0};
	a.size = sizeof(a);
	a.type = PERF_TYPE_SOFTWARE;
	a.config = PERF_COUNT_SW_TASK_CLOCK;
	a.sample_period = atoi(argv[1]) * 1000ULL;
	a.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_TID;
	a.exclude_kernel = 1;
	a.exclude_hv = 1;
	a.inherit = 1;
	a.disabled = 1;
	a.enable_on_exec = 1;
	a.task = 1;
	a.comm = 1;
	int go[2];
	pipe(go);
	int attach = argc > 4 && strcmp(argv[3], "-p") == 0;
	pid_t child = attach ? atoi(argv[4]) : fork();
	if (attach) { a.inherit = 0; a.disabled = 0; a.enable_on_exec = 0; }
	if (!attach && child == 0) {
		char c;
		close(go[1]);
		read(go[0], &c, 1);
		execvp(argv[3], argv + 3);
		_exit(127);
	}
	int ncpu = attach ? 1 : sysconf(_SC_NPROCESSORS_CONF);
	long psz = sysconf(_SC_PAGESIZE);
	size_t len = (PAGES + 1) * psz;
	struct perf_event_mmap_page *mps[MAXCPU];
	for (int c = 0; c < ncpu; c++) {
		int fd = syscall(SYS_perf_event_open, &a, child, attach ? -1 : c, -1, 0);
		if (fd < 0) { perror("perf_event_open"); return 1; }
		mps[c] = mmap(0, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (mps[c] == MAP_FAILED) { perror("mmap"); return 1; }
	}
	FILE *out = fopen(argv[2], "w");
	close(go[0]);
	if (!attach) write(go[1], "x", 1);
	close(go[1]);
	uint64_t dsz = PAGES * psz;
	int status, done = 0;
	for (;;) {
	for (int c = 0; c < ncpu; c++) {
		struct perf_event_mmap_page *mp = mps[c];
		uint8_t *data = (uint8_t *)mp + psz;
		uint64_t head = __atomic_load_n(&mp->data_head, __ATOMIC_ACQUIRE);
		uint64_t tail = mp->data_tail;
		while (tail < head) {
			struct perf_event_header h;
			uint8_t buf[512];
			for (size_t i = 0; i < sizeof(h); i++) ((uint8_t *)&h)[i] = data[(tail + i) % dsz];
			for (size_t i = 0; i < h.size && i < sizeof(buf); i++) buf[i] = data[(tail + i) % dsz];
			if (h.type == PERF_RECORD_SAMPLE) {
				uint64_t ip = *(uint64_t *)(buf + 8);
				uint32_t pid = *(uint32_t *)(buf + 16), tid = *(uint32_t *)(buf + 20);
				fprintf(out, "S %u %u %lx\n", pid, tid, ip);
			} else if (h.type == PERF_RECORD_COMM) {
				uint32_t pid = *(uint32_t *)(buf + 8);
				fprintf(out, "C %u %s\n", pid, (char *)(buf + 16));
			} else if (h.type == PERF_RECORD_LOST) {
				fprintf(out, "L %lu\n", *(uint64_t *)(buf + 16));
			}
			tail += h.size;
		}
		__atomic_store_n(&mp->data_tail, tail, __ATOMIC_RELEASE);
	}
		if (done) break;
		if (attach) { char pp[64]; snprintf(pp, sizeof pp, "/proc/%d/stat", child); FILE *f = fopen(pp, "r"); char st = 'X'; if (f) { fscanf(f, "%*d %*s %c", &st); fclose(f); } if (st == 'X' || st == 'Z') { done = 1; status = 0; } }
		else if (waitpid(child, &status, WNOHANG) == child) { done = 1; continue; }
		usleep(2000);
	}
	fclose(out);
	return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}
