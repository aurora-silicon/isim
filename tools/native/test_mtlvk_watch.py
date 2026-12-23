"""mtlvk-watch.sh: a phone gets a new mtlvk when the one it has ends (a GPU reset, a crash), and only while it runs. The
real build.sh and isim run against a stand-in Darling and a stand-in mtlvk (a small C program that ends when it is told to).
Nothing here needs a GPU or a phone. Everything runs in process namespaces of its own, but for the suspended phone: the
freezer is systemd's, so that one is skipped where no user manager runs."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
APART = ["unshare", "-rmpf", "--mount-proc"]
NAMESPACES = subprocess.run([*APART, "true"], capture_output=True).returncode == 0
MANAGER = os.path.exists(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}") + "/systemd/private")

# mtlvk SOCKET: each start adds a line to SOCKET.starts and takes the next letter of SOCKET.plan: r refuses (ends before it
# listens), l listens, then ends as after a lost GPU, s stays until SIGTERM and leaves its socket behind, as mtlvk does
MTLVK = r"""
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
static void term(int s) { (void) s; _exit(0); }
int main(int argc, char** argv) {
	char name[200], plan[64] = "";
	int n = 0, c;
	if (argc < 2) return 9;
	signal(SIGTERM, term);
	snprintf(name, sizeof(name), "%s.starts", argv[1]);
	FILE* f = fopen(name, "a+");
	rewind(f);
	while ((c = fgetc(f)) != EOF) n += c == '\n';
	fprintf(f, "%d parent %d cache %s mark %s\n", getpid(), getppid(), getenv("MTLVK_CACHE_ROOT"), getenv("MARK"));
	fclose(f);
	snprintf(name, sizeof(name), "%s.plan", argv[1]);
	if ((f = fopen(name, "r"))) { if (!fgets(plan, sizeof(plan), f)) *plan = 0; fclose(f); }
	const char what = n < (int) strcspn(plan, "\n") ? plan[n] : 's';
	fprintf(stderr, "stand-in mtlvk: start %d, plan %c\n", n + 1, what);
	if (what == 'r') return 1;
	struct sockaddr_un a = { .sun_family = AF_UNIX };
	snprintf(a.sun_path, sizeof(a.sun_path), "%s", argv[1]);
	unlink(argv[1]);
	const int s = socket(AF_UNIX, SOCK_STREAM, 0);
	if (bind(s, (struct sockaddr*) &a, sizeof(a)) || listen(s, 8)) return 8;
	if (what == 'l') { usleep(150000); return 3; }
	for (;;) pause();
}
"""

# Darling's launcher: `shell` runs the phone (a process that looks like the prefix's darlingserver) until that ends, and
# `shutdown` returns while the server is still ending, as the real one does. With WORK/dies, mtlvk ends in between
DARLING = r"""#!/bin/bash
W=$ISIM_WORK
case $1 in
shell)
	[ ! -e "$W/slow" ] || sleep 1.5
	(exec -a darlingserver python3 "$W/dprefix") & s=$!
	echo $s > "$W/server"
	dev=${2#/Volumes/SystemRoot}; dev=${dev%/boot.sh}
	mkdir -p "$dev/data/var/log"
	echo "Dismissing boot logo" > "$dev/data/var/log/com.apple.backboardd.log"
	touch "$dev/simfb.ring"
	wait $s ;;
shutdown)
	[ -e "$W/server" ] || exit 1
	if [ -e "$W/dies" ]; then read -r p _ < "$W/run/mtlvk.pid"; kill -9 "$p"; sleep 1.5; fi
	s=$(cat "$W/server"); rm "$W/server"
	{ sleep 0.4; kill "$s"; } > /dev/null 2>&1 & ;;
--bind-dev) ;;
*) exit 2 ;;
esac
"""

# what the tests are written with. Each work dir w1, w2 is a phone of its own
WORDS = r"""
set -u
T=$1
export ISIM_ANY_ARCH=1 ISIM_MTLVK_BIN=$T/mtlvk ISIM_AT_LOGIN=0 MARK=boot
n() { ISIM_WORK=$T/$1 bash "$T/isim/tools/native/build.sh" "${@:2}"; }
isim() { ISIM_WORK=$T/$1 MARK=isim bash "$T/isim/tools/native/isim" "${@:2}"; }
boot() { n "$1" boot > "$T/$1.boot" 2>&1 || { echo "boot failed: $(tail -1 "$T/$1.boot")"; return 1; }; }
stop() { n "$1" shutdown > "$T/$1.stop" 2>&1 || { echo "stop failed: $(tail -1 "$T/$1.stop")"; return 1; }; }
dev() { echo "$T/$1/devices/iphone"; }
starts() { cat "$(dev "$1")/mtlvk.sock.starts" 2> /dev/null | wc -l; }
pid() { local p=; read -r p _ 2> /dev/null < "$T/$1/run/mtlvk.pid"; echo "$p"; }
watch() { local p=; read -r p _ 2> /dev/null < "$T/$1/run/mtlvk-watch.pid"; echo "$p"; }
runs() { [ -n "$1" ] && [ -e "/proc/$1/exe" ]; }                 # not one that has ended and waits for its parent
up() { local p; p=$(pid "$1"); runs "$p" && [ -S "$(dev "$1")/mtlvk.sock" ] && [ "$(readlink "/proc/$p/exe")" = "$T/mtlvk" ]; }
until_() { local i; for ((i = 0; i < ${TRIES:-600}; i++)); do "$@" && return 0; $REAL_SLEEP 0.05; done; echo "never: $*"; return 1; }
started() { [ "$(starts "$1")" -ge "$2" ]; }
again() { until_ started "$1" "$2" && until_ up "$1"; }           # its mtlvk number $2 is there
no() { ! "$@"; }
left() { # what a phone has left behind, a second after its stop: processes, sockets, files that name them
	local i now
	for ((i = 0; i < 20; i++)); do now=$(leavings "$1"); [ -n "$now" ] || return 0; $REAL_SLEEP 0.05; done
	echo "$now"
}
leavings() {
	local d a
	for d in /proc/[0-9]*; do
		mapfile -d '' -t a 2> /dev/null < "$d/cmdline"
		case " ${a[*]-} " in *"$T/$1/"* | *"$T/$1 "*) echo "process ${a[*]}" ;; esac
	done
	find "$T/$1" -type s
	ls "$T/$1/run" | grep mtlvk
}
"""


def setup(test, sleep=False):
    test.tmp = Path(tempfile.mkdtemp(prefix="isim-mw-"))
    test.addCleanup(shutil.rmtree, test.tmp)
    scripts = test.tmp / "isim/tools/native"
    scripts.mkdir(parents=True)
    for f in (*HERE.glob("*.sh"), HERE / "isim"):
        shutil.copy(f, scripts)
    for f in ("mkdev.py", "panelhz.py"):
        (scripts / f).touch()
    (test.tmp / "mtlvk.c").write_text(MTLVK)
    subprocess.run(["cc", "-O1", "-w", "-o", test.tmp / "mtlvk", test.tmp / "mtlvk.c"], check=True)
    for w in ("w1", "w2"):
        dev = test.tmp / w / "devices/iphone"
        (dev / "LaunchDaemons").mkdir(parents=True)
        (dev / "boot.sh").touch()
        (dev / "LaunchDaemons/com.x86sim.metalhostd.plist").write_text(
            '<plist version="1.0"><dict><key>EnvironmentVariables</key><dict><key>X86SIM_MTLVK_SOCKET</key>'
            f"<string>{dev}/mtlvk.sock</string></dict></dict></plist>")
        for d in ("bin", "dprefix"):
            (test.tmp / w / d).mkdir()
        (test.tmp / w / "bin/darling").write_text(DARLING)
        (test.tmp / w / "bin/darling").chmod(0o755)
        (test.tmp / w / "dprefix/__main__.py").write_text("import time; time.sleep(600)")
    # the pauses of the watch take no time and are written down; the short ones of build.sh stay as they are
    test.first = test.tmp / "first"
    test.first.mkdir()
    if sleep:
        real = shutil.which("sleep")
        (test.first / "sleep").write_text(f'#!/bin/sh\ncase "$(tr "\\0" " " < /proc/$PPID/cmdline)" in *mtlvk-watch.sh*) echo "$1" >> {test.tmp}/pauses; set -- 0.02 ;; esac\nexec {real} "$@"\n')
        (test.first / "sleep").chmod(0o755)


def run(test, script, around, without=(), timeout=100):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ISIM_", "DPREFIX", "MTLVK_", "WAYLAND_DISPLAY", "DISPLAY", *without))}
    env |= {"PATH": f"{test.first}:{env['PATH']}", "REAL_SLEEP": shutil.which("sleep")}
    r = subprocess.run([*around, "bash", "-c", f"{WORDS}\n{script}", "test", str(test.tmp)], env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=timeout)
    test.log = "".join(f"\n--- {f}\n{f.read_text()}" for f in sorted(test.tmp.glob("w?/runs/mtlvk.log")))
    return r.stdout + r.stderr


@unittest.skipUnless(NAMESPACES and shutil.which("cc"), "no namespaces or no C compiler here")
class Watch(unittest.TestCase):
    maxDiff = None

    stand_in = None

    def go(self, script, want, sleep=False):
        setup(self, sleep)
        if self.stand_in:
            name, text = self.stand_in
            for word, to in (("TMP", str(self.tmp)), ("SLEEP", shutil.which("sleep")), (name.upper(), shutil.which(name))):
                text = text.replace(word, to)
            (self.first / name).write_text(text)
            (self.first / name).chmod(0o755)
        # isim takes a phone for running only with its holder: this shell, with the stand-in under its own /opt
        holder = ('mount -t tmpfs none /opt && mkdir -p /opt/isim/darling/bin && touch /opt/isim/darling/bin/darling\n'
                  'for w in w1 w2; do mkdir -p "$T/$w/run"; echo $$ > "$T/$w/run/userns.pid"; done\n')
        # without the last two, systemctl --user would reach the slice of a real phone of this name
        got = run(self, holder + script, APART, ("XDG_RUNTIME_DIR", "DBUS_"))
        self.assertEqual(got.splitlines(), want, self.log)

    def text(self, path):
        f = self.tmp / path
        return f.read_text() if f.exists() else ""

    PHONE_LOG = "w1/devices/iphone/data/var/log/mtlvk-watch.log"

    def test_it_comes_back(self):
        """on the same socket, with the same settings; status says so; the phone goes on; the stop leaves nothing"""
        self.go('''exec 7> "$T/lock"; flock 7
            boot w1
            isim w1 status | grep -c "mtlvk watch"
            p=$(pid w1) s=$(cat "$T/w1/server")
            kill -9 "$p"
            again w1 2 && [ "$(pid w1)" != "$p" ] && echo "a new one"
            [ "$(cat "$T/w1/server")" = "$s" ] && runs "$s" && echo "the same phone"
            sed 's/^[0-9]* parent [0-9]* //' "$(dev w1)/mtlvk.sock.starts" | uniq -c | sed "s|$T||;s/^ *//"
            isim w1 status | grep mtlvk | sed 's/[0-9-]* [0-9]*:[0-9]*:[0-9]* /TIME /;s/pid [0-9]*/pid N/;s/, PSS.*//'
            for x in $(watch w1) $(pid w1); do ls -l /proc/$x/fd | grep -c "$T/lock"; done
            stop w1 && left w1''',
                ["0", "a new one", "the same phone", "2 cache /w1/devices/iphone/data/var/isim/mtlvk mark boot",
                 "  mtlvk: pid N", "  mtlvk watch: TIME mtlvk was started again (pid N), 1 time since the phone's start", "0", "0"])
        for log in (self.text(self.PHONE_LOG), self.text("w1/runs/mtlvk.log")):
            self.assertRegex(log, r"mtlvk-watch: mtlvk ended with signal KILL \(1 in a row\); a new one starts in 0\.5 s\n")

    def test_five_times_in_a_row(self):
        """the pauses are the real ones here, and the last mtlvk stays"""
        self.go('''echo slllls > "$(dev w1)/mtlvk.sock.plan"
            boot w1
            t=${EPOCHREALTIME/[.,]/}
            kill -9 $(pid w1)
            again w1 6; echo "$(((${EPOCHREALTIME/[.,]/} - t) / 1000)) ms" > "$T/took"
            p=$(pid w1); $REAL_SLEEP 1; [ "$(pid w1)" = "$p" ] && up w1 && echo "stays"
            starts w1
            stop w1 && left w1''', ["stays", "6"])
        self.assertEqual(re.findall(r"ended with (.*?); a new one starts in (.*) s", self.text(self.PHONE_LOG)),
                         [("signal KILL (1 in a row)", "0.5"), ("status 3 (2 in a row)", "1"), ("status 3 (3 in a row)", "1"),
                          ("status 3 (4 in a row)", "1"), ("status 3 (5 in a row)", "2")])
        self.assertGreater(int(self.text("took").split()[0]), 5500)

    def test_it_gives_up(self):
        """after nine pauses; the phone goes on, isim status and the phone's log say it, and the next boot starts anew"""
        self.go('''echo slllllllll > "$(dev w1)/mtlvk.sock.plan"
            boot w1; w=$(watch w1)
            kill -9 $(pid w1)
            until_ no runs "$w"
            starts w1; runs "$(cat "$T/w1/server")" && echo "the phone runs"
            isim w1 status | grep mtlvk | sed 's/[0-9-]* [0-9]*:[0-9]*:[0-9]* /TIME /;s/ Why it ended.*//'
            find "$T/w1" -type s; ls "$T/w1/run" | grep mtlvk
            : > "$(dev w1)/mtlvk.sock.plan"
            stop w1 && left w1
            boot w1 && up w1 && starts w1
            isim w1 status | grep -c "mtlvk watch"
            stop w1 && left w1''',
                ["10", "the phone runs", "  mtlvk watch: TIME mtlvk ended 10 times in a row (the last with status 3) and is not started again: "
                 "this phone has no Metal until you stop it (isim stop --kill) and boot it again.",
                 "mtlvk.watch", "11", "0"], sleep=True)
        self.assertEqual(self.text("pauses").split(), ["0.5", "1", "1", "1", "2", "4", "8", "16", "30"])

    def test_a_long_run_starts_the_row_again(self):
        self.go('''sed -i "s/^STEADY=60/STEADY=4/" "$T/isim/tools/native/mtlvk-watch.sh"
            boot w1
            kill -9 $(pid w1); again w1 2
            kill -9 $(pid w1); again w1 3
            $REAL_SLEEP 5.5; kill -9 $(pid w1); again w1 4
            stop w1 && left w1''', [])
        self.assertEqual(re.findall(r"KILL \((\d) in a row", self.text(self.PHONE_LOG)), ["1", "2", "1"])

    def test_it_ends_during_the_start(self):
        """twice before it listens and once after, when the phone's server isn't there yet"""
        self.go('''echo rrls > "$(dev w1)/mtlvk.sock.plan"; touch "$T/w1/slow"
            boot w1 && again w1 4 && runs "$(cat "$T/w1/server")" && echo "the phone runs"
            starts w1
            stop w1 && left w1''', ["the phone runs", "4"])

    def test_a_boot_without_mtlvk_leaves_nothing(self):
        """it never listens, so the boot fails as it always has"""
        self.go('''echo rrrrrrrrrrrrrrrrrrrr > "$(dev w1)/mtlvk.sock.plan"
            boot w1 | sed "s|$T||g"
            [ "$(starts w1)" -ge 4 ] && echo "tried again"
            left w1''', ["boot failed: build.sh: mtlvk did not listen on /w1/devices/iphone/mtlvk.sock (see /w1/runs/mtlvk.log)", "tried again"])

    def test_no_new_one_during_a_stop(self):
        """it ends while the stopped phone's server still runs, for longer than the first pause"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            touch "$T/w1/dies"
            stop w1; starts w1; left w1
            $REAL_SLEEP 1.5; starts w1; left w1''', ["2", "2"])

    def test_a_stop_during_the_pause(self):
        self.go('''echo slllls > "$(dev w1)/mtlvk.sock.plan"
            boot w1; kill -9 $(pid w1)
            until_ grep -qs "(5 in a row)" "$(dev w1)/data/var/log/mtlvk-watch.log"
            stop w1; starts w1; left w1; $REAL_SLEEP 2.5; starts w1; left w1''', ["5", "5"])

    def test_the_next_boot_ends_the_old_watch(self):
        """without a stop in front of it: one container per work dir"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2; w=$(watch w1) p=$(pid w1)
            touch "$T/w1/dies"
            boot w1 && up w1 && starts w1
            runs "$w" || runs "$p" || echo "the old ones ended"
            rm "$T/w1/dies"; stop w1 && left w1''', ["3", "the old ones ended"])

    def test_two_phones(self):
        """each has its own: a reset of one, its stop and its next start don't reach the other"""
        self.go('''boot w1; boot w2; b="$(pid w2) $(watch w2)"
            kill -9 $(pid w1); again w1 2
            [ "$(pid w2) $(watch w2)" = "$b" ] && up w2 && echo "the other's stays"
            stop w1; left w1
            [ "$(pid w2) $(watch w2)" = "$b" ] && up w2 && runs "$(watch w2)" && echo "and after the stop"
            kill -9 $(pid w2); again w2 2; starts w1; starts w2
            boot w1; kill -9 $(pid w1) $(pid w2); again w1 4; again w2 3; starts w1; starts w2
            stop w1; stop w2; left w1; left w2''', ["the other's stays", "and after the stop", "2", "2", "4", "3"])

    def test_two_phones_with_similar_work_dirs(self):
        """one path is the beginning of the other: w1, and w10, w1/in or `w1 b`. A stop of either leaves the other's watch
        and mtlvk alone, also when a leftover file of the stopped one has their pids (used again since)"""
        self.go('''both() { echo "$(pid "$1") $(watch "$1")"; }
            for o in w10 w1/in "w1 b"; do
                mkdir -p "$T/$o/run"; cp -r "$T/w2/"{bin,dprefix,devices} "$T/$o/"
                sed -i "s|/w2/|/$o/|" "$(dev "$o")/LaunchDaemons/com.x86sim.metalhostd.plist"
                rm -f "$(dev w1)"/mtlvk.sock.*
                boot w1; boot "$o"
                for x in w1 "$o"; do
                    y=$o; [ "$x" = w1 ] || y=w1
                    was=$(both "$y"); own=$(both "$x")
                    stop "$x"
                    for p in $own; do runs "$p" && echo "$x: $p still runs"; done
                    [ "$(both "$y")" = "$was" ] && up "$y" && runs "${was#* }" && echo "stop of $x: $y has its own"
                    echo "${was#* } $(dev "$x")/mtlvk.sock" > "$T/$x/run/mtlvk-watch.pid"; echo "${was% *} $T/mtlvk" > "$T/$x/run/mtlvk.pid"
                    stop "$x"
                    echo "${was% *} $T/mtlvk" > "$T/$x/run/mtlvk.pid"; stop "$x"        # as v15 left it
                    [ "$(both "$y")" = "$was" ] && up "$y" && runs "${was#* }" && echo "and after a stop with its pids"
                    n=$(starts "$y"); kill -9 $(pid "$y"); again "$y" $((n + 1)) || echo "$y: no new one"
                    boot "$x"
                done
                stop w1; stop "$o"; left "$o"
            done''', [line for o in ("w10", "w1/in", "w1 b") for x, y in (("w1", o), (o, "w1"))
                      for line in (f"stop of {x}: {y} has its own", "and after a stop with its pids")])

    def test_a_watch_the_next_boot_does_not_know(self):
        """such as when two boots start at the same moment: it ends quietly, and what the new boot has made stays"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2; w=$(watch w1)
            rm "$T/w1/run/mtlvk-watch.pid"
            boot w1; p=$(pid w1); until_ no runs "$w"; $REAL_SLEEP 1
            [ "$(pid w1)" = "$p" ] && up w1 && runs "$(watch w1)" && starts w1
            stop w1; left w1''', ["3"])
        self.assertEqual(self.text(self.PHONE_LOG), "")

    def test_a_stop_while_it_starts(self):
        """the new one is still setsid, and its program was replaced by an update meanwhile"""
        self.stand_in = ("setsid", '#!/bin/sh\ncase "$*" in *mtlvk-watch.sh*) ;; */mtlvk.sock) [ ! -e TMP/slow ] || SLEEP 1.5 ;; esac\nexec SETSID "$@"\n')
        self.go('''boot w1; touch "$T/slow"; p=$(pid w1); kill -9 "$p"
            until_ eval '[ "$(pid w1)" != "$p" ]'
            cp "$T/mtlvk" "$T/new"; mv "$T/new" "$T/mtlvk"
            stop w1; left w1; $REAL_SLEEP 2; starts w1; left w1
            rm "$T/slow"; boot w1; cp "$T/mtlvk" "$T/new"; mv "$T/new" "$T/mtlvk"
            stop w1; left w1; starts w1''', ["1", "2"])

    def test_a_program_named_another_way(self):
        """by a relative path, with the stop called in another folder, and by a link that an update has changed meanwhile"""
        self.go('''mkdir "$T/v1" "$T/v2"; cp "$T/mtlvk" "$T/v1/"; cp "$T/mtlvk" "$T/v2/"; ln -s v1 "$T/current"
            cd "$T/v1"; ISIM_MTLVK_BIN=./mtlvk boot w1; cd /; p=$(pid w1); kill -9 "$p"; again() { until_ started "$1" "$2"; }; again w1 2
            until_ eval '[ -S "$(dev w1)/mtlvk.sock" ]'
            stop w1; left w1; starts w1
            export ISIM_MTLVK_BIN=$T/current/mtlvk
            boot w1; ln -sfn v2 "$T/current"; p=$(pid w1)
            stop w1; left w1; runs "$p" && echo "it still runs"; starts w1''', ["2", "3"])

    def test_a_work_dir_named_another_way(self):
        """booted as w1/ and stopped through a link to it"""
        self.go('''boot w1/; kill -9 $(pid w1); again w1 2; w=$(watch w1)
            ln -s w1 "$T/link"; stop link
            runs "$w" && echo "the watch still runs"
            starts w1; left w1''', ["2"])

    def test_the_watch_is_killed(self):
        """the phone and its mtlvk go on, and the stop still finds that one"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            p=$(pid w1); w=$(watch w1); kill -9 "$w"; until_ no runs "$w"
            $REAL_SLEEP 0.7; [ "$(pid w1)" = "$p" ] && up w1 && runs "$(cat "$T/w1/server")" && echo "goes on"
            isim w1 status | head -1 | grep -o ": up"
            stop w1 && left w1''', ["goes on", ": up"])

    def test_a_phone_that_ends_by_itself(self):
        """its mtlvk ends when it has had no phone for a while (MTLVK_IDLE_EXIT), and the watch with it"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            w=$(watch w1); kill $(cat "$T/w1/server"); until_ no runs "$(cat "$T/w1/server")"
            kill $(pid w1); until_ no runs "$w"
            starts w1; left w1''', ["2"])


@unittest.skipUnless(MANAGER and shutil.which("cc"), "no systemd user manager or no C compiler here")
class Suspended(unittest.TestCase):
    """in a slice, as isim boots it. Its name has this process's number, so no phone of this computer is meant"""
    def go(self, script, want):
        setup(self)
        name = f"mw{os.getpid()}"
        (self.tmp / "w1/devices/iphone").rename(self.tmp / f"w1/devices/{name}")
        f = self.tmp / f"w1/devices/{name}/LaunchDaemons/com.x86sim.metalhostd.plist"
        f.write_text(f.read_text().replace("devices/iphone", f"devices/{name}"))
        self.addCleanup(subprocess.run, ["systemctl", "--user", "stop", f"isim-{name}.slice"], capture_output=True)
        got = run(self, f'export ISIM_SCOPE=1 ISIM_DS_WEIGHT=0 ISIM_DEVICE=$T/w1/devices/{name}; SL=isim-{name}.slice; dev() {{ echo "$ISIM_DEVICE"; }}\n{script}', [])
        self.assertEqual(got.splitlines(), want, self.log)

    def test_no_new_one_until_it_is_resumed(self):
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            for x in $(watch w1) $(pid w1); do sed "s|.*/$SL/.*|in the slice|" /proc/$x/cgroup; done
            n w1 suspend > /dev/null || echo "not suspended"
            kill -9 $(pid w1); $REAL_SLEEP 2; starts w1
            n w1 resume > /dev/null; again w1 3; starts w1
            stop w1; left w1''', ["in the slice", "in the slice", "2", "3"])

    def test_a_suspended_phone_is_stopped(self):
        """its mtlvk ended meanwhile, and the pause was over long ago"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            kill -9 $(pid w1); until_ grep -qs "(2 in a row)" "$(dev w1)/data/var/log/mtlvk-watch.log"
            n w1 suspend > /dev/null || echo "not suspended"
            $REAL_SLEEP 2; stop w1; starts w1; left w1''', ["2"])

    def test_its_scope_is_ended(self):
        """as after the kernel ran out of memory: systemd ends all of mtlvk's scope, and the watch is in another"""
        self.go('''boot w1; kill -9 $(pid w1); again w1 2
            p=$(pid w1); c=$(cut -d: -f3- /proc/$p/cgroup); [ "$c" != "$(cut -d: -f3- /proc/$(watch w1)/cgroup)" ] && echo "two scopes"
            systemctl --user stop "${c##*/}"; again w1 3; starts w1
            stop w1; left w1''', ["two scopes", "3"])


if __name__ == "__main__":
    unittest.main()
