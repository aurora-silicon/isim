#!/usr/bin/env python3
"""Minimal iOS sim device generator for native isim (after x86sim mksimdevice.rs).

usage: mkdev.py <devdir> [jobset|job,job,...]
Writes <devdir>/{LaunchDaemons,capabilities.plist,sim.env,boot.sh} and data/.
"""
import json, os, plistlib, shutil, sys, time, hashlib

HOSTPFX = "/Volumes/SystemRoot"
RT = "/var/tmp/isim/rt"
HERE = os.path.dirname(os.path.abspath(__file__))
SIMHOST = HOSTPFX + "/var/tmp/isim/work/simhost/simhost"

MIN = ["cfprefsd.xpc.daemon", "cfprefsd.xpc.daemon.system", "notifyd", "configd_sim", "runningboardd", "lsd",
       "containermanagerd", "containermanagerd.system", "mobilegestalt.xpc", "UserEventAgent-System", "securityd",
       "trustd", "syslogd", "mobile.installd", "systemstatusd", "distnoted.xpc.daemon", "tccd", "fontservicesd",
       "iconservices.iconservicesagent", "pluginkit.pkd", "cloudd", "diagnosticd", "nsurlsessiond",
       "appprotectiond", "logd", "logd_helper"]
TINY = ["cfprefsd.xpc.daemon", "cfprefsd.xpc.daemon.system", "notifyd", "syslogd", "logd", "logd_helper",
        "diagnosticd", "distnoted.xpc.daemon"]
UI_SLIM = ["backboardd", "SpringBoard", "TextInput.kbd", "FileCoordination", "InputUI", "assistantd", "campo",
           "corespeechd", "sleepd", "eligibilityd"]
SB = ["backboardd", "SpringBoard", "sleepd", "FileCoordination", "TextInput.kbd", "InputUI"]
# dev: sbp + app install (installcoordinationd, on demand) + x86sim's openurl host job (simctl-style install/launch)
DEV = SB + ["PosterBoard", "installcoordinationd", "com.x86sim.openurl"]
HOST = "/var/tmp/isim/work/host"   # x86sim's host/<name>/arm64 pieces (iOS-sim Mach-Os)
EAGER = ["SpringBoard", "backboardd", "runningboardd", "configd_sim", "syslogd", "UserEventAgent-System",
         "distnoted.xpc.daemon", "sleepd"]
EAGER = ["com.apple." + j for j in EAGER]


def dv(p):
    return HOSTPFX + os.path.realpath(p)


def main():
    dev = os.path.realpath(sys.argv[1])
    which = sys.argv[2] if len(sys.argv) > 2 else "min"
    jobs = {"min": MIN, "tiny": TINY, "slim": MIN + UI_SLIM, "sb": MIN + SB, "sbp": MIN + SB + ["PosterBoard"], "dev": MIN + DEV}.get(which) or which.split(",")
    jobs = [j if j.startswith("com.") else "com.apple." + j for j in jobs]
    os.makedirs(dev, exist_ok=True)
    rtreal = os.path.realpath(RT)
    rt = HOSTPFX + rtreal
    udid = "5D1A0C0E-0000-4000-8000-" + hashlib.sha1(dev.encode()).hexdigest()[:12].upper()
    data = os.path.join(dev, "data")
    home = dv(data)
    climb = "/.." * len(rt.strip("/").split("/"))

    for d in ["tmp", "var/run", "var/db", "var/log", "Library/Preferences", "Library/Logs",
              "Library/Application Support/Simulator", "Library/LaunchDaemons", "var/db/com.apple.dt.automationmode"]:
        os.makedirs(os.path.join(data, d), exist_ok=True)
    open(os.path.join(data, "var/run/memory_warning_simulation"), "a").close()
    gp = os.path.join(data, "Library/Preferences/.GlobalPreferences.plist")
    if not os.path.exists(gp):
        with open(gp, "wb") as f:
            plistlib.dump({"AppleLanguages": ["en-US"], "AppleLocale": "en_US"}, f, fmt=plistlib.FMT_BINARY)
    ap = os.path.join(data, "Library/Preferences/com.apple.assistant.backedup.plist")
    if not os.path.exists(ap):
        with open(ap, "wb") as f:
            plistlib.dump({"Session Language": "en-US"}, f, fmt=plistlib.FMT_BINARY)

    daemons = os.path.join(dev, "LaunchDaemons")
    shutil.rmtree(daemons, ignore_errors=True)
    os.makedirs(daemons)
    name = "%08x-%s" % (int(hashlib.sha1(dev.encode()).hexdigest()[:8], 16), os.path.basename(dev))
    angels = os.path.join(os.path.realpath(os.path.join(RT, "System/Library/LaunchAngels")), ".isim-" + name)
    shutil.rmtree(angels, ignore_errors=True)
    os.makedirs(angels)

    ours = [j for j in jobs if j.startswith("com.x86sim.")]
    jobs = [j for j in jobs if j not in ours]
    for job in jobs:
        src = None
        for d in ["System/Library/LaunchDaemons", "Developer/Library/LaunchDaemons"]:
            p = os.path.join(RT, d, job + ".plist")
            if os.path.exists(p):
                src, dst = p, daemons
                break
        if src is None:
            src, dst = os.path.join(RT, "System/Library/LaunchAngels", job + ".plist"), angels
        if not os.path.exists(src):
            print("skip (no plist):", job)
            continue
        with open(src, "rb") as f:
            p = plistlib.load(f)
        if p.get("LimitLoadToSessionType") == "System":
            del p["LimitLoadToSessionType"]
        if job not in EAGER and p.get("MachServices"):
            p.pop("RunAtLoad", None)
            ka = p.get("KeepAlive")
            if ka is True or (isinstance(ka, dict) and "SuccessfulExit" in ka):
                del p["KeepAlive"]
        log = home + "/var/log/" + job + ".log"
        p["StandardOutPath"] = log
        p["StandardErrorPath"] = log
        p.setdefault("EnvironmentVariables", {})["OS_ACTIVITY_DT_MODE"] = "1"
        with open(os.path.join(dst, job + ".plist"), "wb") as f:
            plistlib.dump(p, f)

    # second configd_sim without plugins standing in for the host configd
    if "com.apple.configd_sim" in jobs:
        with open(os.path.join(daemons, "com.isim.host-configd.plist"), "wb") as f:
            plistlib.dump({"Label": "com.isim.host-configd",
                           "ProgramArguments": ["/usr/libexec/configd_sim", "-b"],
                           "MachServices": {"com.apple.SystemConfiguration.configd": True},
                           "EnvironmentVariables": {"SCD_SERVER": "com.apple.SystemConfiguration.configd"},
                           "StandardOutPath": home + "/var/log/com.isim.host-configd.log",
                           "StandardErrorPath": home + "/var/log/com.isim.host-configd.log"}, f)

    def hostp(rel):   # host/<name>/<rest> -> HOST/<name>/arm64/<rest>, if present
        a, rest = rel.split("/", 1)
        p = os.path.join(HOST, a, "arm64", rest)
        return p if os.path.exists(p) else None

    def ourjob(label, prog, mach=(), env=None, keep=False, run=None):
        p = {"Label": label, "ProgramArguments": [climb + dv(prog)], "ThrottleInterval": 10,
             "RunAtLoad": (not mach) if run is None else run, "KeepAlive": keep,
             "EnvironmentVariables": dict(env or {}, OS_ACTIVITY_DT_MODE="1"),
             "StandardOutPath": home + "/var/log/" + label + ".log", "StandardErrorPath": home + "/var/log/" + label + ".log"}
        if mach:
            p["MachServices"] = {m: True for m in mach}
        with open(os.path.join(daemons, label + ".plist"), "wb") as f:
            plistlib.dump(p, f)

    ui = "com.apple.backboardd" in jobs
    iosurfaced = hostp("iosurfaced/iosurfaced") if ui and os.environ.get("ISIM_IOSURFACE", "1") != "0" else None
    if iosurfaced:
        ourjob("com.x86sim.iosurfaced", iosurfaced, ["com.apple.IOSurface.Remote"], keep=True)
    # Metal through metalhostd -> mtlvk (Linux Vulkan). ISIM_METAL=all: every process; unset/0: software CoreAnimation.
    # mtlvk itself runs on Linux, outside Darling, listening on <dev>/mtlvk.sock (ISIM_MTLVK_SOCKET overrides).
    metal = os.environ.get("ISIM_METAL", "")
    mhd = hostp("metalhostd/metalhostd") if ui and metal not in ("", "0") else None
    if mhd:
        procs = [m for m in metal.split(",") if m and m != "all"]
        if "all" not in metal.split(",") and "iconservicesagent" not in procs:
            procs.append("iconservicesagent")
        names = ["com.apple.metal.simulator." + m for m in procs] + (["com.apple.metal.simulator"] if "all" in metal.split(",") else [])
        sock = os.environ.get("ISIM_MTLVK_SOCKET", os.path.join(dev, "mtlvk.sock"))
        ourjob("com.x86sim.metalhostd", mhd, names, env={"X86SIM_METAL_NAMES": ",".join(names), "X86SIM_MTLVK_SOCKET": sock},
               keep=True, run=True)
    # x86sim's openurl (host/openurl): app install/launch/openurl for the dev loop, x86sim's own bridge code
    if "com.x86sim.openurl" in ours and hostp("openurl/openurl"):
        ourjob("com.x86sim.openurl", hostp("openurl/openurl"), env={"X86SIM_BRIDGE": "own"})
    for j in ours:
        if j != "com.x86sim.openurl":
            print("skip (unknown host job):", j)
    hid = hostp("simhid/SimulatorHID.framework") if ui and os.environ.get("ISIM_HID", "1") != "0" else None
    if hid and hostp("indigohid/indigohid"):
        ourjob("com.x86sim.indigohid", hostp("indigohid/indigohid"), ["IndigoHIDRegistrationPort", "com.x86sim.indigohid.port"])
    else:
        hid = None
    # audio settings / devices as Apple's 27.2 simulator writes them (no host audio: X86SIM_AUDIO_SOCKET unset)
    uids = {"sim_input_device_uid": "__sim__hostUseSystemDefaultDeviceUID", "sim_output_device_uid": "BuiltInSpeakerDevice"}
    audio_devices = os.path.join(data, "var/run/com.apple.coresimulator.audio.plist")
    with open(audio_devices, "wb") as f:
        plistlib.dump(dict(uids, useHostDefaultInputDevice=True, useHostDefaultOutputDevice=True), f)
    audio_settings = os.path.join(data, "var/run/simulatoraudio/audiosettings.plist")
    os.makedirs(os.path.dirname(audio_settings), exist_ok=True)
    with open(audio_settings, "wb") as f:
        plistlib.dump(dict({"sim_ringer_state": 1, "sim_volume": 0}, **uids), f)
    os.makedirs(os.path.join(data, "Media"), exist_ok=True)
    # a widget-free home screen (x86sim prep::icon_state): no chronod / WidgetRenderer needed
    sbd = os.path.join(data, "Library/SpringBoard")
    os.makedirs(sbd, exist_ok=True)
    if ui and not os.path.exists(os.path.join(sbd, "IconState.plist")):
        import uuid
        u = lambda: str(uuid.uuid4()).upper()
        with open(os.path.join(sbd, "IconState.plist"), "wb") as f:
            plistlib.dump({"buttonBar": ["com.apple.mobilesafari", "com.apple.MobileSMS"], "defaultDisplayName": "Folder",
                           "displayName": "Folder",
                           "iconLists": [["com.apple.mobilecal", "com.apple.mobileslideshow", "com.apple.Maps", "com.apple.news",
                                          "com.apple.Health", "com.apple.Passbook", "com.apple.SiriApp", "com.apple.Preferences"],
                                         ["com.apple.Fitness", "com.apple.Bridge", "com.apple.reminders", "com.apple.DocumentsApp",
                                          "com.apple.Preview",
                                          {"defaultDisplayName": "Utilities", "displayName": "Utilities", "listType": "folder",
                                           "iconLists": [["com.apple.shortcuts", "com.apple.Passwords"]],
                                           "listUniqueIdentifiers": [u()], "uniqueIdentifier": u()},
                                          "com.apple.MobileAddressBook"]],
                           "ignored": ["com.apple.TVRemoteApp"], "listUniqueIdentifiers": [u(), u()], "today": [],
                           "uniqueIdentifier": u()}, f)

    caps = json.load(open(os.path.join(HERE, "devicetype-iphone18,1.json")))
    caps["capabilities"]["always-on-time"] = False
    with open(os.path.join(dev, "capabilities.plist"), "wb") as f:
        plistlib.dump(caps, f)

    fw = rt + "/System/Library/Frameworks"
    child = {"CFFIXED_USER_HOME": home, "HOME": home, "TMPDIR": home + "/tmp/",
             "DYLD_FALLBACK_FRAMEWORK_PATH": fw, "DYLD_FALLBACK_LIBRARY_PATH": rt + "/usr/lib"}
    insert = [dv(p) for p in [hostp("simshim/compat/libsimshim.dylib"), hostp("simaudio/libsimaudio.dylib")]
              if p and os.environ.get("ISIM_INSERT", "1") != "0"]
    child.update({"SIMULATOR_AUDIO_SETTINGS_PATH": dv(audio_settings), "SIMULATOR_AUDIO_DEVICES_PLIST_PATH": dv(audio_devices)})
    if insert:
        child["DYLD_INSERT_LIBRARIES"] = ":".join(insert)
    sim = dict(child)
    for k in ["DYLD_ROOT_PATH", "IPHONE_SIMULATOR_ROOT", "SIMULATOR_ROOT"]:
        sim[k] = rt
    sim["IPHONE_SHARED_RESOURCES_DIRECTORY"] = home
    sim["SIMULATOR_SHARED_RESOURCES_DIRECTORY"] = home
    sim["DYLD_SHARED_CACHE_DIR"] = rt + "/System/Library/Caches/com.apple.dyld/"
    sim["PATH"] = ":".join(rt + p for p in ["/usr/bin", "/bin", "/usr/sbin", "/sbin"])
    sim["SIMULATOR_ARCHS"] = "arm64"
    boot_time = int(os.stat(data).st_mtime)
    sim.update({
        "SIMULATOR_UDID": udid, "SIMULATOR_DEVICE_NAME": "isim",
        "SIMULATOR_RUNTIME_VERSION": "27.3", "SIMULATOR_RUNTIME_BUILD_VERSION": "24C64",
        "SIMULATOR_MODEL_IDENTIFIER": "iPhone18,1", "SIMULATOR_PRODUCT_CLASS": "V53",
        "SIMULATOR_MAINSCREEN_WIDTH": "1206", "SIMULATOR_MAINSCREEN_HEIGHT": "2622",
        "SIMULATOR_MAINSCREEN_SCALE": "3.000000", "SIMULATOR_MAINSCREEN_PITCH": "460.000000",
        "SIMULATOR_LEGACY_ASSET_SUFFIX": "iphone", "SIMULATOR_CAPABILITIES": dv(os.path.join(dev, "capabilities.plist")),
        "SIMULATOR_HOST_HOME": home, "SIMULATOR_LOG_ROOT": home + "/Library/Logs",
        "SIMULATOR_MEMORY_WARNINGS": home + "/var/run/memory_warning_simulation",
        "SIMULATOR_BOOT_TIME": str(boot_time),
        "SIMULATOR_VERSION_INFO": "isim - Device: isim (%s) - Runtime: iOS 27.3 (24C64)" % udid,
        "XPC_SIMULATOR_LAUNCHD_NAME": "com.apple.CoreSimulator.SimDevice." + udid,
        "LS_ENABLE_BUNDLE_LOCALIZATION_CACHING": "1",
    })
    if not iosurfaced:
        sim["IOSURFACE_REMOTE_EMULATED"] = "1"
    fb = hostp("simfb/SimFramebuffer.framework/SimFramebuffer")
    if fb:
        sim["SIMULATOR_FRAMEBUFFER_FRAMEWORK"] = dv(fb)
        sim["SIMFB_RING"] = dv(dev) + "/simfb.ring"
        sim["SIMFB_OUT"] = dv(dev) + "/framebuffer.bgra"
    if hid:
        sim["SIMULATOR_HID_SYSTEM_MANAGER"] = dv(hid)
    # lean: park Spotlight.app before its initializers (simshim SIMULATOR_ISIM_PARK; ~190 MB PSS). ISIM_PARK= parks nothing.
    park = os.environ.get("ISIM_PARK", "Spotlight.app")
    if ui and park:
        sim["SIMULATOR_ISIM_PARK"] = park
    for k, v in os.environ.items():
        if k.startswith("ISIM_SIMENV_"):
            sim[k[len("ISIM_SIMENV_"):]] = v
    childenv = {k: v for k, v in sim.items() if k not in ("HOME", "CFFIXED_USER_HOME", "TMPDIR")}
    boot = {
        "AbortOnUnknownIPC": True, "CrashOnSIGTERMTimeout": False, "ExtensionWatchdog": 0,
        "LogServiceLifecycle": True, "LogToFlatFile": True, "RequireDomainBinding": True,
        "SIGTERMTimeout": 3, "UseGuardMalloc": False,
        "Bootstrap": {
            "BinaryOrderPreference": "arm64", "CheckedAllocationsPosixSpawnFlagsGlobal": False,
            "Child": childenv, "ChildDefaults": dict(child), "Self": sim,
            "Paths": [dv(daemons), HOSTPFX + angels],
            "SimulatorRuntimeRoot": rt,
        },
    }
    if os.environ.get("LOGIPC"):
        boot["LogIPC"] = True
        boot["LogAllBootstrapErrors"] = True
    with open(os.path.join(data, "var/run/launchd_bootstrap.plist"), "wb") as f:
        plistlib.dump(boot, f)
    with open(os.path.join(dev, "sim.env"), "w") as f:
        for k, v in sim.items():
            f.write("%s=%s\n" % (k, v))
    # boot script run inside Darling: simhost -> env -> launchd_sim
    q = lambda s: "'" + s.replace("'", "'\\''") + "'"
    args = " ".join(q("%s=%s" % kv) for kv in sim.items())
    with open(os.path.join(dev, "boot.sh"), "w") as f:
        f.write("#!/bin/sh\n# /var/mobile as x86sim's boot leaves it: Library writable, Media the device's\n"
                "mkdir -p /var/mobile/Library; [ -e /var/mobile/Media ] || ln -s %s /var/mobile/Media\n" % q(home + "/Media"))
        f.write("exec %s /usr/bin/env %s %s %s\n" % (
            q(SIMHOST), args, q(rt + "/sbin/launchd_sim"), q(home + "/var/run/launchd_bootstrap.plist")))
    os.chmod(os.path.join(dev, "boot.sh"), 0o755)
    print("udid", udid)
    print("jobs", len(os.listdir(daemons)), "angels", len(os.listdir(angels)))
    print("angels dir", angels)


if __name__ == "__main__":
    main()
