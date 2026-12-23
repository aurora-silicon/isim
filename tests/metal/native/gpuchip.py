#!/usr/bin/env python3
"""Which Apple GPU this machine has, by the name the native compiler uses for it (g15s, g17p, ...).

The kernel's GPU driver says it: the generation, variant and firmware interface it reports to every program that uses
the GPU. Mesa names the chip from the same report (agx_device.c, agx_chip.h), so the compiler and the driver that runs
its code agree. Two other sources do not say enough: on M4 Pro and M4 Max the name depends on the firmware interface
the kernel uses, which is not in the device tree, and Mesa's device name has the hardware's name there (G16S), not
the one Mesa's driver goes by (G17P).

Asking opens the GPU's render node, as every program that draws does, and closes it again: no root, no display, and
nothing runs on the GPU.

`gpuchip.py` prints the name, after it the hardware's own where that is another one, and "untested" where the native
compiler supports the chip but none of its shaders has run on one yet ("g17p g16s untested" on M4 Pro). Exit status: 0
the native compiler supports the chip, 3 it does not, 4 there is no Apple GPU here, 5 the driver could not be asked (why
is on stderr). 1 and 2 are Python's own.
"""
from collections import namedtuple
import ctypes
import fcntl
import os
from struct import pack, unpack_from
import sys

DRI, SYSFS = "/dev/dri", "/sys/dev/char"
# The names of the GPU's kernel drivers (Mesa's agx_drm_names.h): drm/asahi has the first two, drm/aurora the third.
ASAHI, AURORA = ("aurora", "asahi"), "aurora-agx"
VERSION = 0xC0406400     # DRM_IOCTL_VERSION, struct drm_version
GET_PARAMS = 0x40186440  # DRM_IOCTL_ASAHI_GET_PARAMS (asahi_drm.h), struct drm_asahi_get_params
GET_INFO = 0xC2A86440    # DRM_IOCTL_AURORA_GET_INFO (aurora_drm.h), struct drm_aurora_device_info
PARAMS_SIZE = 600        # struct drm_asahi_params_global up to memory_limit, which not every kernel has
INFO_SIZE = 680          # struct drm_aurora_device_info
ASAHI_SPILL_LAUNCH = 1 << 47   # DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH, in the reply's features
AURORA_SPILL_LAUNCH = 1 << 14  # DRM_AURORA_FEAT_COMPUTE_TI_SPILL_LAUNCH, in the reply's feat_compat
UNSUPPORTED, NO_GPU, UNREADABLE = 3, 4, 5  # exit statuses
# Apple's compiler has no target g15c or g17c: an M3 Max and an M5 Max use the code of their Pro.
PROS = {"g15c": "g15s", "g17c": "g17s"}
# The chips, by the hardware's own name, that have run native shaders. Only isim doctor says so: nothing else depends on
# it, and an untested chip is used like any other.
TESTED = {"g15s", "g16g", "g17p", "g17s"}

# What the kernel reports: variant is a letter's code, usc the shader core's generation, hal the firmware interface's.
# spill_launch says that an M3's firmware starts compute programs as later chips do (runs_compute).
Gpu = namedtuple("Gpu", "generation variant chip_id usc hal spill_launch", defaults=(False,))


class Unreadable(Exception):
    """There may be an Apple GPU, but its driver could not be asked."""


def driver(fd):
    """The name and major version of the kernel driver behind a DRM file."""
    text = ctypes.create_string_buffer(32)
    arg = bytearray(pack("3i4x6Q", 0, 0, 0, len(text) - 1, ctypes.addressof(text), 0, 0, 0, 0))
    fcntl.ioctl(fd, VERSION, arg)
    return text.value.decode("ascii", "replace"), unpack_from("i", arg)[0]


def ask(fd):
    """The Gpu behind a DRM file, or None for another driver's."""
    name, major = driver(fd)
    if name in ASAHI:
        reply = ctypes.create_string_buffer(PARAMS_SIZE)
        fcntl.ioctl(fd, GET_PARAMS, pack("IIQQ", 0, 0, ctypes.addressof(reply), len(reply)))
        features, generation, variant, _, chip_id = unpack_from("Q4I", reply)
        return Gpu(generation, variant, chip_id, *unpack_from("2I", reply, 592), bool(features & ASAHI_SPILL_LAUNCH))
    if name == AURORA:
        if major != 3:
            raise Unreadable(f"{name} {major}.x is a kernel driver this version of isim does not know")
        # the first field, the caller's size, stays 0, which a kernel whose struct has grown takes too
        reply = bytearray(INFO_SIZE)
        fcntl.ioctl(fd, GET_INFO, reply)
        generation, variant, _, hal, chip_id = unpack_from("5I", reply, 8)
        feat_compat, = unpack_from("Q", reply, 672)
        # as Mesa translates this driver's report (agx_device_aurora.c): below 200 is 0, "legacy"
        return Gpu(generation, variant, chip_id, 3 if generation >= 15 else 2,
                   300 if hal >= 300 else 200 if hal >= 200 else 0, bool(feat_compat & AURORA_SPILL_LAUNCH))
    return None


def nodes():
    """The render nodes of the system-on-chip's own GPUs. One on a bus (an external GPU) is not opened: that could
    wake it."""
    try:
        names = os.listdir(DRI)
    except OSError:
        return
    for name in sorted(names):
        if name.startswith("renderD"):
            path = f"{DRI}/{name}"
            try:
                rdev = os.stat(path).st_rdev
                bus = os.readlink(f"{SYSFS}/{os.major(rdev)}:{os.minor(rdev)}/device/subsystem")
            except OSError:
                continue
            if os.path.basename(bus) == "platform":
                yield path


def find():
    """This machine's Gpu, or None without one."""
    failed = None
    for path in nodes():
        try:
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
            try:
                gpu = ask(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            failed = failed or f"{path}: {exc.strerror}"
            continue
        if gpu:
            return gpu
    if failed:
        raise Unreadable(f"cannot ask the GPU's driver which chip this is ({failed}); if the Mac has just started, "
                         "try again in a moment")
    return None


def hardware(gpu):
    """The hardware's own name: the generation and the variant's letter."""
    letter = chr(gpu.variant).lower() if ord("A") <= gpu.variant <= ord("Z") else "?"
    return f"g{gpu.generation}{letter}"


def name(gpu):
    """The name of the compiler's target for the chip, as Mesa decides whose shaders it takes (agx_chip_from_identity,
    isim_target): the hardware's, but g17p for an M4 Pro (T6040) or M4 Max (T6041) whose kernel uses the A18 Pro's
    firmware interface, and the Pro's for an M3 Max or M5 Max. This is the only place in isim that decides it."""
    if (gpu.usc, gpu.hal) == (3, 200) and gpu[:3] in ((16, ord("S"), 0x6040), (16, ord("C"), 0x6041)):
        return "g17p"
    own = hardware(gpu)
    return PROS.get(own, own)


def machine():
    """The name of this machine's Apple GPU, or None without one. Unreadable when its driver cannot be asked."""
    gpu = find()
    return gpu and name(gpu)


def runs_compute(gpu):
    """Whether Mesa runs a native compute program that has a constant program here (agx_dev_native_compute_preamble; the
    M5 generation always does). On the M3 generation that takes the GPU firmware of macOS 27.2, and the kernel says
    whether it has it. Later chips need no such report, and their kernel drivers make none."""
    return gpu.generation != 15 or gpu.spill_launch


def main(args=()):
    """The command described at the top. With --compute it prints no name: 0 is then a chip on which Mesa runs all of
    the native compiler's compute programs, 3 one that is not supported, or whose firmware or kernel is too old for some.
    """
    from extract import CHIPS  # the chips the native compiler supports
    try:
        gpu = find()
    except Unreadable as exc:
        print(exc, file=sys.stderr)
        return UNREADABLE
    if not gpu:
        return NO_GPU
    if "--compute" in args:
        return 0 if name(gpu) in CHIPS and runs_compute(gpu) else UNSUPPORTED
    chip, own = name(gpu), hardware(gpu)
    supported = chip in CHIPS
    print(chip, *([own] if own != chip else []), *(["untested"] if supported and own not in TESTED else []))
    return 0 if supported else UNSUPPORTED


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
