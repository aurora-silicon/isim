"""SAMPLING record: compare and 1D masks from Apple's sample instructions."""
from pathlib import Path
from struct import pack
import unittest
from unittest.mock import patch

import dynamic
import sampling


def smp(texture=0, sampler=0, dimension=1, layer=0, compare=0, texture_kind=1, sampler_kind=1):
    f = [0] * 160
    f[sampling.DIMENSION], f[sampling.LAYER], f[sampling.COMPARE] = dimension, layer, compare
    f[sampling.TEXTURE_KIND], f[sampling.SAMPLER_KIND] = texture_kind, sampler_kind
    f[sampling.TEXTURE_VALUE], f[sampling.SAMPLER_VALUE] = texture, sampler
    return f


class SamplingTests(unittest.TestCase):
    def scan(self, ops, textures=1, samplers=1, constants=0, chip="g15s"):
        listing = [(2 * i, 308, name, 2, f) for i, (name, f) in enumerate(ops)]
        with patch.object(sampling, "isa", return_value=(None, [])) as isa, \
                patch.object(sampling, "instructions", lambda code, d, w, names: (
                    op for op in listing if op[2] in names)):
            result = sampling.masks(chip, b"", textures, samplers, constants, Path("."))
            self.assertEqual(isa.call_args.args[1], "agx3c" if chip == "g17s" else "agx3b")
            return result

    def test_plain_2d_sample_sets_nothing(self):
        self.assertEqual(self.scan([("smp", smp()), ("fadd", [0] * 160)]), (0, 0, 0))

    def test_compare_marks_bound_and_constexpr_samplers(self):
        # sampling_compare: one bound sampler; sampling_compare_constexpr: the
        # linker's sampler at constant 0, then eight compared ones.
        self.assertEqual(self.scan([("smp", smp(compare=1))], chip="g17s"), (1, 0, 0))
        ops = [("smp", smp(sampler=s, compare=1)) for s in range(8, 0, -1)]
        self.assertEqual(self.scan(ops, samplers=0, constants=9), (0x1fe, 0, 0))

    def test_one_d_reads(self):
        # textures_1d: sample() with the bound sampler and read() with a constexpr one.
        ops = [("smp", smp(dimension=0)), ("smp", smp(dimension=0, sampler=2))]
        self.assertEqual(self.scan(ops, constants=2), (0, 1, 0))
        ops = [("smp", smp(texture=1, dimension=0, layer=1)), ("smp", smp(texture=0))]
        self.assertEqual(self.scan(ops, textures=0x6), (0, 0, 2))

    def test_refusals(self):
        bad = [
            [("smp", smp(compare=1, sampler_kind=2))],
            [("smp", smp(compare=1, sampler=1))],
            [("smp", smp(texture=1))],
            [("smp", smp(dimension=0, texture_kind=2))],
            [("smp", smp(dimension=0)), ("smp", smp())],
            [("smp", smp(dimension=0)), ("smp", smp(dimension=0, layer=2))],
        ]
        for ops in bad:
            with self.subTest(ops=ops), self.assertRaises(ValueError):
                self.scan(ops)
        # An indirect texture that is not 1D keeps the record empty.
        self.assertEqual(self.scan([("smp", smp(texture_kind=2))]), (0, 0, 0))

    def test_record(self):
        self.assertIsNone(sampling.record([(0, 0, 0), (0, 0, 0)]))
        self.assertIsNone(sampling.record([(0, 0, 0)]))
        self.assertEqual(sampling.record([(0, 0, 0), (0x1fe, 1, 0)]),
                         pack("<6H", 0, 0, 0, 0x1fe, 1, 0))
        # A vertex-only pipeline has no fragment entry.
        self.assertEqual(sampling.record([(0, 0, 4)]), pack("<6H", 0, 0, 4, 0, 0, 0))
        for bad in ([(1 << 32, 0, 0)], [(0, 0)], [(0, 0, 0)] * 3, [(-1, 0, 0)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sampling.record(bad, True)
        # Past bit 15 (RealityKit's PBR: comparison sampler 12, 1D textures 18 and
        # 19): the u32 form, only for a driver that accepts SW.
        with self.assertRaisesRegex(ValueError, "SW"):
            sampling.record([(0, 0, 0), (0x1000, 0xc0000, 0)])
        self.assertEqual(sampling.record([(0, 0, 0), (0x1000, 0xc0000, 0)], True),
                         pack("<6I", 0, 0, 0, 0x1000, 0xc0000, 0))
        # Masks that fit keep the u16 form either way.
        self.assertEqual(sampling.record([(0, 0, 4)], True), pack("<6H", 0, 0, 4, 0, 0, 0))

    def test_record_in_container(self):
        core = bytes(10)
        payload = sampling.record([(0, 0, 0), (1, 0, 0)])
        blob = dynamic.container(core, [(dynamic.SAMPLING, payload)])
        self.assertEqual(blob, b"ISR2\x02\x01\x0a\x00" + core + b"\x31\x0c\x00" + payload)

    def test_driver_must_accept_sampling(self):
        blob = dynamic.container(bytes(10), [(dynamic.SAMPLING, sampling.record([(0, 0, 0), (1, 0, 0)]))])
        forms = frozenset({"ISR1", "ISR2"})
        with self.assertRaisesRegex(ValueError, "worker emits 31"):
            dynamic.check_accepted(blob, (forms, frozenset({0x01, 0x10})))
        dynamic.check_accepted(blob, (forms, frozenset({0x01, 0x31})))


if __name__ == "__main__":
    unittest.main()
