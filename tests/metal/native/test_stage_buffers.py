"""Metal's 31 buffers per stage: constant program inputs past uniform half 63
(record PREAMBLE) and dense buffers past the 32 vertex bindings (record BUFFERS)."""
from struct import unpack
import unittest

import dynamic
from dynamic import _u64

STAGE = dict(digest='"' + "0" * 64 + '"', size=64, entry=16, pre_size=16, scratch=0, pre_scratch=0,
             gprs=8, staging=0, pre_gprs=8, pre_staging=0, uniforms=128, live="UINT64_C(0x0)",
             textures=0, samplers=0, first=0, constant_count=0, constants="{0}",
             ptr_base=0, ptr_count=0, pointers="{0}", loads="{{0}}", load_count=0)
ACCEPT = (frozenset({"ISR1", "ISR2"}), frozenset({0x01, 0x03, 0x10, 0x11, 0x12, 0x13, 0x20, 0x30, 0x31, 0x38}))


def u64(value):
    return f"UINT64_C({value:#x})"


def stage(codes, live=(), **extra):
    """A stage whose pointer table names ``codes`` from half 0 and whose
    constant program imports the halves ``live``."""
    mask = sum(1 << h for h in live)
    spec = dict(STAGE, ptr_count=len(codes), pointers="{" + ", ".join(map(str, codes)) + "}",
                live=u64(mask & (1 << 64) - 1), **extra)
    if mask >> 64:
        spec["live_high"] = [mask >> 64 * w & (1 << 64) - 1 for w in range(1, 8)]
    return spec


def live_mask(spec):
    return _u64(spec["live"]) | sum(w << 64 * (i + 1) for i, w in enumerate(spec.get("live_high", ())))


def pair(vertex, fragment):
    """Encode a pair the way recipes.generate does: dense codes in slot order,
    then records LIVE and BUFFERS."""
    dense = vertex + fragment
    codes = [dynamic.dense_code(i) for i in range(dense)]
    specs = [stage(codes[:vertex], range(4 * vertex)), stage(codes[vertex:], range(4 * fragment))]
    records = dynamic.preamble(specs) + dynamic.buffers_record(dense)
    blob = dynamic.encode(specs, ["PIPE_FORMAT_B8G8R8A8_UNORM"], [15], 1, min(dense, dynamic.MAX_BUFFERS),
                          1, 0x2f3, 0, records)
    return specs, records, blob


def tags(blob):
    found, at = [], 5
    for _ in range(blob[4]):
        found.append(blob[at])
        at += 3 + int.from_bytes(blob[at + 1:at + 3], "little")
    return found


class PreambleTests(unittest.TestCase):
    """31 pointers fill uniform halves 0..123, which the constant program imports."""
    def test_low_halves_stay_in_core(self):
        spec = stage(range(16), range(64))
        self.assertEqual(live_mask(spec), (1 << 64) - 1)
        self.assertEqual(dynamic.preamble([spec]), [])

    def test_thirty_one_pointers_import_halves_past_63(self):
        spec = stage(range(31), range(124))
        self.assertEqual(live_mask(spec), (1 << 124) - 1)
        (tag, payload), = dynamic.preamble([stage([0], range(4)), spec])
        self.assertEqual(tag, dynamic.PREAMBLE)
        words = unpack("<14Q", payload)
        self.assertEqual(words[:7], (0,) * 7)
        self.assertEqual(words[7:], ((1 << 60) - 1,) + (0,) * 6)

    def test_every_import_is_bound(self):
        dynamic._stage(stage(range(31), range(124)), 31, 0, False, 0)
        with self.assertRaisesRegex(ValueError, "unbound preamble input"):
            dynamic._stage(stage(range(31), [124]), 31, 0, False, 0)
        with self.assertRaisesRegex(ValueError, "invalid native stage limits"):
            dynamic._stage(stage(range(31), range(124), pre_size=0, entry=0), 31, 0, False, 0)

    def test_record_must_match_the_stages(self):
        specs = [stage([0], range(4)), stage(range(1, 32), range(124))]
        with self.assertRaisesRegex(ValueError, "disagree with record PREAMBLE"):
            dynamic.encode(specs, ["PIPE_FORMAT_B8G8R8A8_UNORM"], [15], 1, 32, 1, 0x2f3, 0)


class BufferTests(unittest.TestCase):
    def test_dense_codes(self):
        self.assertEqual([dynamic.dense_code(i) for i in (0, 31, 32, 61)], [0, 31, 128, 157])
        for position in (-1, 62):
            with self.assertRaises(ValueError):
                dynamic.dense_code(position)
        self.assertEqual(dynamic.buffers_record(32), [])
        self.assertEqual(dynamic.buffers_record(62), [(dynamic.BUFFERS, bytes([30]))])
        with self.assertRaises(ValueError):
            dynamic.buffers_record(63)

    def test_thirty_one_buffers_in_one_fragment_stage(self):
        # One vertex buffer and Metal's 31 fragment buffers: 32 vertex bindings.
        specs, records, blob = pair(1, 31)
        self.assertEqual(tags(blob), [dynamic.CORE, dynamic.PREAMBLE])
        self.assertEqual(blob[5 + 3 + 5], 32)
        dynamic.check_accepted(blob, ACCEPT)
        with self.assertRaisesRegex(ValueError, "worker emits 38"):
            dynamic.check_accepted(blob, (ACCEPT[0], ACCEPT[1] - {0x38}))

    def test_thirty_one_buffers_in_each_stage(self):
        # 62 dense buffers: the fragment's last 30 are pushed.
        specs, records, blob = pair(31, 31)
        self.assertEqual(tags(blob), [dynamic.CORE, dynamic.PREAMBLE, dynamic.BUFFERS])
        dynamic.check_accepted(blob, ACCEPT)
        self.assertEqual(blob[5 + 3 + 5], 32)
        self.assertEqual(specs[1]["pointers"], "{31, " + ", ".join(map(str, range(128, 158))) + "}")
        with self.assertRaisesRegex(ValueError, "worker emits 03"):
            dynamic.check_accepted(blob, (ACCEPT[0], ACCEPT[1] - {0x03}))

    def test_pushed_codes_need_the_record(self):
        specs, records, _ = pair(31, 31)
        format = (["PIPE_FORMAT_B8G8R8A8_UNORM"], [15], 1)
        live = dynamic.preamble(specs)
        with self.assertRaisesRegex(ValueError, "invalid pointer table"):
            dynamic.encode(specs, *format, 32, 1, 0x2f3, 0, live)
        with self.assertRaisesRegex(ValueError, "invalid pointer table"):
            dynamic.encode(specs, *format, 32, 1, 0x2f3, 0, live + [(dynamic.BUFFERS, bytes([29]))])
        for bad in (bytes([0]), bytes([31]), bytes([30, 0])):
            with self.subTest(payload=bad), self.assertRaisesRegex(ValueError, "invalid native recipe"):
                dynamic.encode(specs, *format, 32, 1, 0x2f3, 0, live + [(dynamic.BUFFERS, bad)])
        with self.assertRaisesRegex(ValueError, "invalid native recipe"):
            dynamic.encode(specs, *format, 31, 1, 0x2f3, 0, records)

    def test_pushed_addresses_follow_the_resource_ids(self):
        # metal2vulkan's resources::fields: 8-byte words after the last ID.
        none = [stage([]), stage([])]
        self.assertEqual([dynamic.pushed_offset(none, k) for k in (0, 29)], [0, 232])
        self.assertEqual(dynamic.push_bytes(none, 30), 240)
        textures = [dict(stage([]), textures=0x1ffff), stage([])]
        self.assertEqual(dynamic.push_bytes(textures), 72)
        self.assertEqual(dynamic.pushed_offset(textures, 0), 72)
        odd = [dict(stage([]), textures=0x3ffff), stage([])]
        self.assertEqual(dynamic.push_bytes(odd), 76)
        self.assertEqual(dynamic.pushed_offset(odd, 1), 88)

    def test_push_window_holds_ids_and_addresses(self):
        specs, records, _ = pair(31, 31)
        format = (["PIPE_FORMAT_B8G8R8A8_UNORM"], [15], 1)
        specs[0]["textures"], specs[1]["first"] = 0x3, 2
        dynamic.encode(specs, *format, 32, 1, 0x2f3, 0, records)
        specs[0]["textures"], specs[1]["first"] = 0x7, 3
        with self.assertRaisesRegex(ValueError, "pushed buffer addresses exceed the 256-byte push window"):
            dynamic.encode(specs, *format, 32, 1, 0x2f3, 0, records)


if __name__ == "__main__":
    unittest.main()
