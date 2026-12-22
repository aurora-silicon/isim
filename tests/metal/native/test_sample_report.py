import io
import unittest

import sample_report


MAPS = [
    "aaaa00000000-aaaa00100000 r-xp 00000000 00:1f 11 /kit/mtlvk",
    "ffff00000000-ffff00200000 r-xp 00010000 00:1f 12 /usr/lib/libvulkan.so.1",
    "ffff10000000-ffff10001000 rw-p 00000000 00:00 0 [heap]",
]


class SampleReport(unittest.TestCase):
    def test_parse_reads_samples_and_last_maps(self):
        text = ["mtlvk-samples 1 hz 997", "s 10 aaaa00000010 aaaa00000020 aaaa00000040 0", "maps-begin", "old", "maps-end",
                "s 11 ffff00000100 0", "maps-begin"] + MAPS + ["maps-end"]
        samples, maps = sample_report.parse(text)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0], (0x10, 0xaaaa00000010, 0xaaaa00000020, [0xaaaa00000040, 0]))
        self.assertEqual(maps, MAPS)

    def test_maps_place_addresses_in_files_with_their_offsets(self):
        m = sample_report.Maps(MAPS)
        self.assertEqual(m.find(0xaaaa00000010), ("/kit/mtlvk", 0x10))
        self.assertEqual(m.find(0xffff00000100), ("/usr/lib/libvulkan.so.1", 0x10100))
        self.assertIsNone(m.find(0xffff10000010))  # anonymous
        self.assertIsNone(m.find(0x1000))

    def test_vaddr_follows_the_load_segment(self):
        segs = [(0, 0, 0x1000), (0x1000, 0x11000, 0x2000)]
        self.assertEqual(sample_report.to_vaddr(segs, 0x800), 0x800)
        self.assertEqual(sample_report.to_vaddr(segs, 0x1800), 0x11800)

    def test_report_counts_self_and_inclusive_once_per_sample(self):
        samples = [(1, 0xffff00000100, 0, [0xaaaa00000044, 0xaaaa00000044]), (1, 0xaaaa00000010, 0, [])]
        out = io.StringIO()
        by_file, by_self, by_incl = sample_report.report(samples, MAPS, {}, out=out)
        self.assertEqual(by_file["libvulkan.so.1"], 1)
        self.assertEqual(by_file["mtlvk"], 1)
        # mtlvk is on both stacks but counted once in the first despite two frames
        self.assertEqual(by_incl["[mtlvk]"], 2)
        self.assertIn("2 samples", out.getvalue())

    def test_only_and_exclude_filter_whole_samples_by_frame_name(self):
        # three samples: libvulkan under mtlvk, mtlvk alone, libvulkan alone
        samples = [(1, 0xffff00000100, 0, [0xaaaa00000044]), (1, 0xaaaa00000010, 0, []), (1, 0xffff00000200, 0, [])]
        out = io.StringIO()
        by_file, _, _ = sample_report.report(samples, MAPS, {}, out=out, only=["mtlvk"], exclude=["libvulkan"])
        self.assertEqual(sum(by_file.values()), 1)
        self.assertEqual(by_file["mtlvk"], 1)
        self.assertIn("1 samples (of 3; 2 dropped", out.getvalue())
        out = io.StringIO()
        by_file, _, _ = sample_report.report(samples, MAPS, {}, out=out, exclude=["mtlvk", "libvulkan"])
        self.assertEqual(sum(by_file.values()), 0)
        self.assertIn("0 of 3 samples kept", out.getvalue())

    def test_nearest_symbol_is_the_one_at_or_below(self):
        table = [(0x100, "a"), (0x200, "b")]
        self.assertIsNone(sample_report.nearest(table, 0xff))
        self.assertEqual(sample_report.nearest(table, 0x100), "a")
        self.assertEqual(sample_report.nearest(table, 0x1ff), "a")
        self.assertEqual(sample_report.nearest(table, 0x5000), "b")

    def test_layers_follow_source_files_and_skip_libc_to_the_caller(self):
        self.assertEqual(sample_report.layer_of("libvulkan_aurora.so", None), "borealis")
        self.assertEqual(sample_report.layer_of("libvulkan.so.1", None), "loader")
        self.assertEqual(sample_report.layer_of("mtlvk", "/b/isim/external/metal2vulkan/crates/x/src/render.rs"), "runtime")
        self.assertEqual(sample_report.layer_of("mtlvk", "/b/isim/linux/mtlvk/src/conn.rs"), "mtlvk")
        self.assertIsNone(sample_report.layer_of("mtlvk", "/rustc/abc/library/core/src/ptr.rs"))
        self.assertIsNone(sample_report.layer_of("libc.so.6", None))
        maps = MAPS + ["ffff20000000-ffff20100000 r-xp 00000000 00:1f 13 /usr/lib/libc.so.6"]
        # libc under the loader counts for the loader; an unsymbolized mtlvk frame is no layer: "other"
        samples = [(1, 0xffff20000010, 0, [0xffff00000104]), (1, 0xffff00000100, 0, []), (1, 0xaaaa00000010, 0, [])]
        out = io.StringIO()
        sample_report.report(samples, maps, {}, out=out, per_draw=300)
        text = out.getvalue()
        self.assertRegex(text, r"66\.67%\s+loader\s+200 ns/draw")
        self.assertRegex(text, r"33\.33%\s+other\s+100 ns/draw")


if __name__ == "__main__":
    unittest.main()
