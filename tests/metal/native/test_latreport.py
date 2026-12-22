import base64
import json
import random
import unittest

import latreport

MS = 1_000_000


def cb_line(recv, committed, start, end, done, size="1206x2622"):
    return (f"mtlvk cb 0x5: at {recv} {committed} {start} {end} {done} | encode 0.1 | commit->gpu start 0.1 | gpu 0.1 "
            f"| gpu end->done 0.1 | mirrors up 0.0 MB 0.0 ms down 0.0 MB 0.0 ms | 1 pass(es) [largest {size}] 3 draw(s)")


class LatReport(unittest.TestCase):
    def test_first_move_excludes_already_submitted_work_and_unrelated_feedback(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS], ["up", 0.8, 160 * MS]]
        frames = [{"seq": seq, "published": t * MS, "seen": (t + 1) * MS, "age_us": 5000, "changed": changed}
                  for seq, t, changed in [(1, 105, True), (2, 112, True), (3, 118, True), (4, 120, False), (5, 130, True)]]
        probe = [json.dumps({"probe": {"source": "dmabuf"}}), json.dumps({"gesture": 1, "events": events, "frames": frames})]
        viewer = [f"isim-view: presented {source} {seq} 1 {t * MS} {(t + 4) * MS}"
                  for source, seq, t in [("shm", 3, 119), ("dmabuf", 4, 121), ("dmabuf", 5, 132)]]
        _, rows, medians = latreport.report(probe, [cb_line(102*MS, 103*MS, 104*MS, 105*MS, 106*MS)], viewer)
        self.assertEqual(rows[0][1]["in->swap"], 5)
        self.assertIsNone(rows[0][1]["input->cb"])
        self.assertEqual(medians["total_photon"], 28)
        self.assertEqual(medians["cadence"][0][1]["presentations"], 2)

    def test_cadence_counts_one_refresh_per_timestamp(self):
        g = {"events": [["move", 0, MS], ["up", 0, 1001 * MS]]}
        presents = {i: (MS, MS + (i // 2) * 1000 * MS // 60) for i in range(120)}
        result = latreport.cadence(g, presents)
        self.assertEqual(result["feedback_count"], 120)
        self.assertEqual(result["coincident_feedback"], 60)
        self.assertEqual(result["presentations"], 60)
        self.assertEqual(result["fps"], 60)
        self.assertEqual(result["intervals_over_12_5ms"], 59)

    def test_cadence_retains_distinct_120hz_feedback(self):
        g = {"events": [["move", 0, MS], ["up", 0, 1001 * MS]]}
        presents = {i: (MS, MS + i * 1000 * MS // 120) for i in range(120)}
        result = latreport.cadence(g, presents)
        self.assertEqual(result["coincident_feedback"], 0)
        self.assertEqual(result["fps"], 120)
        self.assertLess(result["longest_gap_ms"], 8.334)
        self.assertEqual(result["intervals_over_12_5ms"], 0)

    def test_cadence_keeps_long_stalls_and_excludes_idle_time(self):
        g = {"events": [["move", 0, MS], ["up", 0, 1001 * MS]]}
        stamps = [0, 9, 17, 25, 425, 433, 1001, 1100]
        r = latreport.cadence(g, {i: (0, t * MS) for i, t in enumerate(stamps)})
        self.assertEqual(r["presentations"], 5)
        self.assertEqual(r["fps"], 5)
        self.assertEqual(r["p95_interval_ms"], 400)
        self.assertEqual(r["longest_gap_ms"], 568)
        self.assertEqual(r["intervals_over_12_5ms"], 1)
        self.assertEqual(r["coincident_feedback"], 0)
        self.assertEqual(latreport.cadence(g, {})["longest_gap_ms"], 1000)

    def test_bad_viewer_timing_is_rejected(self):
        line = "isim-view: presented dmabuf 1 1 20 30"
        for lines in ([line, line], [line.replace("20 30", "35 30")], [line.replace("1 1", "1 0")]):
            with self.assertRaises(SystemExit):
                latreport.viewer_presents(lines)

    def test_stages_follow_the_frame_and_its_command_buffer(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS], ["move", 0.80, 116 * MS]]
        frames = [
            {"seq": 7, "seen": 120 * MS, "published": 119 * MS, "age_us": 3000, "changed": False},
            {"seq": 8, "seen": 161 * MS, "published": 160 * MS, "age_us": 10000, "changed": True},
        ]
        probe = [json.dumps({"probe": {"sim_env_hz": "60"}}), json.dumps({"gesture": 0, "events": events, "frames": frames})]
        log = [
            cb_line(90 * MS, 91 * MS, 92 * MS, 93 * MS, 94 * MS),  # before the touch
            cb_line(140 * MS, 141 * MS, 142 * MS, 144 * MS, 145 * MS, "64x64"),  # not the screen
            cb_line(130 * MS, 131 * MS, 132 * MS, 133 * MS, 134 * MS),  # an earlier frame's
            cb_line(148 * MS, 149 * MS, 150 * MS, 152 * MS, 153 * MS),  # the frame's (submit at 150)
            cb_line(156 * MS, 157 * MS, 158 * MS, 159 * MS, 165 * MS),  # the next frame's, done after the publish
        ]
        head, rows, medians = latreport.report(probe, log)
        stages = rows[0][1]
        self.assertEqual(head["sim_env_hz"], "60")
        self.assertAlmostEqual(stages["input->cb"], 40.0)
        self.assertAlmostEqual(stages["encode"], 1.0)
        self.assertAlmostEqual(stages["gpu"], 2.0)
        self.assertAlmostEqual(stages["present"], 7.0)
        self.assertAlmostEqual(stages["seen"], 1.0)
        self.assertAlmostEqual(stages["total"], 53.0)
        self.assertAlmostEqual(medians["total"], 53.0)
        self.assertAlmostEqual(stages["in->swap"], 42.0)  # move at 108, submit at 160 - 10
        self.assertAlmostEqual(stages["swap->pub"], 10.0)
        self.assertAlmostEqual(stages["swap->cb"], -2.0)

    def test_the_frames_command_buffer_may_reach_mtlvk_after_its_swap_submit(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS]]
        frames = [{"seq": 8, "seen": 161 * MS, "published": 160 * MS, "age_us": 12000, "changed": True}]  # submit 148
        log = [cb_line(140 * MS, 141 * MS, 142 * MS, 143 * MS, 144 * MS),  # the frame before
               cb_line(151 * MS, 152 * MS, 153 * MS, 155 * MS, 156 * MS)]  # 3 ms after the submit, done before the publish
        _, rows, _ = latreport.report([json.dumps({"gesture": 0, "events": events, "frames": frames})], log)
        self.assertAlmostEqual(rows[0][1]["swap->cb"], 3.0)
        self.assertAlmostEqual(rows[0][1]["gpu"], 2.0)
        self.assertAlmostEqual(rows[0][1]["present"], 4.0)

    def test_without_a_command_buffer_the_frame_stages_remain(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS]]
        frames = [{"seq": 8, "seen": 161 * MS, "published": 160 * MS, "age_us": 4000, "changed": True}]
        _, rows, medians = latreport.report([json.dumps({"gesture": 0, "events": events, "frames": frames})], [])
        self.assertIsNone(rows[0][1]["gpu"])
        self.assertAlmostEqual(medians["in->swap"], 48.0)
        self.assertAlmostEqual(medians["swap->pub"], 4.0)
        self.assertNotIn("gpu", medians)

    def test_simfb_statistics_sum_over_gestures(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS]]
        g = lambda n: json.dumps({"gesture": n, "events": events, "frames": [],
                                  "simfb": {"copied": 2, "wait_ns": 4 * MS, "copy_ns": 6 * MS, "copy_max_ns": (n + 3) * MS}})
        _, _, medians = latreport.report([g(0), g(1)], [])
        fb = medians["simfb"]
        self.assertEqual(fb["copied"], 4)
        self.assertAlmostEqual(fb["wait_ms_per_copy"], 2.0)
        self.assertAlmostEqual(fb["copy_ms_per_copy"], 3.0)
        self.assertEqual(fb["copy_max_ns"], 4 * MS)

    def test_a_gesture_without_a_changed_frame_is_named_and_left_out(self):
        events = [["down", 0.82, 100 * MS], ["move", 0.81, 108 * MS]]
        probe = [json.dumps({"gesture": 3, "events": events, "frames": []})]
        head, rows, medians = latreport.report(probe, [])
        self.assertEqual(rows, [(3, "no changed frame")])
        self.assertEqual(medians, {})


    def test_drag_lag_is_fitted_from_the_content_shift(self):
        w, rows, lag = 300, 4, 37 * MS
        rnd = random.Random(1)
        world = [[rnd.randrange(256) for _ in range(w + 200)] for _ in range(rows)]
        strip = lambda s: base64.b64encode(bytes(v for r in world for v in r[s:s + w])).decode()
        # down at 0.82, 10 moves left 0.01 apart 8 ms apart, 10 back, up; the content follows 37 ms later
        xs = [0.82 - 0.01 * k for k in range(11)] + [0.82 - 0.01 * (10 - k) for k in range(1, 11)]
        events = [["down", 0.82, 100 * MS]] + [["move", x, 100 * MS + 8 * MS * k] for k, x in enumerate(xs[1:], 1)]
        events.append(["up", 0.82, events[-1][2] + 8 * MS])
        g = {"gesture": 0, "events": events, "base_strip": strip(0), "frames": []}
        for k in range(1, 60):
            t = 100 * MS + 4 * MS * k
            s = round(latreport.finger_at(events, w, t - lag))
            g["frames"].append({"seq": k, "seen": t + MS, "published": t, "age_us": 1000, "changed": s != 0,
                                "strip": strip(s)})
        head = {"ring": {"w": w}, "strip_rows": [0.2, 0.3, 0.4, 0.5]}
        r = latreport.drag_lag(g, w)
        self.assertAlmostEqual(r["lag"], 37, delta=2)
        self.assertAlmostEqual(r["lag_seen"], 38, delta=2)
        self.assertAlmostEqual(r["slope"], 1.0, delta=0.05)
        _, _, medians = latreport.report([json.dumps({"probe": head}), json.dumps(g)], [])
        self.assertAlmostEqual(medians["lag"], 37, delta=2)
        self.assertNotIn("lag_photon", medians)
        # the viewer showed every other frame, committing 2 ms after the publish, presented 6 ms after that
        viewer = [f"isim-view: presented dmabuf {f['seq']} 1 {f['published'] + 2 * MS} {f['published'] + 8 * MS}"
                  for f in g["frames"] if f["seq"] % 2 == 0]
        _, rows, medians = latreport.report([json.dumps({"probe": head}), json.dumps(g)], [], viewer)
        self.assertAlmostEqual(medians["lag_photon"], 45, delta=2.5)
        self.assertAlmostEqual(medians["vcommit->photon"], 6.0)
        self.assertAlmostEqual(medians["pub->vcommit"], 2.0)

    def test_content_that_does_not_follow_the_finger_has_no_lag(self):
        w = 200
        rnd = random.Random(3)
        events = [["down", 0.82, 0], ["move", 0.72, 80 * MS], ["move", 0.82, 160 * MS], ["up", 0.82, 168 * MS]]
        frame = lambda k: {"seq": k, "seen": k * 8 * MS, "published": k * 8 * MS, "age_us": 0, "changed": True,
                           "strip": base64.b64encode(bytes(rnd.randrange(256) for _ in range(4 * w))).decode()}
        g = {"gesture": 0, "events": events, "base_strip": frame(0)["strip"], "frames": [frame(k) for k in range(1, 22)]}
        self.assertIsInstance(latreport.drag_lag(g, w), str)

    def test_shift_finds_the_content_moved_left(self):
        rnd = random.Random(2)
        world = [[rnd.randrange(256) for _ in range(500)] for _ in range(2)]
        base = [r[100:400] for r in world]
        for s in (-30, 0, 7, 45):
            self.assertEqual(latreport.shift(base, [r[100 + s:400 + s] for r in world]), s)


if __name__ == "__main__":
    unittest.main()
