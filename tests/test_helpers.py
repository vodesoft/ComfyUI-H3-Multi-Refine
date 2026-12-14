"""Tests for keypoint helpers and part-instance extraction."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_nodes, make_person, kp3  # noqa: E402

h3 = load_nodes()

W = H = 256


class TestParseKeypoints(unittest.TestCase):
    def test_list_passthrough(self):
        data = [{"people": []}]
        self.assertIs(h3._parse_keypoints(data), data)

    def test_json_string(self):
        import json
        data = [{"people": [{"pose_keypoints_2d": []}]}]
        parsed = h3._parse_keypoints(json.dumps(data))
        self.assertEqual(len(parsed), 1)

    def test_bad_json_returns_empty(self):
        self.assertEqual(h3._parse_keypoints("{not json"), [])

    def test_dict_wrapped(self):
        d = {"people": [{"pose_keypoints_2d": []}]}
        self.assertEqual(h3._parse_keypoints(d), [d])

    def test_none_returns_empty(self):
        self.assertEqual(h3._parse_keypoints(None), [])


class TestPickPerson(unittest.TestCase):
    def test_picks_most_keypoints(self):
        few = {"pose_keypoints_2d": [1, 1, 0.9, 2, 2, 0.9]}          # 2 triplets
        many_pose = []
        for i in range(10):
            many_pose += kp3(i, i, 0.9)                                # 10 triplets
        many = {"pose_keypoints_2d": many_pose}
        frame = {"people": [few, many]}
        self.assertIs(h3._pick_person(frame), many)

    def test_empty_people(self):
        self.assertIsNone(h3._pick_person({"people": []}))
        self.assertIsNone(h3._pick_person({}))


class TestLooksNormalized(unittest.TestCase):
    def test_absolute(self):
        self.assertFalse(h3._looks_normalized([100, 200, 0.9]))

    def test_normalized(self):
        self.assertTrue(h3._looks_normalized([0.5, 0.4, 0.9]))

    def test_empty(self):
        self.assertFalse(h3._looks_normalized([]))


class TestBboxFromTriplets(unittest.TestCase):
    def test_bbox_and_confidence(self):
        # one low-conf point excluded
        t = [10, 20, 0.9, 30, 40, 0.1, 50, 60, 0.8]
        box = h3._bbox_from_triplets(t, 0.3, W, H, False)
        self.assertEqual(box, (10, 20, 50, 60))

    def test_all_low_conf_returns_none(self):
        t = [10, 20, 0.1]
        self.assertIsNone(h3._bbox_from_triplets(t, 0.3, W, H, False))

    def test_normalize_scales(self):
        t = [0.5, 0.5, 0.9]
        box = h3._bbox_from_triplets(t, 0.3, W, H, True)
        self.assertEqual(box, (128, 128, 128, 128))


class TestExpandFaceBox(unittest.TestCase):
    def test_forehead_expansion(self):
        # face box 60 tall, 40 wide (within frame); margin 0.5 -> top -30, bottom +7.5, sides -10/+10
        box = h3._expand_face_box((100, 150, 140, 210), 0.5, W, H)
        self.assertAlmostEqual(box[1], 120.0)   # top
        self.assertAlmostEqual(box[3], 217.5)   # bottom
        self.assertAlmostEqual(box[0], 90.0)    # left
        self.assertAlmostEqual(box[2], 150.0)   # right

    def test_clamped_to_frame(self):
        box = h3._expand_face_box((0, 0, 40, 40), 0.5, W, H)
        self.assertGreaterEqual(box[0], 0.0)
        self.assertGreaterEqual(box[1], 0.0)


class TestBoxVisible(unittest.TestCase):
    def test_inside(self):
        self.assertTrue(h3._box_visible((10, 10, 50, 50), W, H, 0.5))

    def test_outside(self):
        self.assertFalse(h3._box_visible((400, 400, 500, 500), W, H, 0.5))

    def test_partial_below_threshold(self):
        # box mostly off the right edge: only ~10% inside
        self.assertFalse(h3._box_visible((230, 10, 330, 50), W, H, 0.5))

    def test_partial_above_threshold(self):
        self.assertTrue(h3._box_visible((200, 10, 300, 50), W, H, 0.5))


class TestMatrixCells(unittest.TestCase):
    def test_face_left_layout(self):
        cells = h3._matrix_cells(512, 256)
        self.assertEqual(cells["face"], (0, 0, 512, 512))
        # right-side parts first (visually left)
        self.assertEqual(cells["hand R"], (512, 0, 768, 256))
        self.assertEqual(cells["hand L"], (768, 0, 1024, 256))
        self.assertEqual(cells["foot R"], (512, 256, 768, 512))
        self.assertEqual(cells["foot L"], (768, 256, 1024, 512))

    def test_round32(self):
        self.assertEqual(h3._round32(1024), 1024)
        self.assertEqual(h3._round32(100), 128)
        self.assertEqual(h3._round32(0), 0)


class TestPartInstances(unittest.TestCase):
    def test_person_single_instance(self):
        insts = h3._part_instances(make_person(), "person", 0.3, W, H)
        self.assertEqual(len(insts), 1)
        self.assertEqual(insts[0]["name"], "person")

    def test_hands_two_separate(self):
        insts = h3._part_instances(make_person(), "hands", 0.3, W, H)
        names = [i["name"] for i in insts]
        self.assertEqual(sorted(names), ["hand L", "hand R"])
        # left hand box is left of right hand box
        by_name = {i["name"]: i["box"] for i in insts}
        self.assertLess(by_name["hand L"][0], by_name["hand R"][0])

    def test_feet_two_separate(self):
        insts = h3._part_instances(make_person(), "feet", 0.3, W, H)
        names = [i["name"] for i in insts]
        self.assertEqual(sorted(names), ["foot L", "foot R"])
        by_name = {i["name"]: i["box"] for i in insts}
        # foot R (right side) is right of foot L
        self.assertGreater(by_name["foot R"][0], by_name["foot L"][0])

    def test_face_accepted_with_enough_landmarks(self):
        insts = h3._part_instances(make_person(face_conf=0.9, n_face_kp=40), "face", 0.3, W, H,
                                   0.5, 0.5, 15)
        self.assertEqual(len(insts), 1)
        self.assertEqual(insts[0]["name"], "face")

    def test_face_rejected_low_confidence(self):
        # landmarks below face_confidence -> not counted
        insts = h3._part_instances(make_person(face_conf=0.1, n_face_kp=40), "face", 0.3, W, H,
                                   0.5, 0.5, 15)
        self.assertEqual(len(insts), 0)

    def test_face_rejected_too_few_landmarks(self):
        insts = h3._part_instances(make_person(face_conf=0.9, n_face_kp=5), "face", 0.3, W, H,
                                   0.5, 0.5, 15)
        self.assertEqual(len(insts), 0)

    def test_face_rejected_whole_frame(self):
        # high-conf landmarks spread across the whole frame -> size safety net
        fkp = []
        for i in range(40):
            fkp += kp3(760.0 * (i % 40) / 39.0, 760.0 * ((i * 7) % 40) / 39.0, 0.9)
        p = make_person()
        p["face_keypoints_2d"] = fkp
        insts = h3._part_instances(p, "face", 0.3, W, H, 0.5, 0.5, 15)
        self.assertEqual(len(insts), 0)

    def test_feet_include_low_confidence_toes(self):
        """Foot box must span ankle->toes->heel even when the toe keypoints are
        low-confidence (between foot_confidence and the global confidence).
        Regression: toes filtered at the global confidence shrank the box to the
        ankle, leaving the toes outside the refined/pasted region."""
        p = make_person()
        pose = [0.0] * 72  # 24 triplets, zero confidence by default

        def set_kp(idx, x, y, c):
            pose[idx * 3], pose[idx * 3 + 1], pose[idx * 3 + 2] = x, y, c

        set_kp(10, 100.0, 150.0, 0.9)    # RAnkle
        set_kp(21, 120.0, 180.0, 0.15)   # RBigToe
        set_kp(22, 130.0, 185.0, 0.15)   # RSmallToe
        set_kp(23, 90.0, 175.0, 0.15)    # RHeel
        p["pose_keypoints_2d"] = pose

        # foot_confidence lowered explicitly: weak toes are included only when the
        # threshold is relaxed (default 0.3 would drop them to avoid false positives).
        insts = h3._part_instances(p, "feet", 0.3, W, H, foot_confidence=0.1)
        by_name = {i["name"]: i["box"] for i in insts}
        self.assertIn("foot R", by_name)
        box = by_name["foot R"]
        self.assertGreaterEqual(box[2], 125.0, "foot box misses the toes (x)")
        self.assertGreaterEqual(box[3], 180.0, "foot box misses the toes (y)")

    def test_foot_box_enlarged_by_foot_margin(self):
        """With no toe keypoints detected, foot_margin still enlarges the box so
        it covers the foot extent instead of collapsing to the ankle."""
        p = make_person()
        pose = [0.0] * 72  # 24 triplets, zero confidence by default

        def set_kp(idx, x, y, c):
            pose[idx * 3], pose[idx * 3 + 1], pose[idx * 3 + 2] = x, y, c

        set_kp(10, 100.0, 150.0, 0.9)   # RAnkle only; toes absent (conf 0)
        p["pose_keypoints_2d"] = pose

        insts = h3._part_instances(p, "feet", 0.3, W, H, foot_confidence=0.1, foot_margin=40)
        by_name = {i["name"]: i["box"] for i in insts}
        self.assertIn("foot R", by_name)
        box = by_name["foot R"]
        # ankle-only box grown by 40px each side -> (60,110,140,190)
        self.assertAlmostEqual(box[0], 60.0, places=1)
        self.assertAlmostEqual(box[1], 110.0, places=1)
        self.assertAlmostEqual(box[2], 140.0, places=1)
        self.assertAlmostEqual(box[3], 190.0, places=1)

    def test_no_person_returns_empty(self):
        self.assertEqual(h3._part_instances(None, "hands", 0.3, W, H), [])


class TestAspectBox(unittest.TestCase):
    def test_wide_box_grows_height_to_square(self):
        x1, y1, x2, y2 = h3._aspect_box((0, 0, 100, 50), 1.0)
        self.assertAlmostEqual(x2 - x1, 100.0)
        self.assertAlmostEqual(y2 - y1, 100.0)
        self.assertAlmostEqual((y1 + y2) / 2.0, 25.0)  # centered

    def test_tall_box_grows_width_to_square(self):
        x1, y1, x2, y2 = h3._aspect_box((0, 0, 50, 100), 1.0)
        self.assertAlmostEqual(x2 - x1, 100.0)
        self.assertAlmostEqual(y2 - y1, 100.0)
        self.assertAlmostEqual((x1 + x2) / 2.0, 25.0)

    def test_non_square_aspect_preserved(self):
        x1, y1, x2, y2 = h3._aspect_box((0, 0, 100, 50), 2.0)
        self.assertAlmostEqual((x2 - x1) / (y2 - y1), 2.0)

    def test_grow_box(self):
        self.assertEqual(h3._grow_box((10, 10, 20, 20), 5), (5, 5, 25, 25))


class TestSmoothTracks(unittest.TestCase):
    def test_window_one_is_identity(self):
        tracks = [{"hand L": (0, 0, 10, 10)}, {"hand L": (1, 1, 11, 11)}]
        self.assertEqual(h3._smooth_tracks(tracks, 1), tracks)

    def test_jitter_is_reduced(self):
        # alternating +-5 px jitter around a static box (center frame exact)
        tracks = []
        for i in range(9):
            d = 0 if i == 4 else (5 if i % 2 == 0 else -5)
            tracks.append({"hand L": (100 + d, 100 + d, 120 + d, 120 + d)})
        smoothed = h3._smooth_tracks(tracks, 5)
        raw_var = sum((t["hand L"][0] - 100) ** 2 for t in tracks)
        sm_var = sum((t["hand L"][0] - 100) ** 2 for t in smoothed)
        self.assertLess(sm_var, raw_var)
        # center frame stays exactly at the true position
        self.assertAlmostEqual(smoothed[4]["hand L"][0], 100.0, places=6)

    def test_gap_interpolation(self):
        # detected only on frames 0 and 4 -> middle frames stay absent, but the
        # detected frames are smoothed using the interpolated trajectory
        tracks = [{"hand L": (0, 0, 10, 10)}, {}, {}, {}, {"hand L": (40, 0, 50, 10)}]
        smoothed = h3._smooth_tracks(tracks, 3)
        for i in range(1, 4):
            self.assertNotIn("hand L", smoothed[i])
        # frame 0's smoothed box is pulled toward the interpolated frame 1
        self.assertGreater(smoothed[0]["hand L"][0], 0.0)
        self.assertLess(smoothed[0]["hand L"][0], 10.0)

    def test_edges_held(self):
        # detected only on frame 2 -> its smoothed box uses held neighbours
        tracks = [{}, {}, {"hand L": (20, 20, 30, 30)}, {}, {}]
        smoothed = h3._smooth_tracks(tracks, 3)
        self.assertEqual(smoothed[2]["hand L"], (20, 20, 30, 30))
        self.assertNotIn("hand L", smoothed[0])
        self.assertNotIn("hand L", smoothed[4])

    def test_absent_frames_stay_absent(self):
        tracks = [{"hand L": (0, 0, 10, 10)}, {}, {"hand L": (0, 0, 10, 10)}]
        smoothed = h3._smooth_tracks(tracks, 3)
        self.assertNotIn("hand L", smoothed[1])


class TestCropResizePadded(unittest.TestCase):
    def test_out_of_frame_region_filled(self):
        import torch
        img = torch.rand((64, 64, 3))
        # box extends outside the frame on top/left -> black fill there
        out = h3._crop_resize_padded(img, (-32, -32, 32, 32), 64, 64, 0.0)
        self.assertEqual(tuple(out.shape), (64, 64, 3))
        self.assertAlmostEqual(float(out[0:32, 0:32, :].mean()), 0.0, places=3)
        self.assertGreater(float(out[32:64, 32:64, :].mean()), 0.0)

    def test_fully_inside_frame_unchanged_fill(self):
        import torch
        img = torch.rand((64, 64, 3))
        out = h3._crop_resize_padded(img, (10, 10, 30, 30), 32, 32, 0.5)
        self.assertEqual(tuple(out.shape), (32, 32, 3))


if __name__ == "__main__":
    unittest.main()