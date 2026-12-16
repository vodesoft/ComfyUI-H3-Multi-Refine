"""Tests for the ComfyUI nodes: crop, stitch, debug overlay, part-matrix."""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_nodes, make_keypoints, make_person  # noqa: E402

h3 = load_nodes()

W = H = 256
N = 3


def rand_images(n=N):
    torch.manual_seed(0)
    return torch.rand((n, H, W, 3))


class TestMultiRefineCrop(unittest.TestCase):
    def test_hands_variable_batch(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        crop = h3.H3MultiRefineCrop()
        crops, xform, rep, cw, ch, fc = crop.execute(
            imgs, kp, "hands", 2.5, 32, 128, 128, 0.3, 0.5, 0.5, 15, True, 0.5)
        # 2 hands per frame -> 2N crops
        self.assertEqual(crops.shape[0], 2 * N)
        self.assertEqual(len(xform["metas"]), 2 * N)
        self.assertEqual(fc, N)
        self.assertIn("hand L", rep)
        self.assertIn("hand R", rep)

    def test_offscreen_guard_skips(self):
        imgs = rand_images()
        # right hand off-screen
        kp = make_keypoints(N, hand_r=(400, 60))
        crop = h3.H3MultiRefineCrop()
        crops, xform, rep, _, _, _ = crop.execute(
            imgs, kp, "hands", 2.5, 32, 128, 128, 0.3, 0.5, 0.5, 15, True, 0.5)
        self.assertEqual(crops.shape[0], N)  # only left hand
        self.assertIn("offscreen_skipped", rep)

    def test_no_instances_placeholder(self):
        imgs = rand_images()
        kp = [{"people": [], "canvas_width": W, "canvas_height": H} for _ in range(N)]
        crop = h3.H3MultiRefineCrop()
        crops, xform, rep, _, _, _ = crop.execute(
            imgs, kp, "hands", 2.5, 32, 128, 128, 0.3, 0.5, 0.5, 15, True, 0.5)
        self.assertEqual(crops.shape[0], 1)  # placeholder
        self.assertEqual(len(xform["metas"]), 0)
        self.assertIn("WARNING", rep)


class TestMultiRefineStitch(unittest.TestCase):
    def test_pastes_each_crop_back(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        crop = h3.H3MultiRefineCrop()
        crops, xform, _, _, _, _ = crop.execute(
            imgs, kp, "hands", 2.5, 32, 128, 128, 0.3, 0.5, 0.5, 15, True, 0.5)
        refined = torch.full_like(crops, 0.9)  # stand-in refine, distinct from base
        stitch = h3.H3MultiRefineStitch()
        (out,) = stitch.execute(imgs, refined, xform, 8, 12, False, 1.0)
        self.assertEqual(out.shape, imgs.shape)
        diff = (out - imgs).abs().sum(dim=(1, 2, 3))
        self.assertTrue(all(d > 0 for d in diff.tolist()))

    def test_background_untouched(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        crop = h3.H3MultiRefineCrop()
        crops, xform, _, _, _, _ = crop.execute(
            imgs, kp, "face", 2.5, 32, 128, 128, 0.3, 0.5, 0.5, 15, True, 0.5)
        refined = torch.full_like(crops, 0.9)
        stitch = h3.H3MultiRefineStitch()
        (out,) = stitch.execute(imgs, refined, xform, 0, 0, False, 1.0)
        # a far corner should be unchanged (face is central)
        self.assertAlmostEqual(float((out[0, 0, 0] - imgs[0, 0, 0]).abs().sum()), 0.0, places=4)


class TestPoseDebugOverlay(unittest.TestCase):
    def test_draws_and_reports(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        ov = h3.H3PoseDebugOverlay()
        out, rep = ov.execute(imgs, kp, True, True, True, False, 3, True, True, 0.5, 0.5, 15, 0.3)
        self.assertEqual(out.shape, imgs.shape)
        self.assertTrue(float((out - imgs).abs().sum()) > 0)  # something drawn
        self.assertIn("hands: drawn", rep)
        self.assertIn("feet: drawn", rep)

    def test_offscreen_skipped_in_report(self):
        imgs = rand_images()
        kp = make_keypoints(N, hand_r=(400, 60))
        ov = h3.H3PoseDebugOverlay()
        _, rep = ov.execute(imgs, kp, False, True, False, False, 3, True, True, 0.5, 0.5, 15, 0.3)
        self.assertIn("offscreen_skipped", rep)


class TestPartMatrixPack(unittest.TestCase):
    def test_crop_boxes_are_square(self):
        """Aspect ratio must be preserved: every crop box is square (cells are square)."""
        imgs = rand_images()
        kp = make_keypoints(N)
        pack = h3.H3PartMatrixPack()
        _, xform, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        self.assertTrue(any(xform["part_meta"]))
        for meta in xform["part_meta"]:
            for name, (crop_box, part_box) in meta.items():
                cw = crop_box[2] - crop_box[0]
                ch = crop_box[3] - crop_box[1]
                self.assertAlmostEqual(cw, ch, places=3, msg=f"{name} crop not square")

    def test_fade_margin_grows_crop(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        pack = h3.H3PartMatrixPack()
        _, x0, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 0, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        _, x1, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 64, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        for m0, m1 in zip(x0["part_meta"], x1["part_meta"]):
            for name in m0:
                b0, b1 = m0[name][0], m1[name][0]
                area0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
                area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                self.assertGreater(area1, area0, msg=f"{name} not grown by fade_margin")

    def test_matrix_shape_and_cells(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        pack = h3.H3PartMatrixPack()
        matrix, xform, rep, mw, mh, fc = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        self.assertEqual((mw, mh), (1024, 512))
        self.assertEqual(matrix.shape, (N, 512, 1024, 3))
        self.assertEqual(fc, N)
        # face and a hand cell are filled (not the gray fill)
        face_cell = matrix[0, 0:512, 0:512, :]
        self.assertGreater(float(face_cell.std()), 0.01)
        hand_cell = matrix[0, 0:256, 512:768, :]
        self.assertGreater(float(hand_cell.std()), 0.01)

    def test_offscreen_cell_stays_gray(self):
        imgs = rand_images()
        kp = make_keypoints(N, hand_r=(400, 60))
        pack = h3.H3PartMatrixPack()
        matrix, _, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        # hand R occupies the first limb cell (left of the 2x2 block)
        handR_cell = matrix[0, 0:256, 512:768, :]
        self.assertAlmostEqual(float(handR_cell.mean()), 0.5, places=2)

    def test_fill_color(self):
        imgs = rand_images()
        kp = [{"people": [], "canvas_width": W, "canvas_height": H} for _ in range(N)]
        pack = h3.H3PartMatrixPack()
        matrix, _, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "black")
        # no parts detected -> whole matrix is the black fill
        self.assertAlmostEqual(float(matrix.mean()), 0.0, places=3)


class TestPartMatrixUnstick(unittest.TestCase):
    def test_pastes_parts_back(self):
        imgs = rand_images()
        kp = make_keypoints(N)
        pack = h3.H3PartMatrixPack()
        matrix, xform, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        refined = 1.0 - matrix  # stand-in refine
        unstick = h3.H3PartMatrixUnstick()
        (out,) = unstick.execute(imgs, refined, xform, 8, 12, False, 1.0)
        self.assertEqual(out.shape, imgs.shape)
        diff = (out - imgs).abs().sum(dim=(1, 2, 3))
        self.assertTrue(all(d > 0 for d in diff.tolist()))

    def test_short_refined_batch_does_not_crash(self):
        """A refine chain that returns fewer frames than the base batch must not
        raise; the missing frames are left as the base images."""
        imgs = rand_images()
        kp = make_keypoints(N)
        pack = h3.H3PartMatrixPack()
        matrix, xform, _, _, _, _ = pack.execute(
            imgs, kp, 512, 256, 1.5, 2.0, 2.0, 32, 5, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        short = matrix[: N - 1]  # one frame short
        unstick = h3.H3PartMatrixUnstick()
        (out,) = unstick.execute(imgs, short, xform, 8, 12, False, 1.0)
        self.assertEqual(out.shape, imgs.shape)
        # The last frame has no refined data -> must equal the base exactly.
        self.assertTrue(torch.equal(out[N - 1], imgs[N - 1]))


if __name__ == "__main__":
    unittest.main()