"""Round-trip tests: verify pack -> unstick reconstructs the source video.

These are the geometry guard-rails for the Part-Matrix flow. The test video is a
multi-color pattern grid (high-frequency detail) so any placement/zoom error shows
up as a large difference, and the movement cases exercise the temporal smoothing
path. The identity round-trip (matrix fed back as its own "refined" input) must
reproduce the source; a regression here means the crop/paste geometry is broken
(e.g. the mask_dilation scale mismatch that stretched pasted content).
"""
import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_nodes, make_keypoints, make_person  # noqa: E402

h3 = load_nodes()

W = H = 256
N = 6

# Identity round-trip MAD ceiling. Square paste-back resamples the whole crop
# zone (larger than the old part-box rectangle; foot squares can cover ~half the
# frame), so identity blur on this high-frequency pattern grid rises to ~0.0074.
# Alignment is verified separately (best lag 0,0 for every part). The ceiling
# still catches gross geometry errors, which produce MAD far above this.
MAD_CEILING = 0.012

# Per-part region ceiling. Small parts near the frame edge (feet) pick up more
# crop->cell->paste resampling blur (~0.02); still far below a geometry error.
REGION_MAD_CEILING = 0.025


def make_pattern_grid_video(n=N, h=H, w=W, cell=32):
    """Multi-color pattern grid video (high-frequency detail for geometry checks)."""
    colors = [
        (0.9, 0.1, 0.1), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9), (0.9, 0.9, 0.1),
        (0.1, 0.9, 0.9), (0.9, 0.1, 0.9), (0.5, 0.5, 0.5), (0.2, 0.6, 0.9),
    ]
    video = torch.zeros((n, h, w, 3))
    for i in range(n):
        for gy in range(0, h, cell):
            for gx in range(0, w, cell):
                ci = (gy // cell + gx // cell) % len(colors)
                video[i, gy:min(gy + cell, h), gx:min(gx + cell, w), :] = torch.tensor(colors[ci])
    return video


def make_uniform_video(n=2, h=H, w=W, color=(0.2, 0.4, 0.8)):
    """Uniform-colour video: no content blending anywhere, so any pixel that
    drifts toward the grey fill is a fill-bleed artifact."""
    video = torch.full((n, h, w, 3), 0.0)
    video[:, :, :, :] = torch.tensor(color)
    return video


def make_moving_keypoints(n=N, w=W, h=H, amplitude=30):
    """Keypoints whose hands/feet/face oscillate across frames (exercises smoothing)."""
    frames = []
    for i in range(n):
        t = i / max(1, n - 1)
        dx = amplitude * math.sin(2 * math.pi * t)
        p = make_person(
            W=w, H=h,
            hand_l=(40 + dx, 60),
            hand_r=(200 - dx, 60),
            foot_l=(60 + dx / 2, 220),
            foot_r=(190 - dx / 2, 220),
            face_c=(128 + dx / 3, 35),
        )
        frames.append({"people": [p], "canvas_width": w, "canvas_height": h})
    return frames


def roundtrip(video, kp, smooth_window=5):
    """pack -> unstick with the matrix fed back as its own refined input."""
    pack = h3.H3PartMatrixPack()
    matrix, xform, rep, mw, mh, fc = pack.execute(
        video, kp, 512, 256, 1.5, 2.0, 2.0, 32, smooth_window, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
    unstick = h3.H3PartMatrixUnstick()
    (out,) = unstick.execute(video, matrix, xform, 8, 12, False, 1.0)
    return out, xform


class TestRoundTrip(unittest.TestCase):
    def test_static_roundtrip_reconstructs(self):
        video = make_pattern_grid_video()
        out, _ = roundtrip(video, make_keypoints(N))
        mad = float((out - video).abs().mean())
        self.assertLess(mad, MAD_CEILING,
                        f"static round-trip MAD {mad:.4f} too high (geometry broken?)")

    def test_moving_roundtrip_reconstructs(self):
        video = make_pattern_grid_video()
        out, _ = roundtrip(video, make_moving_keypoints())
        mad = float((out - video).abs().mean())
        self.assertLess(mad, MAD_CEILING,
                        f"moving round-trip MAD {mad:.4f} too high (geometry broken?)")

    def test_smoothing_off_matches_smoothing_on(self):
        """Smoothing must not change the reconstructed geometry (it cancels out)."""
        video = make_pattern_grid_video()
        kp = make_moving_keypoints()
        out_off, _ = roundtrip(video, kp, smooth_window=1)
        out_on, _ = roundtrip(video, kp, smooth_window=5)
        # Both reconstruct the source; they should agree with each other closely.
        self.assertLess(float((out_off - out_on).abs().mean()), MAD_CEILING)

    def test_background_untouched(self):
        """Regions far from every part must be bit-identical to the source."""
        video = make_pattern_grid_video()
        out, _ = roundtrip(video, make_keypoints(N))
        # top-left corner is far from face/hands/feet
        corner = (out[:, 0:12, 0:12, :] - video[:, 0:12, 0:12, :]).abs()
        self.assertAlmostEqual(float(corner.max()), 0.0, places=4)

    def test_no_fill_bleed_wide_face_at_top_edge(self):
        """A wide face box crossing the top frame edge must not bleed the fill
        colour into the pasted patch, for every fill option. Regression:
        extraction bounds rounded with floor/ceil could include cell pixels
        straddling the frame boundary, which are partially out-of-frame fill.

        With a uniform background the identity round-trip reproduces it exactly
        (paste mask is 1 everywhere, extraction is uniform), so ANY deviation
        from the source is fill bleed."""
        W2 = H2 = 768
        bg = (0.2, 0.4, 0.8)
        p = make_person(W=W2, H=H2, face_c=(329.4, 18.6), hand_l=(150.2, 300.7),
                        hand_r=(500.6, 300.3), foot_l=(250.5, 700.4), foot_r=(450.7, 700.6))
        p["face_box"] = [118.4, -6.2, 540.6, 42.6]  # wide box crossing the top edge
        fkp = []
        for i in range(40):
            fkp += [329.4 + (i % 8) * 40 - 160, 18.6 + (i // 8) * 6 - 20, 0.9]
        p["face_keypoints_2d"] = fkp
        kp = [{"people": [p], "canvas_width": W2, "canvas_height": H2} for _ in range(2)]

        for fill in ("gray", "black", "white"):
            video = make_uniform_video(n=2, h=H2, w=W2, color=bg)
            pack = h3.H3PartMatrixPack()
            matrix, xform, rep, mw, mh, fc = pack.execute(
                video, kp, 512, 256, 1.5, 2.0, 2.0, 32, 1, 0.3, 0.5, 0.1, 15, True, 0.5, fill)
            unstick = h3.H3PartMatrixUnstick()
            (out,) = unstick.execute(video, matrix, xform, 8, 12, False, 1.0)
            dev = float((out - video).abs().max())
            self.assertLess(dev, 0.01,
                            f"fill '{fill}' bled into the pasted patch (max deviation {dev:.4f})")

    def test_no_fill_contamination_parts_at_frame_edges(self):
        """Parts near the frame edges must not pull the fill colour into
        in-frame pixels. Regression: the flat fill was blended into in-frame
        cell pixels by the bilinear resize footprint; the out-of-frame area is
        now edge-replicated during the resize and painted afterwards."""
        W2 = H2 = 768
        bg = (0.2, 0.4, 0.8)
        p = make_person(W=W2, H=H2, face_c=(400.3, 8.6), hand_l=(6.7, 300.3),
                        hand_r=(760.4, 300.7), foot_l=(300.6, 760.4), foot_r=(500.3, 760.6))
        kp = [{"people": [p], "canvas_width": W2, "canvas_height": H2} for _ in range(2)]

        for fill in ("gray", "black", "white"):
            video = make_uniform_video(n=2, h=H2, w=W2, color=bg)
            pack = h3.H3PartMatrixPack()
            matrix, xform, rep, mw, mh, fc = pack.execute(
                video, kp, 512, 256, 1.5, 2.0, 2.0, 32, 1, 0.3, 0.5, 0.1, 15, True, 0.5, fill)
            unstick = h3.H3PartMatrixUnstick()
            (out,) = unstick.execute(video, matrix, xform, 8, 12, False, 1.0)
            dev = float((out - video).abs().max())
            self.assertLess(dev, 0.01,
                            f"fill '{fill}' contaminated in-frame pixels near frame edges (dev {dev:.4f})")

    def test_feather_fades_patch_into_original_at_region_edge(self):
        """The paste mask must fade from the refined patch (over the whole square
        crop zone) to the original image at the square border, using `feather` as
        fade room. Regression: with rectangular paste the mask was uniformly 1 over
        the part box, so feather did nothing and the patch was hard-cut."""
        W2 = H2 = 256
        bg = 0.2
        video = make_uniform_video(n=1, h=H2, w=W2, color=(bg, bg, bg))
        kp = make_keypoints(1, W=W2, H=H2)
        pack = h3.H3PartMatrixPack()
        matrix, xform, rep, mw, mh, fc = pack.execute(
            video, kp, 512, 256, 1.5, 2.0, 2.0, 32, 1, 0.3, 0.5, 0.1, 15, True, 0.5, "gray")
        # Craft a "refined" matrix: paint the face cell with a distinct colour.
        refined = matrix.clone()
        cell = xform["cells"]["face"]
        refined[:, cell[1]:cell[3], cell[0]:cell[2], :] = 0.8

        unstick = h3.H3PartMatrixUnstick()
        (out,) = unstick.execute(video, refined, xform, 8, 24, False, 1.0)

        crop_box, part_box = xform["part_meta"][0]["face"]
        # Square paste region: crop box clamped to the frame.
        dx1 = int(max(0, math.floor(crop_box[0])))
        dy1 = int(max(0, math.floor(crop_box[1])))
        dx2 = int(min(W2, math.ceil(crop_box[2])))
        dy2 = int(min(H2, math.ceil(crop_box[3])))
        # Pixel just inside the square border: inside the region, in the fade ramp.
        mx = dx1 + 1
        my = (dy1 + dy2) // 2
        edge_val = float(out[0, my, mx].mean())
        self.assertLess(abs(edge_val - bg), 0.15,
                        f"square-border pixel {edge_val:.3f} should fade to original ({bg})")
        # Square centre must be fully refined.
        cx = int((crop_box[0] + crop_box[2]) / 2)
        cy = int((crop_box[1] + crop_box[3]) / 2)
        centre_val = float(out[0, cy, cx].mean())
        self.assertGreater(centre_val, 0.6,
                           f"square centre {centre_val:.3f} should be refined (0.8)")

    def test_no_fade_at_screen_border_when_square_is_clamped(self):
        """A paste-region side clamped to the screen border has no original image
        outside it to blend into, so it must NOT fade there - the refined patch stays
        full strength to the edge. Interior sides still fade. Regression: the feather
        ramp was applied to all four sides, painting a fade band along the screen
        border wherever the square was clipped (e.g. feet near the frame bottom)."""
        W = H = 128
        bg, refined_val = 0.2, 0.9
        out = torch.full((1, H, W, 3), bg)
        # Crop square extends below the frame -> bottom side clamps to H.
        crop_box = (8.0, 8.0, 120.0, 160.0)
        cw, ch = 112, 152  # sx = sy = 1, so no resampling
        refined = torch.full((ch, cw, 3), refined_val)
        part_box = (40.0, 90.0, 88.0, 120.0)  # unused by square paste
        h3._paste_region(out, 0, part_box, crop_box, refined, cw, ch, W, H,
                         32, 12, False, 1.0)

        # Bottom screen border (clamped side), horizontally centred: full strength.
        bottom_mid = float(out[0, H - 1, W // 2].mean())
        self.assertGreater(bottom_mid, 0.8,
                           f"screen-border pixel {bottom_mid:.3f} should be full-strength "
                           f"refined ({refined_val}), not faded")
        # Interior top edge: still fades to the original background.
        top_mid = float(out[0, 8, W // 2].mean())
        self.assertLess(abs(top_mid - bg), 0.05,
                        f"interior top-edge pixel {top_mid:.3f} should fade to original ({bg})")

    def test_no_fade_at_top_screen_border_when_square_is_clamped(self):
        """Same guarantee as the bottom case, mirrored: a square clipped at the TOP
        screen edge (e.g. a face near the frame top) must stay full strength there,
        while its interior bottom edge still fades. Guards the symmetry of the fix."""
        W = H = 128
        bg, refined_val = 0.2, 0.9
        out = torch.full((1, H, W, 3), bg)
        # Crop square extends above the frame -> top side clamps to 0.
        crop_box = (8.0, -20.0, 120.0, 100.0)
        cw, ch = 112, 120  # sx = sy = 1, so no resampling
        refined = torch.full((ch, cw, 3), refined_val)
        part_box = (40.0, 20.0, 88.0, 60.0)  # unused by square paste
        h3._paste_region(out, 0, part_box, crop_box, refined, cw, ch, W, H,
                         32, 12, False, 1.0)

        # Top screen border (clamped side), horizontally centred: full strength.
        top_mid = float(out[0, 0, W // 2].mean())
        self.assertGreater(top_mid, 0.8,
                           f"top screen-border pixel {top_mid:.3f} should be full-strength "
                           f"refined ({refined_val}), not faded")
        # Interior bottom edge: still fades to the original background.
        bottom_mid = float(out[0, 99, W // 2].mean())
        self.assertLess(abs(bottom_mid - bg), 0.05,
                        f"interior bottom-edge pixel {bottom_mid:.3f} should fade to original ({bg})")

    def test_no_fade_at_left_screen_border_when_square_is_clamped(self):
        """Square clipped at the LEFT screen edge stays full strength there; its
        interior right edge still fades. Mirrors the top/bottom cases."""
        W = H = 128
        bg, refined_val = 0.2, 0.9
        out = torch.full((1, H, W, 3), bg)
        # Crop square extends left of the frame -> left side clamps to 0.
        crop_box = (-20.0, 8.0, 100.0, 120.0)
        cw, ch = 120, 112  # sx = sy = 1, so no resampling
        refined = torch.full((ch, cw, 3), refined_val)
        part_box = (40.0, 40.0, 80.0, 90.0)  # unused by square paste
        h3._paste_region(out, 0, part_box, crop_box, refined, cw, ch, W, H,
                         32, 12, False, 1.0)

        # Left screen border (clamped side), vertically centred: full strength.
        left_mid = float(out[0, 64, 0].mean())
        self.assertGreater(left_mid, 0.8,
                           f"left screen-border pixel {left_mid:.3f} should be full-strength "
                           f"refined ({refined_val}), not faded")
        # Interior right edge: still fades to the original background.
        right_mid = float(out[0, 64, 99].mean())
        self.assertLess(abs(right_mid - bg), 0.05,
                        f"interior right-edge pixel {right_mid:.3f} should fade to original ({bg})")

    def test_no_fade_at_right_screen_border_when_square_is_clamped(self):
        """Square clipped at the RIGHT screen edge stays full strength there; its
        interior left edge still fades. Mirrors the top/bottom cases."""
        W = H = 128
        bg, refined_val = 0.2, 0.9
        out = torch.full((1, H, W, 3), bg)
        # Crop square extends right of the frame -> right side clamps to W.
        crop_box = (28.0, 8.0, 148.0, 120.0)
        cw, ch = 120, 112  # sx = sy = 1, so no resampling
        refined = torch.full((ch, cw, 3), refined_val)
        part_box = (50.0, 40.0, 90.0, 90.0)  # unused by square paste
        h3._paste_region(out, 0, part_box, crop_box, refined, cw, ch, W, H,
                         32, 12, False, 1.0)

        # Right screen border (clamped side), vertically centred: full strength.
        right_mid = float(out[0, 64, 127].mean())
        self.assertGreater(right_mid, 0.8,
                           f"right screen-border pixel {right_mid:.3f} should be full-strength "
                           f"refined ({refined_val}), not faded")
        # Interior left edge: still fades to the original background.
        left_mid = float(out[0, 64, 28].mean())
        self.assertLess(abs(left_mid - bg), 0.05,
                        f"interior left-edge pixel {left_mid:.3f} should fade to original ({bg})")

    def test_paste_region_matches_source(self):
        """Inside each part box the reconstruction must stay close to the source."""
        video = make_pattern_grid_video()
        out, xform = roundtrip(video, make_keypoints(N))
        for i, meta in enumerate(xform["part_meta"]):
            for name, (crop_box, part_box) in meta.items():
                x1, y1 = max(0, int(part_box[0])), max(0, int(part_box[1]))
                x2, y2 = min(W, int(part_box[2])), min(H, int(part_box[3]))
                if x2 <= x1 or y2 <= y1:
                    continue
                region = (out[i, y1:y2, x1:x2, :] - video[i, y1:y2, x1:x2, :]).abs()
                self.assertLess(float(region.mean()), REGION_MAD_CEILING,
                                f"part {name} frame {i} region MAD too high")


if __name__ == "__main__":
    unittest.main()