# ComfyUI-H3-Multi-Refine
# Generalized crop-refine-stitch for MiniMax H3 video, driven by DWPose keypoints.
#
# The H3-FaceRefine pack is face-only (crop sized from face height, insightface identity,
# H3FACEXFORM transform). This pack generalizes the same crop -> img2img refine -> stitch
# pattern to arbitrary body parts (face / hands / feet / whole person) using DWPose
# whole-body keypoints, which are detected per-frame and therefore have no object-ID
# persistence problem (unlike SAM tracking).
#
# Keypoint contract (from ComfyUI_DWposeDeluxe, COCO-WholeBody layout):
#   POSE_KEYPOINT = list (or JSON string) of per-frame dicts:
#     frame = {"people": [person, ...], "canvas_width": W, "canvas_height": H}
#     person = {
#       "pose_keypoints_2d":      [x,y,conf]*24   # idx 0-17 body, 18-23 feet (if show_feet)
#       "face_keypoints_2d":      [x,y,conf]*68   # idx 24-91
#       "hand_left_keypoints_2d": [x,y,conf]*21   # idx 92-112
#       "hand_right_keypoints_2d":[x,y,conf]*20   # idx 113-132
#       "face_box": [x_min,y_min,x_max,y_max]     # precomputed, absolute px
#     }
#   Coordinates are absolute pixels in the source frame.
#
# Instance model:
#   Each frame yields zero or more part *instances*. "hands" and "feet" produce one
#   instance per side (left/right) so a spread pose gets tight per-part rectangles
#   instead of one huge union box. An off-screen guard skips instances whose box is
#   mostly outside the frame, so frames without a visible part are not processed.

import json
import math

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Keypoint helpers
# ---------------------------------------------------------------------------

def _parse_keypoints(keypoints):
    """POSE_KEYPOINT may arrive as a Python list or a JSON string."""
    if isinstance(keypoints, str):
        try:
            return json.loads(keypoints)
        except Exception:
            return []
    if isinstance(keypoints, dict):
        # Some paths wrap the list; unwrap {"people": ...} style single frame.
        return [keypoints]
    return keypoints or []


def _pick_person(frame):
    """Choose the most prominent person (most body keypoints above zero)."""
    people = frame.get("people", []) if isinstance(frame, dict) else []
    if not people:
        return None
    best, best_score = None, -1.0
    for person in people:
        pose = person.get("pose_keypoints_2d", []) or []
        score = sum(1 for i in range(2, len(pose), 3) if pose[i] > 0)
        if score > best_score:
            best_score, best = score, person
    return best


def _looks_normalized(triplets):
    """Heuristic: if every coordinate is <= 1.5 the data is normalized 0-1."""
    if not triplets:
        return False
    m = 0.0
    for i in range(0, len(triplets), 3):
        m = max(m, abs(triplets[i]), abs(triplets[i + 1]))
    return m <= 1.5


def _bbox_from_triplets(triplets, confidence, W, H, normalize):
    """Bounding box (x1,y1,x2,y2) in absolute pixels from [x,y,conf,...] triplets."""
    xs, ys = [], []
    for i in range(0, len(triplets) - 2, 3):
        x, y, c = triplets[i], triplets[i + 1], triplets[i + 2]
        if c < confidence:
            continue
        if normalize:
            x, y = x * W, y * H
        xs.append(x)
        ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _expand_face_box(bbox, face_margin, W, H):
    """DWPose's face_box spans roughly eyes-to-chin; grow it so the crop starts
    above the eyes (forehead/hairline) and keeps a little chin/neck below."""
    x1, y1, x2, y2 = bbox
    fw, fh = x2 - x1, y2 - y1
    y1 -= fh * face_margin            # forehead / hairline
    y2 += fh * face_margin * 0.25     # chin / neck
    x1 -= fw * face_margin * 0.5
    x2 += fw * face_margin * 0.5
    return (max(0.0, x1), max(0.0, y1), min(float(W), x2), min(float(H), y2))


def _box_visible(box, W, H, min_visible):
    """True if at least min_visible fraction of the box lies inside the frame."""
    x1, y1, x2, y2 = box
    ix1, iy1 = max(0.0, x1), max(0.0, y1)
    ix2, iy2 = min(float(W), x2), min(float(H), y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    return (inter / area) >= min_visible


def _part_instances(person, part, confidence, W, H, face_margin=0.5,
                    face_confidence=0.5, min_face_kp=15, foot_confidence=0.5):
    """Return a list of part instances for one person: [{"name", "box"}, ...].

    hands/feet yield one instance per side so spread poses get tight rectangles.

    The face box is computed from HIGH-confidence face keypoints rather than
    DWPose's precomputed face_box: DWPose builds face_box from any keypoint above
    face_threshold (default 0.10), so when the face is lost (extreme close-up or
    back view) it emits spurious low-confidence landmarks and a garbage box.
    Requiring >= min_face_kp landmarks above face_confidence rejects those.
    """
    if person is None:
        return []

    pose = person.get("pose_keypoints_2d", []) or []
    normalize = _looks_normalized(pose)
    n_kp = len(pose) // 3

    def kp(idx):
        if idx < n_kp:
            return [pose[idx * 3], pose[idx * 3 + 1], pose[idx * 3 + 2]]
        return None

    instances = []

    if part == "person":
        box = _bbox_from_triplets(pose, confidence, W, H, normalize)
        if box:
            instances.append({"name": "person", "box": box})

    elif part == "face":
        fkp = person.get("face_keypoints_2d", []) or []
        xs, ys = [], []
        for i in range(0, len(fkp) - 2, 3):
            x, y, c = fkp[i], fkp[i + 1], fkp[i + 2]
            if normalize:
                x, y = x * W, y * H
            if c >= face_confidence:
                xs.append(x)
                ys.append(y)
        if len(xs) >= min_face_kp:
            raw = (min(xs), min(ys), max(xs), max(ys))
            rw, rh = raw[2] - raw[0], raw[3] - raw[1]
            # Safety net: a face spanning ~the whole frame is garbage, not a face.
            if rw <= 0.9 * W and rh <= 0.9 * H:
                instances.append({"name": "face", "box": _expand_face_box(raw, face_margin, W, H)})

    elif part == "hands":
        for key, name in (("hand_left_keypoints_2d", "hand L"),
                          ("hand_right_keypoints_2d", "hand R")):
            hkp = person.get(key, []) or []
            box = _bbox_from_triplets(hkp, confidence, W, H, normalize)
            if box:
                instances.append({"name": name, "box": box})

    elif part == "feet":
        # COCO-WholeBody: RAnkle=10, LAnkle=13; right toes 21-23, left toes 18-20.
        # Feet use their own threshold (`foot_confidence`): toe/heel keypoints are
        # often weak, and filtering them at the global `confidence` shrinks the box
        # to the ankle, leaving the toes outside the refined region; too low a value
        # admits false feet on trousers/clothing.
        for ankle, toes, name in ((10, (21, 22, 23), "foot R"),
                                  (13, (18, 19, 20), "foot L")):
            triplets = []
            a = kp(ankle)
            if a:
                triplets += a
            for t in toes:
                tt = kp(t)
                if tt:
                    triplets += tt
            if not triplets:
                continue
            box = _bbox_from_triplets(triplets, foot_confidence, W, H, normalize)
            if box:
                instances.append({"name": name, "box": box})

    return instances


def _expand_bbox(bbox, crop_factor, W, H):
    """Expand bbox around its center by crop_factor, clamped to the frame."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cw, ch = bw * crop_factor, bh * crop_factor
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    nx1, ny1 = cx - cw / 2.0, cy - ch / 2.0
    nx2, ny2 = cx + cw / 2.0, cy + ch / 2.0
    nx1 = max(0.0, nx1)
    ny1 = max(0.0, ny1)
    nx2 = min(float(W), nx2)
    ny2 = min(float(H), ny2)
    if nx2 <= nx1 or ny2 <= ny1:
        return (0.0, 0.0, float(W), float(H))
    return (nx1, ny1, nx2, ny2)


def _grow_box(box, margin):
    """Grow the box by `margin` px on all sides (no clamping)."""
    x1, y1, x2, y2 = box
    return (x1 - margin, y1 - margin, x2 + margin, y2 + margin)


def _aspect_box(box, aspect):
    """Expand the box around its center so width/height == aspect (no clamping).

    Used to match the crop to the destination cell's aspect ratio WITHOUT
    stretching: the shorter side is extended, the longer side is kept.
    """
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if bw >= bh * aspect:
        nh = bw / aspect
        return (x1, cy - nh / 2.0, x2, cy + nh / 2.0)
    nw = bh * aspect
    return (cx - nw / 2.0, y1, cx + nw / 2.0, y2)


def _crop_resize_padded(img, box, cw, ch, fill_val):
    """Crop img [H,W,C] (float 0-1) at box (float px, may extend outside the
    frame), resize to (cw,ch). The out-of-frame region is painted with
    `fill_val` AFTER resizing: during the resize it is edge-replicated, so the
    bilinear footprint cannot blend the fill colour into in-frame pixels near
    the frame boundary.

    The box aspect ratio is preserved: callers square/aspect-match the box
    first, so no stretching happens here.
    """
    x1, y1, x2, y2 = box
    H, W = img.shape[0], img.shape[1]
    ix1, iy1 = int(math.floor(x1)), int(math.floor(y1))
    ix2, iy2 = int(math.ceil(x2)), int(math.ceil(y2))
    iw, ih = max(1, ix2 - ix1), max(1, iy2 - iy1)
    canvas = torch.empty((ih, iw, img.shape[2]), device=img.device, dtype=img.dtype)
    px1, py1 = max(0, ix1), max(0, iy1)
    px2, py2 = min(W, ix2), min(H, iy2)
    if px2 > px1 and py2 > py1:
        canvas[py1 - iy1:py2 - iy1, px1 - ix1:px2 - ix1, :] = img[py1:py2, px1:px2, :]
        # Replicate the in-frame edges outward so the resize cannot blend fill
        # colour into in-frame pixels near the frame boundary.
        left = px1 - ix1
        right = iw - (px2 - ix1)
        top = py1 - iy1
        bottom = ih - (py2 - iy1)
        if left > 0:
            canvas[:, :left, :] = canvas[:, left:left + 1, :]
        if right > 0:
            last_col = px2 - ix1 - 1
            canvas[:, -right:, :] = canvas[:, last_col:last_col + 1, :]
        if top > 0:
            canvas[:top, :, :] = canvas[top:top + 1, :, :]
        if bottom > 0:
            last_row = py2 - iy1 - 1
            canvas[-bottom:, :, :] = canvas[last_row:last_row + 1, :, :]
    else:
        canvas.fill_(fill_val)
    resized = F.interpolate(canvas.unsqueeze(0).permute(0, 3, 1, 2), size=(ch, cw),
                            mode="bilinear", align_corners=False)
    out = resized.permute(0, 2, 3, 1).squeeze(0).clamp(0.0, 1.0)
    # Paint the fill colour into cell regions that map entirely outside the
    # frame (round inward so in-frame pixels are never touched).
    sx = cw / iw
    sy = ch / ih
    tx = (px1 - ix1) * sx   # cell col where source x=0 falls
    bx = (px2 - ix1) * sx   # cell col where source x=W falls
    ty = (py1 - iy1) * sy   # cell row where source y=0 falls
    by = (py2 - iy1) * sy   # cell row where source y=H falls
    n_top = max(0, min(int(math.floor(ty)), ch))
    n_left = max(0, min(int(math.floor(tx)), cw))
    b_start = max(0, min(int(math.ceil(by)), ch))
    r_start = max(0, min(int(math.ceil(bx)), cw))
    if n_top:
        out[:n_top, :, :] = fill_val
    if b_start < ch:
        out[b_start:, :, :] = fill_val
    if n_left:
        out[:, :n_left, :] = fill_val
    if r_start < cw:
        out[:, r_start:, :] = fill_val
    return out


# ---------------------------------------------------------------------------
# Crop node
# ---------------------------------------------------------------------------

class H3MultiRefineCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "keypoints": ("POSE_KEYPOINT",),
                "part": (["person", "face", "hands", "feet"], {"default": "person"}),
                "crop_factor": ("FLOAT", {"default": 2.5, "min": 1.2, "max": 8.0, "step": 0.1,
                    "tooltip": "Crop side as a multiple of the part bounding box. 2.0-3.0 keeps the "
                               "part large in the canvas while leaving context for a clean seam."}),
                "fade_margin": ("INT", {"default": 32, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Extra space (source px) around the crop so the stitch feather/fade zone "
                               "lies outside the part instead of eating into it."}),
                "canvas_width": ("INT", {"default": 768, "min": 128, "max": 1344, "step": 32}),
                "canvas_height": ("INT", {"default": 768, "min": 128, "max": 1344, "step": 32}),
                "confidence": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "Minimum keypoint confidence to include in the bounding box."}),
                "face_margin": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.5, "step": 0.05,
                    "tooltip": "For part=face: grow the face box by this fraction of face height "
                               "UPWARD (forehead), plus 0.25x below (chin) and 0.5x sideways."}),
                "face_confidence": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "For part=face: minimum confidence for a face landmark to count. DWPose's "
                               "own face_box uses 0.10, which admits spurious landmarks when the face is "
                               "lost (close-up / back view); a higher value rejects them."}),
                "min_face_kp": ("INT", {"default": 15, "min": 0, "max": 68, "step": 1,
                    "tooltip": "For part=face: minimum number of high-confidence face landmarks required. "
                               "A real face has most of its 68 landmarks confident; a lost face has few."}),
                "offscreen_guard": ("BOOLEAN", {"default": True,
                    "tooltip": "Skip part instances whose box is mostly outside the frame, so frames "
                               "without a visible part are not processed."}),
                "min_visible": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Minimum fraction of the part box that must lie inside the frame."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "H3MULTIREFINE_XFORM", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("crops", "transform", "report", "canvas_w", "canvas_h", "frame_count")
    FUNCTION = "execute"
    CATEGORY = "MiniMax H3/Multi Refine"

    def execute(self, images, keypoints, part, crop_factor, fade_margin, canvas_width, canvas_height,
                confidence, face_margin, face_confidence, min_face_kp, offscreen_guard, min_visible):
        data = _parse_keypoints(keypoints)
        N, H, W, C = images.shape

        crops, metas = [], []
        skipped_offscreen = 0
        per_part = {}

        for i in range(N):
            frame = data[i] if i < len(data) else {}
            person = _pick_person(frame)
            for inst in _part_instances(person, part, confidence, W, H, face_margin,
                                        face_confidence, min_face_kp):
                box = inst["box"]
                if offscreen_guard and not _box_visible(box, W, H, min_visible):
                    skipped_offscreen += 1
                    continue
                crop_box = _expand_bbox(box, crop_factor, W, H)
                crop_box = _grow_box(crop_box, fade_margin)
                # Match the canvas aspect WITHOUT stretching: extend the shorter side.
                crop_box = _aspect_box(crop_box, canvas_width / canvas_height)
                crops.append(_crop_resize_padded(images[i], crop_box, canvas_width, canvas_height, 0.5))
                metas.append((i, box, crop_box))
                per_part[inst["name"]] = per_part.get(inst["name"], 0) + 1

        report = [f"H3MultiRefineCrop: part={part} frames={N} src={W}x{H} canvas={canvas_width}x{canvas_height}"]
        counts = ", ".join(f"{k}={v}" for k, v in sorted(per_part.items())) or "none"
        report.append(f"crops={len(crops)} [{counts}] offscreen_skipped={skipped_offscreen}")

        if not crops:
            # Keep the batch non-empty so downstream nodes stay valid; stitch is a no-op.
            crops.append(torch.zeros((canvas_height, canvas_width, C)))
            report.append("WARNING: no visible part instances; emitted 1 placeholder crop")

        crops_tensor = torch.stack(crops, dim=0)
        transform = {
            "canvas": (canvas_width, canvas_height),
            "src_size": (W, H),
            "frames": N,
            "metas": metas,
            "part": part,
        }
        return crops_tensor, transform, "\n".join(report), canvas_width, canvas_height, N


# ---------------------------------------------------------------------------
# Stitch node
# ---------------------------------------------------------------------------

def _colour_match(src, dst):
    """Transfer dst's mean/std onto src (per channel), clamped."""
    s_mean = src.mean(axis=(0, 1), keepdims=True)
    s_std = src.std(axis=(0, 1), keepdims=True) + 1e-6
    d_mean = dst.mean(axis=(0, 1), keepdims=True)
    d_std = dst.std(axis=(0, 1), keepdims=True) + 1e-6
    matched = (src - s_mean) * (d_std / s_std) + d_mean
    return np.clip(matched, 0.0, 1.0)


def _paste_region(out, i, part_box, crop_box, refined, cw, ch, W, H,
                  feather, mask_dilation, colour_match, blend):
    """Paste the refined crop (the square crop zone) back into frame i of `out`.

    The paste region is `crop_box` clamped to the frame; `part_box` and
    `mask_dilation` are unused (legacy rectangular paste)."""
    cbx1, cby1, cbx2, cby2 = crop_box
    cbw, cbh = cbx2 - cbx1, cby2 - cby1
    if cbw <= 0 or cbh <= 0:
        return
    sx = cw / cbw
    sy = ch / cbh

    # Square paste-back: the paste region is the (square) crop box clamped to the
    # frame, so the whole cell zone - which contains the entire part - is used
    # instead of a rectangle derived from the part box. Detection is unchanged;
    # part_box/mask_dilation are not used here.
    dx1 = int(max(0, math.floor(cbx1)))
    dy1 = int(max(0, math.floor(cby1)))
    dx2 = int(min(W, math.ceil(cbx2)))
    dy2 = int(min(H, math.ceil(cby2)))
    if dx2 <= dx1 or dy2 <= dy1:
        return
    # Extraction in CELL pixels, derived from the frame-clamped paste region so
    # the two always correspond. Cell pixels that straddle the frame boundary are
    # partially out-of-frame fill (grey), so plain floor/ceil rounding can bleed
    # grey into the patch when the crop box extends outside the frame. Clamp the
    # extraction to the fully-in-frame cell range instead: round inward there.
    fx1 = (dx1 - cbx1) * sx
    fy1 = (dy1 - cby1) * sy
    fx2 = (dx2 - cbx1) * sx
    fy2 = (dy2 - cby1) * sy
    # Cell coordinates of the frame edges, clamped to the cell.
    cx0 = min(max(0.0, -cbx1 * sx), float(cw))
    cy0 = min(max(0.0, -cby1 * sy), float(ch))
    cx1 = min(max(0.0, (float(W) - cbx1) * sx), float(cw))
    cy1 = min(max(0.0, (float(H) - cby1) * sy), float(ch))
    fx1 = max(fx1, cx0)
    fy1 = max(fy1, cy0)
    fx2 = min(fx2, cx1)
    fy2 = min(fy2, cy1)
    rx1 = int(math.ceil(fx1))
    ry1 = int(math.ceil(fy1))
    rx2 = int(math.floor(fx2))
    ry2 = int(math.floor(fy2))
    if rx2 <= rx1 or ry2 <= ry1:
        return
    part_refined = refined[ry1:ry2, rx1:rx2, :]

    dst_h, dst_w = dy2 - dy1, dx2 - dx1
    if part_refined.shape[0] != dst_h or part_refined.shape[1] != dst_w:
        part_refined = F.interpolate(
            part_refined.unsqueeze(0).permute(0, 3, 1, 2), size=(dst_h, dst_w),
            mode="bilinear", align_corners=False
        ).permute(0, 2, 3, 1).squeeze(0).clamp(0.0, 1.0)

    patch_np = part_refined.cpu().numpy()
    if colour_match:
        base_region_np = out[i, dy1:dy2, dx1:dx2, :].cpu().numpy()
        patch_np = _colour_match(patch_np, base_region_np)

    # Paste mask: 1 over the whole square, ramping to 0 across its border by
    # `feather` so the square blends into the surrounding original image. A side
    # clamped to the screen border has no original image outside it to blend into,
    # so it is excluded from the fade and stays full strength to the edge.
    mask = np.ones((dst_h, dst_w), dtype=np.float32)
    if feather > 0 and dst_h > 1 and dst_w > 1:
        yy = np.arange(dst_h, dtype=np.float32)[:, None]
        xx = np.arange(dst_w, dtype=np.float32)[None, :]
        far = float(max(dst_w, dst_h)) + 1.0
        d_left = xx if dx1 > 0 else far
        d_right = (dst_w - 1) - xx if dx2 < W else far
        d_top = yy if dy1 > 0 else far
        d_bottom = (dst_h - 1) - yy if dy2 < H else far
        d_edge = np.minimum(np.minimum(d_left, d_right),
                            np.minimum(d_top, d_bottom))
        mask *= np.clip(d_edge / feather, 0.0, 1.0)
    mask = np.clip(mask, 0.0, 1.0) * blend
    mask = mask[:, :, None]

    base_region = out[i, dy1:dy2, dx1:dx2, :]
    patch_t = torch.from_numpy(patch_np).to(base_region.dtype).to(base_region.device)
    mask_t = torch.from_numpy(mask).to(base_region.dtype).to(base_region.device)
    out[i, dy1:dy2, dx1:dx2, :] = base_region * (1.0 - mask_t) + patch_t * mask_t


class H3MultiRefineStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_images": ("IMAGE",),
                "refined_crops": ("IMAGE",),
                "transform": ("H3MULTIREFINE_XFORM",),
                "feather": ("INT", {"default": 8, "min": 0, "max": 128, "step": 2,
                    "tooltip": "Width of the linear fade ramp at the paste region's border, in SOURCE pixels. "
                               "Sides clamped to the screen border do not fade."}),
                "mask_dilation": ("INT", {"default": 12, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Unused (legacy rectangular paste). Kept for workflow compatibility; the "
                               "square paste-back ignores it."}),
                "colour_match": ("BOOLEAN", {"default": True}),
                "blend": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "1.0 = fully replace the part region with the refined crop."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "execute"
    CATEGORY = "MiniMax H3/Multi Refine"

    def execute(self, base_images, refined_crops, transform, feather, mask_dilation, colour_match, blend):
        N, H, W, C = base_images.shape
        cw, ch = transform["canvas"]
        metas = transform.get("metas", [])

        out = base_images.clone()
        for j, (frame_idx, part_box, crop_box) in enumerate(metas):
            if j >= refined_crops.shape[0] or frame_idx >= N:
                break
            _paste_region(out, frame_idx, part_box, crop_box, refined_crops[j],
                          cw, ch, W, H, feather, mask_dilation, colour_match, blend)
        return (out,)


# ---------------------------------------------------------------------------
# Debug overlay node (verify hand/foot/face detection visually)
# ---------------------------------------------------------------------------

_PART_COLORS = {
    "face": (0.1, 0.9, 0.2),    # green
    "hands": (1.0, 0.65, 0.0),  # orange
    "feet": (1.0, 0.1, 0.1),    # red
    "person": (0.1, 0.5, 1.0),  # blue
}


def _draw_box(arr, box, color, width):
    """Draw a rectangle outline on a HxWx3 float numpy frame."""
    H, W = arr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    w = max(1, width)
    for t in range(w):
        ya, yb = max(0, y1 - t), min(H, y1 + t + 1)
        arr[ya:yb, x1:x2 + 1, :] = color
        ya, yb = max(0, y2 - t), min(H, y2 + t + 1)
        arr[ya:yb, x1:x2 + 1, :] = color
        xa, xb = max(0, x1 - t), min(W, x1 + t + 1)
        arr[y1:y2 + 1, xa:xb, :] = color
        xa, xb = max(0, x2 - t), min(W, x2 + t + 1)
        arr[y1:y2 + 1, xa:xb, :] = color


def _draw_label(arr, box, text):
    """Draw a small white label above the box (PIL if available, else skip)."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    img = Image.fromarray((arr * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    x = max(0, int(box[0]))
    y = max(0, int(box[1]) - 14)
    d.text((x, y), text, fill=(255, 255, 255))
    arr[:] = np.asarray(img).astype(np.float32) / 255.0


class H3PoseDebugOverlay:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "keypoints": ("POSE_KEYPOINT",),
                "show_face": ("BOOLEAN", {"default": True}),
                "show_hands": ("BOOLEAN", {"default": True}),
                "show_feet": ("BOOLEAN", {"default": True}),
                "show_person": ("BOOLEAN", {"default": False}),
                "line_width": ("INT", {"default": 3, "min": 1, "max": 12, "step": 1}),
                "labels": ("BOOLEAN", {"default": True}),
                "offscreen_guard": ("BOOLEAN", {"default": True,
                    "tooltip": "Skip instances whose box is mostly outside the frame."}),
                "min_visible": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "face_confidence": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "Minimum confidence for a face landmark to count (rejects spurious "
                               "landmarks when the face is lost)."}),
                "min_face_kp": ("INT", {"default": 15, "min": 0, "max": 68, "step": 1,
                    "tooltip": "Minimum number of high-confidence face landmarks required."}),
                "confidence": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "execute"
    CATEGORY = "MiniMax H3/Multi Refine"

    def execute(self, images, keypoints, show_face, show_hands, show_feet, show_person,
                line_width, labels, offscreen_guard, min_visible, face_confidence, min_face_kp, confidence):
        data = _parse_keypoints(keypoints)
        N, H, W, C = images.shape

        parts = []
        if show_face:
            parts.append("face")
        if show_hands:
            parts.append("hands")
        if show_feet:
            parts.append("feet")
        if show_person:
            parts.append("person")

        out = images.clone()
        report = [f"H3PoseDebugOverlay: frames={N} src={W}x{H} parts={','.join(parts) or 'none'}"]
        for part in parts:
            color = _PART_COLORS[part]
            drawn, skipped = 0, 0
            for i in range(N):
                frame = data[i] if i < len(data) else {}
                person = _pick_person(frame)
                for inst in _part_instances(person, part, confidence, W, H, 0.5,
                                            face_confidence, min_face_kp):
                    box = inst["box"]
                    if offscreen_guard and not _box_visible(box, W, H, min_visible):
                        skipped += 1
                        continue
                    arr = out[i].cpu().numpy()
                    _draw_box(arr, box, color, line_width)
                    if labels:
                        _draw_label(arr, box, inst["name"])
                    out[i] = torch.from_numpy(arr)
                    drawn += 1
            report.append(f"{part}: drawn={drawn}" + (f" offscreen_skipped={skipped}" if skipped else ""))

        return (out, "\n".join(report))


# ---------------------------------------------------------------------------
# Part-Matrix pack / unstick
#
# Instead of refining each part as a separate crop (N parts x frames H3 passes),
# pack every part of a frame into ONE "matrix" frame (a grid), refine that single
# frame once, then unpack and stitch each part back. The face gets a larger cell
# than the hands/feet. Layout (face_left): face cell on the left, hands+feet in a
# 2x2 block on the right.
# ---------------------------------------------------------------------------

def _round32(x):
    return int(((x + 31) // 32) * 32)


def _matrix_cells(face_cell, limb_cell):
    """face_left layout: face cell on the left, hands+feet in a 2x2 block right.
    Right-side parts come first (visually left) so cell order matches the
    on-screen left-to-right arrangement of the person."""
    fc, lc = face_cell, limb_cell
    return {
        "face":   (0,       0,       fc,          fc),
        "hand R": (fc,      0,       fc + lc,     lc),
        "hand L": (fc + lc, 0,       fc + 2 * lc, lc),
        "foot R": (fc,      lc,      fc + lc,     2 * lc),
        "foot L": (fc + lc, lc,      fc + 2 * lc, 2 * lc),
    }


def _all_named_instances(person, confidence, W, H, face_confidence, min_face_kp,
                         foot_confidence=0.5):
    """Raw {name: box} for face, hand L, hand R, foot L, foot R (no off-screen
    guard — the caller applies it AFTER temporal smoothing, so interpolation
    across briefly-lost frames still works)."""
    result = {}
    if person is None:
        return result
    for inst in _part_instances(person, "face", confidence, W, H, 0.5, face_confidence, min_face_kp):
        result["face"] = inst["box"]
    for inst in _part_instances(person, "hands", confidence, W, H):
        result[inst["name"]] = inst["box"]
    for inst in _part_instances(person, "feet", confidence, W, H,
                                foot_confidence=foot_confidence):
        result[inst["name"]] = inst["box"]
    return result


def _smooth_tracks(tracks, window):
    """Temporally smooth per-frame {name: box} dicts to kill detection micro-jitter.

    Per part name: build the box trajectory over all frames (linear interpolation
    across gaps where the part was not detected, hold at the edges), then apply a
    CENTERED moving average of `window` frames (non-causal, so no lag — we process
    the whole clip offline). Frames where the part was not detected stay absent.
    window <= 1 returns the input unchanged.
    """
    N = len(tracks)
    if window <= 1 or N == 0:
        return tracks
    names = sorted({name for t in tracks for name in t})
    out = [dict(t) for t in tracks]
    half = window // 2
    for name in names:
        known = [(i, t[name]) for i, t in enumerate(tracks) if name in t]
        if not known:
            continue
        traj = [None] * N
        for i, b in known:
            traj[i] = b
        first_i, first_b = known[0]
        last_i, last_b = known[-1]
        for i in range(first_i):
            traj[i] = first_b
        for i in range(last_i + 1, N):
            traj[i] = last_b
        for k in range(len(known) - 1):
            i0, b0 = known[k]
            i1, b1 = known[k + 1]
            for i in range(i0 + 1, i1):
                t = (i - i0) / float(i1 - i0)
                traj[i] = tuple(b0[j] + (b1[j] - b0[j]) * t for j in range(4))
        for i in range(N):
            lo, hi = max(0, i - half), min(N, i + half + 1)
            vals = [traj[j] for j in range(lo, hi)]
            if name in tracks[i]:
                # Only frames where the part was actually detected get a box;
                # the value is smoothed using the interpolated trajectory.
                out[i][name] = tuple(sum(v[j] for v in vals) / len(vals) for j in range(4))
    return out


class H3PartMatrixPack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "keypoints": ("POSE_KEYPOINT",),
                "face_cell": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 32,
                    "tooltip": "Face cell size (px). The face gets more space than the limbs."}),
                "limb_cell": ("INT", {"default": 256, "min": 64, "max": 512, "step": 32,
                    "tooltip": "Hand/foot cell size (px)."}),
                "face_crop_factor": ("FLOAT", {"default": 1.2, "min": 1.2, "max": 8.0, "step": 0.1,
                    "tooltip": "Crop side as a multiple of the face box."}),
                "hand_crop_factor": ("FLOAT", {"default": 1.5, "min": 1.2, "max": 8.0, "step": 0.1,
                    "tooltip": "Crop side as a multiple of each hand box."}),
                "foot_crop_factor": ("FLOAT", {"default": 1.5, "min": 1.2, "max": 8.0, "step": 0.1,
                    "tooltip": "Crop side as a multiple of each foot box."}),
                "fade_margin": ("INT", {"default": 32, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Extra space (source px) around the crop so the unstick feather/fade zone "
                               "lies outside the part instead of eating into it."}),
                "smooth_window": ("INT", {"default": 5, "min": 1, "max": 61, "step": 2,
                    "tooltip": "Centered moving-average window (frames) over each part's box trajectory. "
                               "1 = off. Smooths detection micro-jitter so crops stay stable across frames."}),
                "confidence": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 0.95, "step": 0.05}),
                "face_confidence": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
                "foot_confidence": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.95, "step": 0.05,
                    "tooltip": "Confidence threshold for foot keypoints. Keep at `confidence` or higher: "
                               "lower values make DWPose detect false feet on trousers/clothing."}),
                "min_face_kp": ("INT", {"default": 15, "min": 0, "max": 68, "step": 1}),
                "offscreen_guard": ("BOOLEAN", {"default": True}),
                "min_visible": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fill": (["gray", "black", "white"], {"default": "gray",
                    "tooltip": "Fill colour for cells whose part is not detected."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "H3PARTMATRIX_XFORM", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("matrix", "transform", "report", "matrix_w", "matrix_h", "frame_count")
    FUNCTION = "execute"
    CATEGORY = "MiniMax H3/Multi Refine"

    def execute(self, images, keypoints, face_cell, limb_cell, face_crop_factor, hand_crop_factor,
                foot_crop_factor, fade_margin, smooth_window, confidence, face_confidence,
                foot_confidence, min_face_kp, offscreen_guard, min_visible, fill):
        data = _parse_keypoints(keypoints)
        N, H, W, C = images.shape
        cells = _matrix_cells(face_cell, limb_cell)
        mw = _round32(face_cell + 2 * limb_cell)
        mh = _round32(max(face_cell, 2 * limb_cell))
        fill_val = {"gray": 0.5, "black": 0.0, "white": 1.0}[fill]

        # Pass 1: raw per-frame boxes. Pass 2: temporal smoothing (kills jitter).
        # Pass 3: off-screen guard + crop.
        raw_tracks = []
        for i in range(N):
            frame = data[i] if i < len(data) else {}
            raw_tracks.append(_all_named_instances(_pick_person(frame), confidence, W, H,
                                                  face_confidence, min_face_kp, foot_confidence))
        tracks = _smooth_tracks(raw_tracks, smooth_window)

        matrix_frames, part_meta_per_frame = [], []
        counts = {}
        for i in range(N):
            insts = tracks[i]
            if offscreen_guard:
                insts = {k: b for k, b in insts.items() if _box_visible(b, W, H, min_visible)}
            mat = torch.full((mh, mw, C), fill_val, device=images.device, dtype=images.dtype)
            meta = {}
            for name, (cx1, cy1, cx2, cy2) in cells.items():
                box = insts.get(name)
                if box is None:
                    continue
                if name.startswith("face"):
                    cf = face_crop_factor
                elif name.startswith("hand"):
                    cf = hand_crop_factor
                else:  # foot
                    cf = foot_crop_factor
                crop_box = _expand_bbox(box, cf, W, H)
                crop_box = _grow_box(crop_box, fade_margin)
                cw, ch = cx2 - cx1, cy2 - cy1
                # Match the cell aspect WITHOUT stretching: extend the shorter side,
                # pad out-of-frame regions with the fill colour.
                crop_box = _aspect_box(crop_box, cw / ch)
                mat[cy1:cy2, cx1:cx2, :] = _crop_resize_padded(images[i], crop_box, cw, ch, fill_val)
                meta[name] = (crop_box, box)
                counts[name] = counts.get(name, 0) + 1
            matrix_frames.append(mat)
            part_meta_per_frame.append(meta)

        matrix = torch.stack(matrix_frames, dim=0)
        transform = {
            "matrix_size": (mw, mh),
            "cells": cells,
            "part_meta": part_meta_per_frame,
            "src_size": (W, H),
            "frames": N,
        }
        report = [f"H3PartMatrixPack: frames={N} src={W}x{H} matrix={mw}x{mh} "
                  f"face_cell={face_cell} limb_cell={limb_cell} smooth={smooth_window}"]
        counts_str = ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none"
        report.append(f"packed [{counts_str}]")
        return matrix, transform, "\n".join(report), mw, mh, N


class H3PartMatrixUnstick:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_images": ("IMAGE",),
                "refined_matrix": ("IMAGE",),
                "transform": ("H3PARTMATRIX_XFORM",),
                "feather": ("INT", {"default": 8, "min": 0, "max": 128, "step": 2,
                    "tooltip": "Width of the linear fade ramp at the paste region's border, in SOURCE pixels. "
                               "Sides clamped to the screen border do not fade."}),
                "mask_dilation": ("INT", {"default": 12, "min": 0, "max": 256, "step": 2,
                    "tooltip": "Unused (legacy rectangular paste). Kept for workflow compatibility; the "
                               "square paste-back ignores it."}),
                "colour_match": ("BOOLEAN", {"default": True}),
                "blend": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "execute"
    CATEGORY = "MiniMax H3/Multi Refine"

    def execute(self, base_images, refined_matrix, transform, feather, mask_dilation,
                colour_match, blend):
        N, H, W, C = base_images.shape
        cells = transform["cells"]
        part_meta = transform["part_meta"]

        out = base_images.clone()
        for i in range(N):
            if i >= refined_matrix.shape[0]:
                # The refine chain returned fewer frames than the base batch;
                # leave the remaining frames untouched instead of indexing out of range.
                break
            meta = part_meta[i] if i < len(part_meta) else {}
            for name, (crop_box, part_box) in meta.items():
                cell = cells.get(name)
                if cell is None:
                    continue
                cx1, cy1, cx2, cy2 = cell
                cw, ch = cx2 - cx1, cy2 - cy1
                cell_tensor = refined_matrix[i, cy1:cy2, cx1:cx2, :]
                _paste_region(out, i, part_box, crop_box, cell_tensor, cw, ch, W, H,
                              feather, mask_dilation, colour_match, blend)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "H3MultiRefineCrop": H3MultiRefineCrop,
    "H3MultiRefineStitch": H3MultiRefineStitch,
    "H3PoseDebugOverlay": H3PoseDebugOverlay,
    "H3PartMatrixPack": H3PartMatrixPack,
    "H3PartMatrixUnstick": H3PartMatrixUnstick,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3MultiRefineCrop": "H3 Multi-Refine Crop (DWPose)",
    "H3MultiRefineStitch": "H3 Multi-Refine Stitch",
    "H3PoseDebugOverlay": "H3 Pose Debug Overlay (DWPose)",
    "H3PartMatrixPack": "H3 Part Matrix Pack",
    "H3PartMatrixUnstick": "H3 Part Matrix Unstick",
}