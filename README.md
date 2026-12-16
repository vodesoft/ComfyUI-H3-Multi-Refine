# ComfyUI-H3-Multi-Refine

**A ComfyUI custom node set that refines small body parts — hands, feet, and face — in MiniMax H3 video.**

MiniMax H3 renders body parts poorly when they occupy a small fraction of the frame. This is a
property of part-size-in-frame, not of output resolution, so it persists at 720p and above: a hand
twenty pixels across comes back as a smudge, a distant face as a blur. These nodes detect the part
on every frame, crop to it so it fills a canvas, let H3 re-generate it, and composite the result
back into the original video.

This pack generalises the crop → refine → stitch pattern of
[ComfyUI-H3-FaceRefine](https://github.com/) from faces to **hands, feet, face, and the whole
person**, driven by [DWPose](https://github.com/IDEA-Research/DWPose) whole-body keypoints. Because
DWPose re-detects the body on every frame, there is no object-ID persistence problem (unlike
tracking-based approaches, which lose an object when it leaves the frame and return).

---

## Why per-part rectangles, not one big box

A pose can put the two hands metres apart in the frame. A single "hands" bounding box would be a
huge rectangle with two tiny hands in the corners — refining it wastes the canvas and drags half the
body into the crop. So **hands and feet are tracked as one rectangle per side**:

- `hands` → `hand L` and `hand R`, each cropped and refined separately.
- `feet` → `foot L` and `foot R`, each cropped and refined separately.

Each side gets its own tight crop, its own pass through H3, and its own paste-back. A spread pose
gets two small refined regions instead of one large wasted one.

---

## How it works

```mermaid
flowchart LR
    V[Load video] --> D["DWPose whole-body<br/>(POSE_KEYPOINT)"]
    D --> C["Multi-Refine Crop<br/>per-part rectangles"]
    C --> R["H3 img2img refine<br/>(your model chain)"]
    R --> S["Multi-Refine Stitch<br/>paste back"]
    S --> O[Output video]
```

1. **DWPose** estimates 133 whole-body keypoints per frame (body, face, hands, feet).
2. **Multi-Refine Crop** turns the keypoints into one crop per visible part instance, each resized to
   a square canvas so the part fills it.
3. Your **H3 img2img chain** refines each crop (the same UNET → LoRA → sampler → VAE-decode path as
   the face-refine workflows).
4. **Multi-Refine Stitch** pastes each refined crop back into its source frame, with a feathered mask
   and optional colour match so the seam disappears.

The crop node emits a **variable batch** — one crop per visible instance across all frames — and the
transform carries the metadata (`frame`, part box, crop box) needed to paste each crop back into the
right frame. For hands/feet the refine batch is up to twice the frame count (each side refined
separately); that is the cost of per-part rectangles.

---

## Installation

### Requirements

| | |
|---|---|
| ComfyUI with MiniMax H3 support | H3's nodes are core; you need a build recent enough to have them |
| [ComfyUI_DWposeDeluxe](https://github.com/) | supplies the `POSE_KEYPOINT` output that drives the crop. Its ONNX models (`yolox_l.onnx`, `dw-ll_ucoco_384.onnx`) live in the ComfyUI `models` tree |
| [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | only for the example/test workflows (`VHS_LoadVideo`, `VHS_VideoCombine`) |

The nodes themselves need no extra Python packages — they use `torch`, `numpy`, and (for overlay
labels) `Pillow`, all already present in a ComfyUI install.

> **GPU.** Set the DWPose node's `provider_type` to `GPU` and `precision` to `fp32` for a large speed-up
> over the CPU default. The first GPU run is slower while CUDA kernels initialise; later runs are fast.

---

## Quick start

The minimal graph is four nodes:

```
VHS_LoadVideo → DWposeDeluxeNode → H3MultiRefineCrop → (your H3 refine) → H3MultiRefineStitch → VHS_VideoCombine
```

- Feed `DWposeDeluxeNode`'s `keypoints` output into the crop node's `keypoints` input.
- Set `part` to `hands`, `feet`, `face`, or `person`.
- Run your H3 img2img chain on the `crops` output, then feed the refined crops and the `transform`
  into the stitch node along with the original frames as `base_images`.

To check that the geometry is right before wiring the real model, put an `ImageInvert` between the
crop and stitch: the inverted paste-back shows exactly where each part lands. See the
`TestMultiRefine_Geometry` workflow.

To verify detection visually, use the **H3 Pose Debug Overlay** node — it draws a labelled box per
part instance directly on your frames (green = face, orange = hands, red = feet, blue = person).

---

## Node reference

### H3 Multi-Refine Crop (DWPose)

Turns DWPose keypoints into one crop per visible part instance.

| Input | Default | What it does |
|---|---|---|
| `images` | — | The source frames (IMAGE). |
| `keypoints` | — | DWPose `POSE_KEYPOINT` output. |
| `part` | `person` | Which part to crop: `person`, `face`, `hands`, `feet`. Hands/feet yield one rectangle per side. |
| `crop_factor` | `2.5` | Crop side as a multiple of the part box. 2.0–3.0 keeps the part large while leaving context for a clean seam. |
| `canvas_width` / `canvas_height` | `768` | The square canvas each crop is resized to. Match your H3 refine resolution. |
| `confidence` | `0.3` | Minimum keypoint confidence to include in a box. |
| `face_margin` | `0.5` | For `face`: grow the box by this fraction of face height **upward** (forehead), plus 0.25× below (chin) and 0.5× sideways. DWPose's face region starts at the eye line, so the forehead needs this. |
| `face_confidence` | `0.5` | For `face`: minimum confidence for a landmark to count. DWPose builds its own face box from landmarks above **0.10**, which admits spurious landmarks when the face is lost; a higher value rejects them. |
| `min_face_kp` | `15` | For `face`: minimum number of high-confidence landmarks required. A real face has most of its 68 landmarks confident; a lost face has few. |
| `offscreen_guard` | `true` | Skip part instances whose box is mostly outside the frame, so frames without a visible part are not processed. |
| `min_visible` | `0.5` | Minimum fraction of the part box that must lie inside the frame. |

**Outputs:** `crops` (IMAGE, variable batch), `transform` (H3MULTIREFINE_XFORM), `report` (STRING),
`canvas_w`, `canvas_h`, `frame_count`.

The `report` tells you how many crops were produced per part and how many instances the off-screen
guard skipped — useful for tuning.

### H3 Multi-Refine Stitch

Pastes each refined crop back into its source frame.

| Input | Default | What it does |
|---|---|---|
| `base_images` | — | The original frames (IMAGE). |
| `refined_crops` | — | The refined crops (IMAGE), same order as the crop node's output. |
| `transform` | — | The transform from the crop node. |
| `feather` | `8` | Width of the linear fade ramp at the paste region's border, in source pixels. Sides clamped to the screen border do not fade. |
| `mask_dilation` | `12` | Unused (legacy rectangular paste); kept for workflow compatibility. |
| `colour_match` | `true` | Transfer the base region's mean/std onto the refined patch so the paste does not shift colour. |
| `blend` | `1.0` | 1.0 = fully replace the part region; lower = blend with the original. |

**Output:** `images` (IMAGE).

### H3 Pose Debug Overlay (DWPose)

Draws a labelled box per part instance on your frames, for verifying detection.

| Input | Default | What it does |
|---|---|---|
| `images` | — | The source frames (IMAGE). |
| `keypoints` | — | DWPose `POSE_KEYPOINT` output. |
| `show_face` / `show_hands` / `show_feet` / `show_person` | `true`/`true`/`true`/`false` | Which parts to draw. |
| `line_width` | `3` | Box outline thickness. |
| `labels` | `true` | Draw the part name (`hand L`, `foot R`, …) above each box. |
| `offscreen_guard` / `min_visible` | `true` / `0.5` | Same as the crop node. |
| `face_confidence` / `min_face_kp` | `0.5` / `15` | Same as the crop node. |
| `confidence` | `0.3` | Minimum keypoint confidence. |

**Outputs:** `images` (IMAGE), `report` (STRING, per-part drawn/skipped counts).

---

### H3 Part Matrix Pack / Unstick

The crop → refine → stitch pair above refines each part as a separate crop, so the refine batch is
up to 2× the frame count for hands/feet. The **Part-Matrix** flow packs every part of a frame into
ONE "matrix" frame (a grid), refines that single frame once, then unpacks and stitches each part
back — one H3 pass per frame regardless of how many parts are visible.

Layout (`face_left`): the face gets a large cell on the left; hands and feet occupy a 2×2 block on
the right.

```mermaid
flowchart LR
    V[Load video] --> D["DWPose whole-body<br/>(POSE_KEYPOINT)"]
    D --> P["Part Matrix Pack<br/>one grid frame per video frame"]
    P --> R["H3 img2img refine<br/>(your model chain)"]
    R --> U["Part Matrix Unstick<br/>paste each cell back"]
    U --> O[Output video]
```

#### H3 Part Matrix Pack

| Input | Default | What it does |
|---|---|---|
| `images` | — | The source frames (IMAGE). |
| `keypoints` | — | DWPose `POSE_KEYPOINT` output. |
| `face_cell` | `512` | Face cell size (px); the face gets more space than the limbs. |
| `limb_cell` | `256` | Hand/foot cell size (px). |
| `face_crop_factor` | `1.2` | Crop side as a multiple of the face box. |
| `hand_crop_factor` | `1.5` | Crop side as a multiple of each hand box. |
| `foot_crop_factor` | `1.5` | Crop side as a multiple of each foot box. |
| `fade_margin` | `32` | Extra space (source px) around the crop so the unstick fade zone lies outside the part. |
| `smooth_window` | `5` | Centered moving-average window (frames) over each part's box trajectory; 1 = off. |
| `confidence` | `0.3` | Minimum keypoint confidence for hands/person. |
| `face_confidence` | `0.5` | Minimum confidence for a face landmark to count. |
| `foot_confidence` | `0.5` | Minimum confidence for a foot keypoint. Keep at `confidence` or higher: lower values make DWPose detect false feet on trousers/clothing. |
| `min_face_kp` | `15` | Minimum number of high-confidence face landmarks required. |
| `offscreen_guard` / `min_visible` | `true` / `0.5` | Skip instances whose box is mostly outside the frame. |
| `fill` | `gray` | Fill colour for cells whose part is not detected. |

**Outputs:** `matrix` (IMAGE, one grid frame per source frame), `transform` (H3PARTMATRIX_XFORM),
`report` (STRING), `matrix_w`, `matrix_h`, `frame_count`.

#### H3 Part Matrix Unstick

Pastes each refined cell back into its source frame. The paste region is the **square crop zone**
(the whole cell's source area), not a rectangle derived from the part box, so the entire part —
including weak toe keypoints — is refined and stitched back. Detection is unchanged.

| Input | Default | What it does |
|---|---|---|
| `base_images` | — | The original frames (IMAGE). |
| `refined_matrix` | — | The refined matrix (IMAGE), same frame count as the base. |
| `transform` | — | The transform from the pack node. |
| `feather` | `8` | Width of the linear fade ramp at the paste region's border, in source pixels. Sides clamped to the screen border do not fade. |
| `mask_dilation` | `12` | Unused (legacy rectangular paste); kept for workflow compatibility. |
| `colour_match` | `true` | Transfer the base region's mean/std onto the refined patch. Set `false` to keep the refined colours exactly (e.g. for visualisation). |
| `blend` | `1.0` | 1.0 = fully replace the paste region; lower = blend with the original. |

**Output:** `images` (IMAGE).

**Border behaviour.** A paste-region side that is clamped to the screen border (e.g. feet at the
frame bottom) has no original image outside it to blend into, so it is excluded from the fade and
stays full strength to the edge; interior sides fade over `feather` pixels.

---

## Key concepts

**Off-screen guard.** A part is only processed when enough of it is actually in frame. When the face
is off-screen (an extreme close-up, a back view), DWPose still emits landmarks — sometimes spurious —
and its own face box can become garbage spanning the whole frame. The `face_confidence` +
`min_face_kp` gate rejects those, and `offscreen_guard` skips instances that are mostly outside the
frame. The result: a part is either cleanly drawn/refined or cleanly skipped, never a clipped sliver
or a box on the wrong body region.

**Face confidence gate.** DWPose's `face_threshold` defaults to 0.10, far too low to reject spurious
landmarks. This pack recomputes the face box from landmarks above `face_confidence` (default 0.5) and
requires at least `min_face_kp` of them, plus a size sanity check (a "face" spanning >90% of the frame
is rejected). Tune `face_confidence` down toward 0.3 / `min_face_kp` toward 10 if a real face loses
its box; raise them if garbage still appears.

**Per-side rectangles.** Hands and feet are tracked one rectangle per side, so spread poses get tight
per-part crops instead of one large union box.

---

## Gotchas

- **The refine batch is larger than the frame count** for hands/feet (up to 2×). Your H3 chain must
  handle the variable batch; it is just more images to refine.
- **Match the canvas to your refine resolution.** `canvas_width`/`canvas_height` should equal what your
  H3 img2img chain expects, or the crop is resampled twice.
- **DWPose must run with `show_feet`, `show_face`, and `show_hands` enabled**, or the corresponding
  keypoints are absent and those parts are never cropped.
- **The first GPU run is slow** (CUDA kernel init). Later runs are fast.
- **Feet at the frame edge** are often skipped by the off-screen guard. That is correct — there is
  nothing on-screen to refine — but it means feet are refined only when clearly visible.

---

## Credits

The crop → refine → stitch compositing approach (dilate-then-blur mask, crop-for-context-but-paste-
only-the-part) is taken from
**[ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack)** by
**[ltdrdata](https://github.com/ltdrdata)** and its video adaptation in
**ComfyUI-H3-FaceRefine**. Whole-body keypoints come from
**[DWPose](https://github.com/IDEA-Research/DWPose)** (IDEA Research), built on the RTMPose framework
with a YOLOX person detector.

---

## Licence

MIT.