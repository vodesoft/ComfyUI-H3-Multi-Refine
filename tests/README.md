# Tests

Permanent unit tests for the ComfyUI-H3-Multi-Refine nodes and helpers.
Built on the Python standard library (`unittest`) — no extra dependencies beyond
what ComfyUI already needs (`torch`, `numpy`).

## Run

From the pack root (the folder containing `nodes.py`):

```
python -m unittest discover -s tests -v
```

Use the ComfyUI venv Python (it has `torch`):

```
<ComfyUI>/.venv/Scripts/python.exe -m unittest discover -s tests -v
```

`pytest` also collects these tests if you prefer it (`pytest tests`), but it is
not required.

## Layout

| File | Covers |
|---|---|
| `loader.py` | Loads `nodes.py` once; synthetic DWPose person/keypoint generators |
| `test_helpers.py` | Keypoint helpers (`_parse_keypoints`, `_pick_person`, `_looks_normalized`, `_bbox_from_triplets`, `_expand_face_box`, `_box_visible`, `_matrix_cells`, `_round32`) and `_part_instances` (per-side hands/feet, face confidence gate, whole-frame safety net) |
| `test_nodes.py` | `H3MultiRefineCrop`, `H3MultiRefineStitch`, `H3PoseDebugOverlay`, `H3PartMatrixPack`, `H3PartMatrixUnstick` |

## Conventions

- Synthetic keypoints use the COCO-WholeBody layout DWPose emits (body 0–17,
  feet 18–23, face 24–91, hands 92–132); coordinates are absolute pixels.
- Image tests use `torch.rand` (non-uniform) so a refined/pasted region is
  distinguishable from the base.
- The face gate is tested both ways: a real face (many high-confidence landmarks)
  is accepted; a lost face (low-confidence or too-few landmarks, or a whole-frame
  spread) is rejected.