"""Shared test helpers: load nodes.py and build synthetic DWPose data.

nodes.py lives at the pack root (one level up from tests/). It is loaded once
and cached so every test module shares the same instance.
"""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_mod = None


def load_nodes():
    global _mod
    if _mod is None:
        spec = importlib.util.spec_from_file_location("h3mr_nodes", os.path.join(ROOT, "nodes.py"))
        _mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_mod)
    return _mod


# ---------------------------------------------------------------------------
# Synthetic DWPose data (COCO-WholeBody layout)
# ---------------------------------------------------------------------------

def kp3(x, y, c=0.9):
    return [x, y, c]


def make_person(W=256, H=256, hand_l=(40, 60), hand_r=(200, 60),
                foot_l=(60, 220), foot_r=(190, 220), face_c=(128, 35),
                face_conf=0.9, n_face_kp=40):
    """A whole-body person dict.

    idx 10 = RAnkle (near foot_r), idx 13 = LAnkle (near foot_l);
    feet 18-23 = LBigToe, LSmallToe, LHeel, RBigToe, RSmallToe, RHeel.
    """
    pose = []
    body = [(128, 40), (128, 90), (100, 90), (80, 120), (60, 150),
            (156, 90), (176, 120), (196, 150), (110, 150), (105, 185),
            foot_r, (146, 150), (150, 185), foot_l,
            (120, 30), (136, 30), (112, 25), (144, 25)]
    for (x, y) in body:
        pose += kp3(x, y)
    feet = [(foot_l[0] - 6, foot_l[1] + 6), (foot_l[0] + 6, foot_l[1] + 6), (foot_l[0], foot_l[1] - 6),
            (foot_r[0] - 6, foot_r[1] + 6), (foot_r[0] + 6, foot_r[1] + 6), (foot_r[0], foot_r[1] - 6)]
    for (x, y) in feet:
        pose += kp3(x, y)
    hl = []
    for (x, y) in [(hand_l[0] - 8, hand_l[1]), (hand_l[0] + 8, hand_l[1]), (hand_l[0], hand_l[1] - 8)]:
        hl += kp3(x, y)
    hr = []
    for (x, y) in [(hand_r[0] - 8, hand_r[1]), (hand_r[0] + 8, hand_r[1]), (hand_r[0], hand_r[1] - 8)]:
        hr += kp3(x, y)
    fkp = []
    for i in range(n_face_kp):
        fkp += kp3(face_c[0] + (i % 8) * 4 - 16, face_c[1] + (i // 8) * 4 - 10, face_conf)
    return {
        "pose_keypoints_2d": pose,
        "face_keypoints_2d": fkp,
        "hand_left_keypoints_2d": hl,
        "hand_right_keypoints_2d": hr,
        "face_box": [face_c[0] - 16, face_c[1] - 15, face_c[0] + 16, face_c[1] + 15],
    }


def make_keypoints(N, W=256, H=256, **person_kwargs):
    p = make_person(W=W, H=H, **person_kwargs)
    return [{"people": [p], "canvas_width": W, "canvas_height": H} for _ in range(N)]