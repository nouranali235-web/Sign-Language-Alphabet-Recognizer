"""SignSpell 21-Landmark Hand Tracking, Pre-Trained ASL Classifier & Visual Gesture Diagram Renderer.

Uses Google MediaPipe HandLandmarker (21 3D hand joints) + a bundled scikit-learn MLPClassifier
paired with biomechanical pose verification so real human hands work immediately out of the box
on any background, lighting, skin tone, and for both right and left hands.
"""
import math
import os

import cv2
import numpy as np

import core

# ----------------------------------------------------------------------------
# Gesture catalog: 19 ASL letters + 2 intuitive control gestures (space, del)
# ----------------------------------------------------------------------------
GESTURE_SPECS = [
    ("A", "A", "قبضة مضمومة، والإبهام مفرود بجانب السبابة"),
    ("B", "B", "الأصابع الأربعة مفرودة ومضمومة للأعلى، والإبهام مثني على الكف"),
    ("C", "C", "الأصابع والإبهام مقوّسة معاً لتكوين شكل حرف C"),
    ("D", "D", "إصبع السبابة فقط مفرود للأعلى، وباقي الأصابع تلامس الإبهام"),
    ("E", "E", "الأصابع الأربعة مثنية لنصف الكف وتستند فوق الإبهام أفقياً"),
    ("F", "F", "علامة OK: الإبهام والسبابة يلامسان بعضهما، والثلاثة الأخرى للأعلى"),
    ("G", "G", "إصبع السبابة مفرود أفقياً للجانب، وباقي الأصابع مضمومة"),
    ("H", "H", "السبابة والوسطى مفرودان معاً بشكل أفقي للجانب"),
    ("I", "I", "إصبع الخنصر (الصغير) فقط مفرود للأعلى، وباقي الأصابع مضمومة"),
    ("K", "K", "السبابة والوسطى مفرودان للأعلى، ورأس الإبهام مرفوع بينهما"),
    ("L", "L", "الإبهام والسبابة مفرودان بزاوية قائمة على شكل حرف L"),
    ("O", "O", "رؤوس الأصابع الأربعة تلامس رأس الإبهام في دائرة مغلقة O"),
    ("R", "R", "السبابة والوسطى مفرودان للأعلى ومتقاطعان فوق بعضهما"),
    ("S", "S", "قبضة مضمومة بالكامل مع ثني الإبهام بالعرض أمام الأصابع"),
    ("U", "U", "السبابة والوسطى مفرودان للأعلى ومضمومان معاً بدون فراغ"),
    ("V", "V", "علامة النصر: السبابة والوسطى مفرودان للأعلى ومتباعدان كحرف V"),
    ("W", "W", "ثلاثة أصابع (السبابة والوسطى والبنصر) مفرودة ومتباعدة للأعلى"),
    ("X", "X", "السبابة مرفوعة ومثنية من الأعلى كالخطّاف، وباقي الأصابع مضمومة"),
    ("Y", "Y", "الإبهام والخنصر فقط مفرودان للخارج، والأصابع الوسطى مضمومة"),
    ("space", "SPACE", "الكف مفتوح بالكامل مع فرد وتباعد الأصابع الخمسة (يكتب مسافة)"),
    ("del", "DEL", "قبضة مضمومة مع توجيه الإبهام لأسفل (يحذف آخر حرف)"),
]

GESTURE_LABELS = [g[0] for g in GESTURE_SPECS]
GESTURE_INFO = {g[0]: (g[1], g[2]) for g in GESTURE_SPECS}

# Finger connections for skeleton drawing (MediaPipe 21-point topology)
HAND_CONNECTIONS = [
    # Palm
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17), (5, 9), (9, 13), (13, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
]

# BGR colors per finger for skeleton and diagrams
FINGER_COLORS = {
    "palm": (210, 220, 232),
    "thumb": (45, 175, 255),   # Warm amber/orange
    "index": (255, 200, 40),   # Bright cyan
    "middle": (110, 230, 80),  # Emerald green
    "ring": (235, 130, 235),   # Violet/magenta
    "pinky": (115, 120, 255),  # Coral/rose
}


def _joint_group(idx):
    if idx in (1, 2, 3, 4):
        return "thumb"
    if idx in (5, 6, 7, 8):
        return "index"
    if idx in (9, 10, 11, 12):
        return "middle"
    if idx in (13, 14, 15, 16):
        return "ring"
    if idx in (17, 18, 19, 20):
        return "pinky"
    return "palm"


# ----------------------------------------------------------------------------
# Canonical 3D hand pose synthesizer (origin at wrist, y negative = UP,
# x positive = thumb/index side in canonical palm-facing view)
# ----------------------------------------------------------------------------
def _make_base_palm():
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.00, 0.00, 0.00]      # Wrist
    pts[1] = [0.30, -0.22, -0.04]    # Thumb CMC
    pts[5] = [0.34, -0.96, 0.00]     # Index MCP
    pts[9] = [0.06, -1.00, 0.00]     # Middle MCP
    pts[13] = [-0.20, -0.94, 0.00]   # Ring MCP
    pts[17] = [-0.44, -0.82, 0.00]   # Pinky MCP
    return pts


def _place_finger(pts, mcp_idx, mode="up", spread_x=0.0, length_scale=1.0):
    """Place PIP, DIP, TIP joints for one of the 4 fingers."""
    mcp = pts[mcp_idx].copy()
    L1, L2, L3 = 0.42 * length_scale, 0.28 * length_scale, 0.22 * length_scale
    if mode == "up":
        d = np.array([spread_x, -1.0, 0.0], dtype=np.float32)
        d /= np.linalg.norm(d)
        pts[mcp_idx + 1] = mcp + d * L1
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + d * L2
        pts[mcp_idx + 3] = pts[mcp_idx + 2] + d * L3
    elif mode == "curl":
        pts[mcp_idx + 1] = mcp + np.array([spread_x * 0.15, -0.20 * length_scale, -0.14], dtype=np.float32)
        pts[mcp_idx + 2] = mcp + np.array([spread_x * 0.10, 0.08 * length_scale, -0.18], dtype=np.float32)
        pts[mcp_idx + 3] = mcp + np.array([spread_x * 0.08, 0.24 * length_scale, -0.12], dtype=np.float32)
    elif mode == "half_e":
        # Screaming E: fingers bent at PIP/DIP so fingertips rest mid-palm above tucked thumb
        pts[mcp_idx + 1] = mcp + np.array([0.02, -0.26 * length_scale, -0.10], dtype=np.float32)
        pts[mcp_idx + 2] = mcp + np.array([0.04, -0.10 * length_scale, -0.22], dtype=np.float32)
        pts[mcp_idx + 3] = mcp + np.array([0.05, 0.08 * length_scale, -0.20], dtype=np.float32)
    elif mode == "curve_c":
        pts[mcp_idx + 1] = mcp + np.array([0.14, -0.34 * length_scale, -0.08], dtype=np.float32)
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + np.array([0.22, -0.14 * length_scale, -0.10], dtype=np.float32)
        pts[mcp_idx + 3] = pts[mcp_idx + 2] + np.array([0.18, 0.08 * length_scale, -0.10], dtype=np.float32)
    elif mode == "ring_o":
        pts[mcp_idx + 1] = mcp + np.array([0.18, -0.32 * length_scale, -0.08], dtype=np.float32)
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + np.array([0.24, -0.02 * length_scale, -0.12], dtype=np.float32)
        pts[mcp_idx + 3] = np.array([0.52, -0.68, -0.16], dtype=np.float32)
    elif mode == "hook_x":
        pts[mcp_idx + 1] = mcp + np.array([0.04, -0.38 * length_scale, -0.04], dtype=np.float32)
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + np.array([0.08, -0.05 * length_scale, -0.18], dtype=np.float32)
        pts[mcp_idx + 3] = pts[mcp_idx + 2] + np.array([0.06, 0.18 * length_scale, -0.16], dtype=np.float32)
    elif mode == "horiz":
        d = np.array([1.0, spread_x, 0.0], dtype=np.float32)
        d /= np.linalg.norm(d)
        pts[mcp_idx + 1] = mcp + d * L1
        pts[mcp_idx + 2] = pts[mcp_idx + 1] + d * L2
        pts[mcp_idx + 3] = pts[mcp_idx + 2] + d * L3


def _place_thumb(pts, mode="side_up"):
    cmc = pts[1]
    if mode == "side_up":  # A
        pts[2] = cmc + np.array([0.24, -0.26, -0.04], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.10, -0.28, -0.04], dtype=np.float32)
        pts[4] = pts[3] + np.array([0.02, -0.26, -0.04], dtype=np.float32)
    elif mode == "across_palm":  # B, U, V, W, I, D
        pts[2] = cmc + np.array([0.14, -0.22, -0.08], dtype=np.float32)
        pts[3] = pts[2] + np.array([-0.22, -0.12, -0.10], dtype=np.float32)
        pts[4] = pts[3] + np.array([-0.24, -0.04, -0.10], dtype=np.float32)
    elif mode == "across_front":  # S
        pts[2] = cmc + np.array([0.16, -0.26, -0.12], dtype=np.float32)
        pts[3] = pts[2] + np.array([-0.24, -0.18, -0.16], dtype=np.float32)
        pts[4] = pts[3] + np.array([-0.28, -0.02, -0.16], dtype=np.float32)
    elif mode == "low_e":  # E
        pts[2] = cmc + np.array([0.10, -0.16, -0.10], dtype=np.float32)
        pts[3] = pts[2] + np.array([-0.22, -0.06, -0.12], dtype=np.float32)
        pts[4] = pts[3] + np.array([-0.26, 0.02, -0.12], dtype=np.float32)
    elif mode == "out_wide":  # L, Y, space
        pts[2] = cmc + np.array([0.28, -0.18, -0.03], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.28, -0.12, -0.03], dtype=np.float32)
        pts[4] = pts[3] + np.array([0.24, -0.08, -0.03], dtype=np.float32)
    elif mode == "between_k":  # K
        pts[2] = cmc + np.array([0.16, -0.28, -0.08], dtype=np.float32)
        pts[3] = pts[2] + np.array([-0.10, -0.32, -0.10], dtype=np.float32)
        pts[4] = pts[3] + np.array([-0.14, -0.26, -0.10], dtype=np.float32)
    elif mode == "curve_c":  # C
        pts[2] = cmc + np.array([0.24, -0.14, -0.06], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.22, -0.04, -0.08], dtype=np.float32)
        pts[4] = pts[3] + np.array([0.14, -0.08, -0.10], dtype=np.float32)
    elif mode == "touch_o":  # O, F
        pts[2] = cmc + np.array([0.18, -0.20, -0.08], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.10, -0.16, -0.12], dtype=np.float32)
        pts[4] = np.array([0.52, -0.68, -0.16], dtype=np.float32)
    elif mode == "down":  # del (thumbs down)
        pts[2] = cmc + np.array([0.18, 0.14, -0.04], dtype=np.float32)
        pts[3] = pts[2] + np.array([0.12, 0.28, -0.04], dtype=np.float32)
        pts[4] = pts[3] + np.array([0.06, 0.28, -0.04], dtype=np.float32)


def canonical_pose(label):
    """Return canonical 21x3 landmarks for any of the 21 supported gestures."""
    pts = _make_base_palm()
    lens = {5: 0.96, 9: 1.04, 13: 0.96, 17: 0.80}

    if label == "A":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "side_up")
    elif label == "B":
        for m, sx in ((5, 0.02), (9, 0.0), (13, -0.02), (17, -0.04)):
            _place_finger(pts, m, "up", sx, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "C":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "curve_c", 0.0, lens[m])
        _place_thumb(pts, "curve_c")
    elif label == "D":
        _place_finger(pts, 5, "up", 0.0, lens[5])
        for m in (9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "E":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "half_e", 0.0, lens[m])
        _place_thumb(pts, "low_e")
    elif label == "F":
        _place_finger(pts, 5, "ring_o", 0.0, lens[5])
        _place_finger(pts, 9, "up", 0.06, lens[9])
        _place_finger(pts, 13, "up", -0.08, lens[13])
        _place_finger(pts, 17, "up", -0.22, lens[17])
        _place_thumb(pts, "touch_o")
    elif label == "G":
        _place_finger(pts, 5, "horiz", -0.04, lens[5])
        for m in (9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "H":
        _place_finger(pts, 5, "horiz", -0.06, lens[5])
        _place_finger(pts, 9, "horiz", 0.04, lens[9])
        for m in (13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "I":
        for m in (5, 9, 13):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_finger(pts, 17, "up", -0.10, lens[17])
        _place_thumb(pts, "across_palm")
    elif label == "K":
        _place_finger(pts, 5, "up", 0.14, lens[5])
        _place_finger(pts, 9, "up", -0.14, lens[9])
        for m in (13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "between_k")
    elif label == "L":
        _place_finger(pts, 5, "up", 0.02, lens[5])
        for m in (9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "out_wide")
    elif label == "O":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "ring_o", 0.0, lens[m])
        _place_thumb(pts, "touch_o")
    elif label == "R":
        # Crossed index & middle: index tilts toward middle, middle tilts slightly behind index
        _place_finger(pts, 5, "up", -0.22, lens[5])
        _place_finger(pts, 9, "up", 0.18, lens[9])
        pts[8, 2] -= 0.06
        for m in (13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "S":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_front")
    elif label == "U":
        _place_finger(pts, 5, "up", -0.05, lens[5])
        _place_finger(pts, 9, "up", 0.05, lens[9])
        for m in (13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "V":
        _place_finger(pts, 5, "up", 0.24, lens[5])
        _place_finger(pts, 9, "up", -0.22, lens[9])
        for m in (13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "W":
        _place_finger(pts, 5, "up", 0.24, lens[5])
        _place_finger(pts, 9, "up", 0.00, lens[9])
        _place_finger(pts, 13, "up", -0.24, lens[13])
        _place_finger(pts, 17, "curl", 0.0, lens[17])
        _place_thumb(pts, "across_palm")
    elif label == "X":
        _place_finger(pts, 5, "hook_x", 0.0, lens[5])
        for m in (9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "across_palm")
    elif label == "Y":
        for m in (5, 9, 13):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_finger(pts, 17, "up", -0.26, lens[17])
        _place_thumb(pts, "out_wide")
    elif label == "space":
        _place_finger(pts, 5, "up", 0.26, lens[5])
        _place_finger(pts, 9, "up", 0.06, lens[9])
        _place_finger(pts, 13, "up", -0.14, lens[13])
        _place_finger(pts, 17, "up", -0.34, lens[17])
        _place_thumb(pts, "out_wide")
    elif label == "del":
        for m in (5, 9, 13, 17):
            _place_finger(pts, m, "curl", 0.0, lens[m])
        _place_thumb(pts, "down")
    else:
        raise ValueError(f"Unknown gesture label: {label}")
    return pts


# ----------------------------------------------------------------------------
# Scale-, translation-, and handedness-invariant geometric feature extraction
# ----------------------------------------------------------------------------
def _cos_angle(a, b, c):
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))


def canonicalize_landmarks(pts_21x3):
    """Center at wrist, scale by palm size, and canonicalize left/right x-axis."""
    pts = np.asarray(pts_21x3, dtype=np.float32).copy()
    pts -= pts[0]
    palm = float(np.linalg.norm(pts[9, :2]))
    if palm < 1e-4:
        palm = float(np.linalg.norm(pts[5, :2])) + 1e-4
    pts /= palm
    # Canonicalize lateral palm axis so index MCP (5) is on the +x side of pinky MCP (17)
    if pts[5, 0] < pts[17, 0]:
        pts[:, 0] = -pts[:, 0]
    return pts


def extract_landmark_features(pts_21x3):
    """Convert 21x3 landmarks into a 96-dim invariant geometric feature vector."""
    p = canonicalize_landmarks(pts_21x3)
    feats = []

    # 1. Canonical (x, y, z) coordinates for joints 1..20 (60 floats)
    feats.extend(p[1:].ravel().tolist())

    # 2. Joint bend cosines (14 floats)
    angle_triples = [
        (0, 1, 2), (1, 2, 3), (2, 3, 4),          # Thumb
        (0, 5, 6), (5, 6, 7), (6, 7, 8),          # Index
        (0, 9, 10), (9, 10, 11), (10, 11, 12),    # Middle
        (0, 13, 14), (13, 14, 15), (14, 15, 16),  # Ring
        (17, 18, 19), (18, 19, 20),               # Pinky
    ]
    for a, b, c in angle_triples:
        feats.append(_cos_angle(p[a], p[b], p[c]))

    # 3. Tip-to-wrist / MCP-to-wrist ratios for all 5 digits (5 floats)
    for mcp, tip in ((2, 4), (5, 8), (9, 12), (13, 16), (17, 20)):
        d_tip = float(np.linalg.norm(p[tip, :2]))
        d_mcp = max(float(np.linalg.norm(p[mcp, :2])), 0.15)
        feats.append(d_tip / d_mcp)

    # 4. Key normalized pairwise distances (11 floats)
    pairs = [
        (4, 8), (4, 12), (4, 16), (4, 20),        # Thumb tip to all fingertips
        (4, 6), (4, 10), (4, 13), (4, 17),        # Thumb tip to palm/knuckles
        (8, 12), (12, 16), (16, 20),              # Adjacent fingertip gaps
    ]
    for a, b in pairs:
        feats.append(float(np.linalg.norm(p[a, :2] - p[b, :2])))

    # 5. Unit 2D direction vectors of thumb, index, middle (6 floats)
    for a, b in ((2, 4), (5, 8), (9, 12)):
        v = p[b, :2] - p[a, :2]
        n = float(np.linalg.norm(v)) + 1e-6
        feats.extend([float(v[0] / n), float(v[1] / n)])

    return np.asarray(feats, dtype=np.float32)


# ----------------------------------------------------------------------------
# Built-in ML Landmark Model Trainer & Hybrid Biomechanical Classifier
# ----------------------------------------------------------------------------
def _augment_pose(base_pts, rng):
    p = base_pts.copy()
    # In-plane rotation jitter (+/- 13 deg)
    ang = math.radians(float(rng.uniform(-13.0, 13.0)))
    ca, sa = math.cos(ang), math.sin(ang)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    p[:, :2] = p[:, :2] @ rot.T
    # Anisotropic scale jitter (different hand proportions)
    p[:, 0] *= float(rng.uniform(0.90, 1.12))
    p[:, 1] *= float(rng.uniform(0.90, 1.12))
    # Random per-joint 3D noise
    p[1:] += rng.normal(0.0, 0.032, size=(20, 3)).astype(np.float32)
    # Random horizontal flip (left vs right hand)
    if rng.random() < 0.5:
        p[:, 0] = -p[:, 0]
    return p


def train_builtin_model(out_path=None, per_class=450, seed=42):
    """Train and save the bundled 21-landmark ASL MLPClassifier."""
    import joblib
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if out_path is None:
        out_path = os.path.join(core.app_dir(), "assets", "builtin_landmark_model.joblib")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rng = np.random.default_rng(seed)
    X, y = [], []
    cls = list(GESTURE_LABELS)
    for idx, lab in enumerate(cls):
        base = canonical_pose(lab)
        for _ in range(per_class):
            X.append(extract_landmark_features(_augment_pose(base, rng)))
            y.append(idx)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.18, stratify=y, random_state=seed)

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(160, 96), max_iter=250, early_stopping=True, random_state=seed),
    )
    model.fit(Xtr, ytr)
    acc = float(accuracy_score(yte, model.predict(Xte)))
    joblib.dump({"model": model, "classes": cls, "accuracy": acc, "type": "landmarks_21"}, out_path)
    return acc, out_path


def _biomechanical_hint(pts_21x3):
    """High-precision geometric verifier for real webcam hands across all 21 gestures."""
    p = canonicalize_landmarks(pts_21x3)

    def dist(a, b):
        return float(np.linalg.norm(p[a, :2] - p[b, :2]))

    def is_ext(mcp, pip, dip, tip):
        d_tip = float(np.linalg.norm(p[tip, :2]))
        d_pip = float(np.linalg.norm(p[pip, :2]))
        c1 = _cos_angle(p[mcp], p[pip], p[dip])
        c2 = _cos_angle(p[pip], p[dip], p[tip])
        return (d_tip > d_pip * 1.12) and (c1 < -0.55) and (c2 < -0.45)

    idx_up = is_ext(5, 6, 7, 8)
    mid_up = is_ext(9, 10, 11, 12)
    rng_up = is_ext(13, 14, 15, 16)
    pnk_up = is_ext(17, 18, 19, 20)

    thumb_vec = p[4, :2] - p[2, :2]
    thumb_len = float(np.linalg.norm(thumb_vec))
    thumb_out = (p[4, 0] > p[3, 0] + 0.08) and (dist(4, 5) > 0.36) and (thumb_len > 0.30)
    thumb_down = (thumb_vec[1] > 0.32) and (p[4, 1] > p[2, 1] + 0.25) and (abs(thumb_vec[1]) > abs(thumb_vec[0]) * 0.9)

    idx_vec = p[8, :2] - p[5, :2]
    idx_horiz = abs(idx_vec[0]) > abs(idx_vec[1]) * 1.15
    mid_vec = p[12, :2] - p[9, :2]
    mid_horiz = abs(mid_vec[0]) > abs(mid_vec[1]) * 1.15

    # 5 fingers spread wide -> SPACE
    if idx_up and mid_up and rng_up and pnk_up and thumb_out:
        return "space", 0.96

    # 4 fingers straight up, thumb folded -> B
    if idx_up and mid_up and rng_up and pnk_up and not thumb_out:
        return "B", 0.95

    # 3 fingers up (middle + ring + pinky) + thumb/index pinch -> F
    if (not idx_up) and mid_up and rng_up and pnk_up and dist(4, 8) < 0.42:
        return "F", 0.95

    # 3 fingers up (index + middle + ring) -> W
    if idx_up and mid_up and rng_up and (not pnk_up):
        return "W", 0.95

    # 2 fingers up (index + middle) -> H, R, K, U, V
    if idx_up and mid_up and (not rng_up) and (not pnk_up):
        if idx_horiz and mid_horiz:
            return "H", 0.94
        # Crossed R: in canonical space index MCP is +x of middle MCP, so crossed has tip8.x <= tip12.x + 0.06
        if p[8, 0] <= p[12, 0] + 0.06:
            return "R", 0.93
        # K: thumb tip elevated between index & middle PIPs
        if (p[4, 1] < p[5, 1] + 0.22) and (p[4, 0] < p[5, 0] + 0.15) and (dist(4, 10) < 0.46) and (dist(8, 12) >= 0.22):
            return "K", 0.91
        if dist(8, 12) < 0.30:
            return "U", 0.94
        return "V", 0.95

    # 1 finger up: Index only -> G, L, D
    if idx_up and (not mid_up) and (not rng_up) and (not pnk_up):
        if idx_horiz:
            return "G", 0.94
        if thumb_out:
            return "L", 0.96
        return "D", 0.95

    # 1 finger up: Pinky only -> Y or I
    if pnk_up and (not idx_up) and (not mid_up) and (not rng_up):
        if thumb_out:
            return "Y", 0.96
        return "I", 0.95

    # 0 fingers fully straight -> del, X, O, C, E, A, S
    if (not idx_up) and (not mid_up) and (not rng_up) and (not pnk_up):
        if thumb_down:
            return "del", 0.95
        # Hooked X: index PIP elevated well above middle PIP while index tip curled
        if (p[6, 1] < p[10, 1] - 0.12) and (dist(8, 5) > 0.30) and (dist(8, 4) > 0.32):
            return "X", 0.90
        # O: fingertips clustered near thumb tip
        if dist(4, 8) < 0.30 and dist(4, 12) < 0.38:
            return "O", 0.92
        # C: curved arc with open gap between thumb tip and index/middle tips
        if (0.34 <= dist(4, 8) <= 1.05) and (p[8, 0] > p[5, 0] + 0.22) and (p[12, 0] > p[9, 0] + 0.22):
            return "C", 0.91
        # A: thumb upright beside index side
        if (p[4, 0] > p[5, 0] + 0.10) and (p[4, 1] < p[2, 1] - 0.22):
            return "A", 0.93
        # E vs S: in E fingertips rest higher (not curled deep into palm) & thumb stays lower
        if (p[8, 1] < p[5, 1] + 0.16) and (p[12, 1] < p[9, 1] + 0.16) and (p[4, 1] > p[5, 1] + 0.40):
            return "E", 0.89
        return "S", 0.90

    return None, 0.0


class LandmarkASLClassifier:
    """Hybrid MLPClassifier + biomechanical pose verifier on 21 hand landmarks."""

    def __init__(self, model_path=None):
        import joblib
        if model_path is None:
            model_path = core.resource_path(os.path.join("assets", "builtin_landmark_model.joblib"))
        if not os.path.exists(model_path):
            train_builtin_model(model_path)
        d = joblib.load(model_path)
        self.model = d["model"]
        self.classes = list(d["classes"])
        self.meta = d

    def predict(self, pts_21x3):
        if pts_21x3 is None:
            return "nothing", 1.0
        feat = extract_landmark_features(pts_21x3)[None]
        probs = self.model.predict_proba(feat)[0]
        ml_idx = int(probs.argmax())
        ml_label = self.classes[ml_idx]
        ml_conf = float(probs[ml_idx])

        hint_label, hint_conf = _biomechanical_hint(pts_21x3)
        if hint_label is None:
            return ml_label, ml_conf
        if hint_label == ml_label:
            return ml_label, min(0.99, max(ml_conf, hint_conf))
        # If ML is uncertain or biomechanical pose is structurally unambiguous, blend cleanly
        hint_prob = float(probs[self.classes.index(hint_label)]) if hint_label in self.classes else 0.0
        if ml_conf >= 0.92 and hint_prob < 0.05:
            return ml_label, ml_conf * 0.9
        return hint_label, max(hint_conf * 0.92, (hint_conf + hint_prob) * 0.5)


# ----------------------------------------------------------------------------
# MediaPipe 21-Point Hand Tracker (PyInstaller & Unicode-path safe)
# ----------------------------------------------------------------------------
class HandTracker:
    """Real-time 21-landmark hand tracker backed by MediaPipe HandLandmarker."""

    def __init__(self, task_path=None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if task_path is None:
            task_path = core.resource_path(os.path.join("assets", "hand_landmarker.task"))
        if not os.path.exists(task_path):
            raise FileNotFoundError(f"MediaPipe hand model not found at: {task_path}")
        with open(task_path, "rb") as f:
            model_bytes = f.read()

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame):
        """Return (pts_21x3 in pixel scale, pixel_xy list of 21 tuples) or (None, None)."""
        if bgr_frame is None or bgr_frame.size == 0:
            return None, None
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        if not res.hand_landmarks:
            return None, None
        lms = res.hand_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
        px_xy = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in lms]
        return pts, px_xy

    def close(self):
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


def draw_hand_skeleton(bgr_frame, pixel_xy):
    """Draw a glowing, color-coded 21-point hand skeleton onto bgr_frame in-place."""
    if not pixel_xy or len(pixel_xy) < 21:
        return bgr_frame
    # Draw bone connections
    for a, b in HAND_CONNECTIONS:
        grp = _joint_group(b)
        col = FINGER_COLORS[grp]
        cv2.line(bgr_frame, pixel_xy[a], pixel_xy[b], (20, 24, 32), 5, cv2.LINE_AA)
        cv2.line(bgr_frame, pixel_xy[a], pixel_xy[b], col, 2, cv2.LINE_AA)
    # Draw joint dots
    for i, pt in enumerate(pixel_xy):
        col = FINGER_COLORS[_joint_group(i)]
        r = 5 if i in (4, 8, 12, 16, 20) else 3
        cv2.circle(bgr_frame, pt, r + 1, (15, 20, 28), -1, cv2.LINE_AA)
        cv2.circle(bgr_frame, pt, r, col, -1, cv2.LINE_AA)
    return bgr_frame


# ----------------------------------------------------------------------------
# Visual Gesture Diagram Renderer (used in GUI side panel & Arabic PDF guide)
# ----------------------------------------------------------------------------
def render_gesture_diagram(label, size=180, dark=True):
    """Render a crisp, stylized illustrated hand diagram for a gesture (BGR image)."""
    bg = (28, 36, 52) if dark else (246, 249, 253)
    border = (62, 78, 104) if dark else (203, 213, 225)
    palm_fill = (54, 68, 92) if dark else (218, 229, 242)
    palm_edge = (120, 145, 178) if dark else (100, 116, 139)

    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), border, 2)

    pts = canonical_pose(label)[:, :2].copy()
    # Fit pose cleanly inside diagram with padding
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1.2)
    pad = size * 0.17
    usable = size - 2 * pad
    scale = usable / float(max(span[0], span[1]))
    center = (min_xy + max_xy) / 2.0
    xy = []
    for x, y in pts:
        px = int(round((x - center[0]) * scale + size * 0.50))
        py = int(round((y - center[1]) * scale + size * 0.54))
        xy.append((px, py))

    # Stylized palm polygon
    palm_poly = np.array([xy[0], xy[1], xy[5], xy[9], xy[13], xy[17]], dtype=np.int32)
    cv2.fillPoly(img, [palm_poly], palm_fill, cv2.LINE_AA)
    cv2.polylines(img, [palm_poly], True, palm_edge, 2, cv2.LINE_AA)

    # Thick rounded finger bones color-coded per finger
    bone_w = max(4, size // 28)
    for a, b in HAND_CONNECTIONS:
        if a == 0 and b in (5, 9, 13, 17):
            continue
        col = FINGER_COLORS[_joint_group(b)]
        cv2.line(img, xy[a], xy[b], (20, 26, 36) if dark else (70, 82, 98), bone_w + 3, cv2.LINE_AA)
        cv2.line(img, xy[a], xy[b], col, bone_w, cv2.LINE_AA)

    # Joint circles (bigger bright tips)
    for i, pt in enumerate(xy):
        col = FINGER_COLORS[_joint_group(i)]
        is_tip = i in (4, 8, 12, 16, 20)
        r = max(4, size // 32) if is_tip else max(2, size // 54)
        cv2.circle(img, pt, r + 1, (20, 26, 36) if dark else (55, 65, 81), -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, (255, 255, 255) if is_tip else col, -1, cv2.LINE_AA)

    # Top-left letter badge
    badge_txt = GESTURE_INFO.get(label, (label, ""))[0]
    bw = 44 if len(badge_txt) <= 2 else 74
    bh = 28
    badge_bg = (14, 116, 144) if label not in ("space", "del") else ((22, 163, 74) if label == "space" else (220, 38, 38))
    cv2.rectangle(img, (8, 8), (8 + bw, 8 + bh), badge_bg, -1)
    fscale = 0.62 if len(badge_txt) <= 2 else 0.50
    (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, fscale, 2)
    cv2.putText(img, badge_txt, (8 + (bw - tw) // 2, 8 + (bh + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 2, cv2.LINE_AA)
    return img
