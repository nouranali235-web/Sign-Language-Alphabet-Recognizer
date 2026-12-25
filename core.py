"""SignSpell core: features, dataset loading, training, prediction, spelling logic, UI drawing."""
import os
import re
import sys
import time
from collections import Counter, deque

import cv2
import numpy as np

LETTERS = [chr(c) for c in range(65, 91)]
CLASSES = LETTERS + ["del", "nothing", "space"]  # same 29 classes as the Kaggle ASL Alphabet dataset
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
SIZE = 64

_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
_SPEECH_PROC = None
_HOG_BINS = 9
_HOG_CELL = 8
_HOG_DIM = ((SIZE // _HOG_CELL) - 1) ** 2 * 4 * _HOG_BINS  # 7*7*4*9 = 1764


def _compute_hog(gray):
    """Fast vectorized HOG descriptor (64x64, 8x8 cells, 2x2 blocks, 9 bins -> 1764 features).
    Works identically across OpenCV 4.x and OpenCV 5.x (where cv2.HOGDescriptor was removed).
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0) * (_HOG_BINS / 180.0)

    b0 = np.floor(ang).astype(np.int32) % _HOG_BINS
    b1 = (b0 + 1) % _HOG_BINS
    w1 = ang - np.floor(ang)
    w0 = 1.0 - w1

    cy = SIZE // _HOG_CELL
    cx = SIZE // _HOG_CELL
    cells = np.zeros((cy, cx, _HOG_BINS), dtype=np.float32)

    m0 = (mag * w0).reshape(cy, _HOG_CELL, cx, _HOG_CELL).transpose(0, 2, 1, 3).reshape(cy, cx, -1)
    m1 = (mag * w1).reshape(cy, _HOG_CELL, cx, _HOG_CELL).transpose(0, 2, 1, 3).reshape(cy, cx, -1)
    i0 = b0.reshape(cy, _HOG_CELL, cx, _HOG_CELL).transpose(0, 2, 1, 3).reshape(cy, cx, -1)
    i1 = b1.reshape(cy, _HOG_CELL, cx, _HOG_CELL).transpose(0, 2, 1, 3).reshape(cy, cx, -1)

    for b in range(_HOG_BINS):
        cells[:, :, b] = (m0 * (i0 == b)).sum(axis=2) + (m1 * (i1 == b)).sum(axis=2)

    blocks = np.concatenate(
        [cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]],
        axis=2,
    )
    norm = np.sqrt((blocks * blocks).sum(axis=2, keepdims=True) + 1e-6)
    blocks = np.minimum(blocks / norm, 0.2)
    norm2 = np.sqrt((blocks * blocks).sum(axis=2, keepdims=True) + 1e-6)
    blocks = blocks / norm2
    return blocks.ravel().astype(np.float32)


def app_dir():
    """Folder next to the EXE (when frozen) or next to this file."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def resource_path(rel_path):
    """Path to bundled read-only assets (works both from source and PyInstaller --onefile)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel_path)


# ----------------------------------------------------------------------------
# Images and features
# ----------------------------------------------------------------------------
def read_image(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(path)
    return ok


def features(bgr):
    """BGR/BGRA/Gray image -> lighting-normalised HOG feature vector."""
    if bgr is None or bgr.size == 0:
        return np.zeros(_HOG_DIM, dtype=np.float32)
    if bgr.ndim == 2:
        g = bgr
    elif bgr.shape[2] == 4:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGRA2GRAY)
    else:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    g = _CLAHE.apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return _compute_hog(g)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def class_of(folder_name):
    n = folder_name.strip()
    if len(n) == 1 and n.upper() in LETTERS:
        return n.upper()
    low = n.lower()
    if low in ("del", "delete"):
        return "del"
    if low in ("nothing", "space"):
        return low
    return None


def list_images(root, per_class=None, seed=0):
    """Find class folders anywhere under root (works with the nested Kaggle layout)."""
    if not root or not os.path.isdir(root):
        return []
    rng = np.random.default_rng(seed)
    files = {}
    for dp, _dn, fn in os.walk(root):
        c = class_of(os.path.basename(dp))
        if c is None:
            continue
        imgs = [os.path.join(dp, f) for f in fn if f.lower().endswith(IMG_EXT)]
        if imgs:
            files.setdefault(c, []).extend(imgs)
    items = []
    for c, lst in sorted(files.items()):
        lst = sorted(lst)
        if per_class and len(lst) > per_class:
            idx = sorted(rng.choice(len(lst), per_class, replace=False))
            lst = [lst[i] for i in idx]
        items += [(p, c) for p in lst]
    return items


def build_matrix(items, flip=False, log=print):
    X, y = [], []
    for i, (p, c) in enumerate(items):
        im = read_image(p)
        if im is None:
            continue
        X.append(features(im))
        y.append(c)
        if flip:
            X.append(features(cv2.flip(im, 1)))
            y.append(c)
        if log and (i + 1) % 2000 == 0:
            log(f"  features {i + 1}/{len(items)}")
    return np.array(X, np.float32), np.array(y)


# ----------------------------------------------------------------------------
# Pure-OpenCV Confusion Matrix PNG Renderer (zero matplotlib dependency)
# ----------------------------------------------------------------------------
def save_confusion_png(cm, cls, acc, out_path):
    """Render a crisp confusion matrix heatmap PNG using only NumPy + OpenCV."""
    n = len(cls)
    if n == 0:
        return False
    margin_top = 80
    margin_left = 105
    margin_right = 85
    margin_bottom = 95
    grid_size = 760
    cell = max(14, grid_size // n)
    actual_grid = cell * n
    w = margin_left + actual_grid + margin_right
    h = margin_top + actual_grid + margin_bottom
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)

    # Title
    title = f"SignSpell - Confusion Matrix (Accuracy: {acc * 100:.1f}%)"
    (tw, _th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)
    cv2.putText(canvas, title, (max(16, (w - tw) // 2), 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (25, 45, 85), 2, cv2.LINE_AA)

    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1))

    # Draw heatmap cells
    font_cell = 0.34 if n >= 20 else 0.48
    for r in range(n):
        for c in range(n):
            v = float(norm[r, c])
            # White (248, 250, 252) -> Deep Blue (18, 66, 155) in BGR
            b = int(252 - v * (252 - 155))
            g = int(250 - v * (250 - 66))
            rd = int(248 - v * (248 - 18))
            x0 = margin_left + c * cell
            y0 = margin_top + r * cell
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (b, g, rd), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + cell, y0 + cell), (225, 232, 240), 1)
            cnt = int(cm[r, c])
            if cnt > 0:
                txt = str(cnt)
                (cw, ch), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_cell, 1)
                color = (255, 255, 255) if v > 0.48 else (30, 40, 55)
                cv2.putText(canvas, txt, (x0 + (cell - cw) // 2, y0 + (cell + ch) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, font_cell, color, 1, cv2.LINE_AA)

    # Outer border
    cv2.rectangle(canvas, (margin_left, margin_top),
                  (margin_left + actual_grid, margin_top + actual_grid), (80, 95, 115), 1)

    # Row & column labels
    short_map = {"nothing": "noth", "space": "spc", "del": "del"}
    lbl_scale = 0.36 if n >= 20 else 0.50
    for i, name in enumerate(cls):
        lbl = short_map.get(name, name)
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, 1)
        # Y-axis (True)
        y_center = margin_top + i * cell + (cell + lh) // 2
        cv2.putText(canvas, lbl, (margin_left - lw - 8, y_center),
                    cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (35, 45, 60), 1, cv2.LINE_AA)
        # X-axis (Predicted)
        x_center = margin_left + i * cell + (cell - lw) // 2
        y_off = margin_top + actual_grid + (18 if i % 2 == 0 else 34)
        cv2.putText(canvas, lbl, (x_center, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (35, 45, 60), 1, cv2.LINE_AA)

    # Axis titles
    cv2.putText(canvas, "Predicted Class",
                (margin_left + actual_grid // 2 - 68, h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 50, 80), 2, cv2.LINE_AA)
    # Vertical Y-axis label drawn on a small rotated patch
    y_txt = "True Class"
    (ytw, yth), _ = cv2.getTextSize(y_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    patch = np.full((yth + 16, ytw + 16, 3), 255, dtype=np.uint8)
    cv2.putText(patch, y_txt, (8, yth + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 50, 80), 2, cv2.LINE_AA)
    rot = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    ry = margin_top + (actual_grid - rot.shape[0]) // 2
    rx = 12
    canvas[ry:ry + rot.shape[0], rx:rx + rot.shape[1]] = rot

    # Colorbar on the right
    cb_x = margin_left + actual_grid + 20
    cb_w = 18
    for py in range(actual_grid):
        v = 1.0 - py / max(1, actual_grid - 1)
        b = int(252 - v * (252 - 155))
        g = int(250 - v * (250 - 66))
        rd = int(248 - v * (248 - 18))
        cv2.line(canvas, (cb_x, margin_top + py), (cb_x + cb_w, margin_top + py), (b, g, rd), 1)
    cv2.rectangle(canvas, (cb_x, margin_top), (cb_x + cb_w, margin_top + actual_grid), (100, 110, 125), 1)
    cv2.putText(canvas, "100%", (cb_x + cb_w + 5, margin_top + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (50, 60, 75), 1, cv2.LINE_AA)
    cv2.putText(canvas, "50%", (cb_x + cb_w + 5, margin_top + actual_grid // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (50, 60, 75), 1, cv2.LINE_AA)
    cv2.putText(canvas, "0%", (cb_x + cb_w + 5, margin_top + actual_grid),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (50, 60, 75), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".png", canvas)
    if ok:
        buf.tofile(out_path)
    return ok


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def make_model(n_samples, n_features, n_classes=29):
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    comps = max(2, min(128, n_samples - 1, n_features))
    use_early = int(n_samples * 0.1) >= max(2, n_classes * 2)
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=comps, random_state=0),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            early_stopping=use_early,
            max_iter=(80 if use_early else 150),
            random_state=0,
        ),
    )


def train(items, out_path, flip=False, test_size=0.2, log=print, confusion_png=None, is_demo=False):
    import joblib
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    if len(items) < 20:
        raise ValueError("Not enough images found (need at least 20). Check the data folder.")
    labels = [c for _p, c in items]
    counts = Counter(labels)
    if len(counts) < 2:
        raise ValueError("Need at least 2 different classes to train a classifier.")
    stratify = labels if min(counts.values()) >= 2 else None
    tr_items, te_items = train_test_split(items, test_size=test_size, stratify=stratify, random_state=0)

    log(f"Extracting features from {len(tr_items)} train / {len(te_items)} test images ...")
    Xtr, ytr = build_matrix(tr_items, flip=flip, log=log)
    Xte, yte = build_matrix(te_items, flip=False, log=log)

    log(f"Training neural network on {len(Xtr)} samples ({len(counts)} classes) ...")
    cls = sorted(counts.keys())
    cls_to_idx = {c: i for i, c in enumerate(cls)}
    ytr_idx = np.array([cls_to_idx[c] for c in ytr], dtype=np.int32)

    model = make_model(len(Xtr), Xtr.shape[1], n_classes=len(cls))
    t0 = time.time()
    model.fit(Xtr, ytr_idx)
    pred_idx = model.predict(Xte)
    pred = np.array([cls[int(i)] for i in pred_idx])
    acc = float(accuracy_score(yte, pred))
    log(f"Done in {time.time() - t0:.1f}s.  Held-out accuracy: {acc * 100:.1f}%")
    log(classification_report(yte, pred, zero_division=0))

    if confusion_png:
        try:
            cm = confusion_matrix(yte, pred, labels=cls)
            if save_confusion_png(cm, cls, acc, confusion_png):
                log(f"Confusion matrix saved: {confusion_png}")
        except Exception as e:  # plotting must never break training
            log(f"(confusion matrix skipped: {e})")

    joblib.dump(
        {
            "model": model,
            "classes": cls,
            "accuracy": acc,
            "samples": int(len(Xtr)),
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "is_demo": bool(is_demo),
        },
        out_path,
    )
    log(f"Model saved: {out_path}")
    return acc


class Predictor:
    def __init__(self, path):
        import joblib
        d = joblib.load(path)
        self.model = d["model"]
        self.classes = list(d["classes"])
        self.meta = d

    def predict(self, bgr):
        p = self.model.predict_proba(features(bgr)[None])[0]
        i = int(p.argmax())
        return self.classes[i], float(p[i])


# ----------------------------------------------------------------------------
# Spelling logic (turns noisy per-frame predictions into clean text)
# ----------------------------------------------------------------------------
WORDS = """the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she or
an will my one all would there their what so up out if about who get which go me when make can like time no just him know take
people into year your good some could them see other than then now look only come its over think also back after use two how our
work first well way even new want because any these give day most us hello help please thank thanks yes sorry love friend family
water food eat drink home school name today tomorrow morning night happy sad hungry thirsty doctor hospital phone call money
where why who when need feel fine great welcome goodbye bye sign language deaf hear speak understand again slow repeat open close
stop go wait come here there left right big small hot cold mother father brother sister child baby man woman boy girl teacher
student book read write learn play music car bus train city country world life""".split()


def suggest(text, n=3):
    last = text.split(" ")[-1].lower()
    if not last:
        return []
    out = []
    for w in WORDS:
        if w.startswith(last) and w != last and w not in out:
            out.append(w)
        if len(out) == n:
            break
    return out


class SpellState:
    def __init__(self, window=8, need=6, min_conf=0.55, hold=12):
        self.hist = deque(maxlen=window)
        self.need, self.min_conf, self.hold = need, min_conf, hold
        self.cur, self.hold_n, self.armed, self.last = None, 0, True, None
        self.text = ""

    @property
    def progress(self):
        return min(1.0, self.hold_n / self.hold) if self.cur else 0.0

    def update(self, label, conf):
        """Feed one frame's prediction. Returns the label committed on this frame (or None)."""
        self.hist.append(label if conf >= self.min_conf else "nothing")
        top, n = Counter(self.hist).most_common(1)[0]
        stable = top if n >= self.need else None
        if stable is None or stable == "nothing":
            self.cur, self.hold_n, self.armed = None, 0, True
            return None
        if stable != self.last:
            self.armed = True
        if stable == self.cur:
            self.hold_n += 1
        else:
            self.cur, self.hold_n = stable, 1
        if self.armed and self.hold_n >= self.hold:
            self.armed, self.last, self.hold_n = False, stable, 0
            self.apply(stable)
            return stable
        return None

    def apply(self, label):
        if label == "space":
            self.text += " "
        elif label == "del":
            self.text = self.text[:-1]
        elif label != "nothing":
            self.text += label

    def accept(self, word):
        parts = self.text.split(" ")
        parts[-1] = word.upper()
        self.text = " ".join(parts) + " "


def speak(text):
    """Windows-only text-to-speech through built-in PowerShell (no extra packages)."""
    global _SPEECH_PROC
    import subprocess
    safe = re.sub(r"[^A-Za-z0-9 ]", "", text).strip()
    if not safe or sys.platform != "win32":
        return False
    cmd = (
        "Add-Type -AssemblyName System.Speech; "
        f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe.lower()}')"
    )
    try:
        if _SPEECH_PROC is not None and _SPEECH_PROC.poll() is None:
            try:
                _SPEECH_PROC.terminate()
            except Exception:
                pass
        _SPEECH_PROC = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", cmd],
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
# Camera + UI
# ----------------------------------------------------------------------------
def roi_box(w, h):
    side = max(32, int(min(w, h) * 0.62))
    side = min(side, w, h)
    x1 = max(0, min(w - side, w - side - int(w * 0.05)))
    y1 = max(0, min(h - side, int((h - side) / 2) - int(h * 0.05)))
    return x1, y1, x1 + side, y1 + side


def open_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap if cap.isOpened() else None


def draw_ui(frame, box, label, conf, state, sugg, status="", mirror_roi=False, is_demo=False):
    ui = frame.copy()
    h, w = ui.shape[:2]
    x1, y1, x2, y2 = box

    # Semi-transparent dark HUD card behind left prediction panel for readability against bright walls
    lx = int(w * 0.04)
    bar_w = max(80, x1 - lx - int(w * 0.04))
    card_x1 = max(8, lx - 12)
    card_x2 = min(x1 - 10, lx + bar_w + 12)
    card_y1 = max(36, int(h * 0.14))
    card_y2 = min(h - 104, int(h * 0.42) + 104)
    if card_x2 > card_x1 and card_y2 > card_y1:
        overlay = ui.copy()
        cv2.rectangle(overlay, (card_x1, card_y1), (card_x2, card_y2), (20, 24, 32), -1)
        cv2.addWeighted(overlay, 0.58, ui, 0.42, 0, ui)
        cv2.rectangle(ui, (card_x1, card_y1), (card_x2, card_y2), (70, 90, 115), 1)

    # Hand ROI box
    cv2.rectangle(ui, (x1, y1), (x2, y2), (0, 220, 255), 2)
    lbl_y = max(22, y1 - 8)
    roi_text = "Put your hand here  [Flip: ON]" if mirror_roi else "Put your hand here"
    cv2.putText(ui, roi_text, (x1, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2, cv2.LINE_AA)

    # Left column: current sign, confidence, hold-to-type progress bar
    shown = {"nothing": "-", "space": "SPC", "del": "DEL"}.get(label, label)
    sign_scale = 2.6 if len(shown) > 1 else 3.2
    cv2.putText(ui, shown, (lx, int(h * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, sign_scale,
                (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(ui, f"{conf * 100:.0f}% sure", (lx, int(h * 0.42) + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                (230, 235, 240), 2, cv2.LINE_AA)
    by = int(h * 0.42) + 52
    cv2.rectangle(ui, (lx, by), (lx + bar_w, by + 14), (60, 65, 75), -1)
    cv2.rectangle(ui, (lx, by), (lx + int(bar_w * state.progress), by + 14), (0, 210, 90), -1)
    cv2.putText(ui, "hold the sign to type it", (lx, by + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (200, 210, 220), 1, cv2.LINE_AA)

    # Bottom text panel
    ph = 96
    cv2.rectangle(ui, (0, h - ph), (w, h), (22, 24, 30), -1)
    txt = state.text[-42:]
    cv2.putText(ui, txt + "_", (12, h - ph + 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    s = "   ".join(f"[{i + 1}] {wd}" for i, wd in enumerate(sugg)) or "(suggestions appear while you spell)"
    cv2.putText(ui, s, (12, h - ph + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(ui, "q quit | c clear | BKSP del | 1-3 word | m flip hand | s save | v speak", (12, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (175, 185, 195), 1, cv2.LINE_AA)

    # Top banner for demo model or transient status
    if is_demo:
        cv2.rectangle(ui, (0, 0), (w, 28), (0, 95, 200), -1)
        cv2.putText(ui, "DEMO MODEL (synthetic) - Train on real hand photos (Option 1 or 2)",
                    (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if status:
        sy = 50 if is_demo else 26
        cv2.putText(ui, status, (12, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120), 2, cv2.LINE_AA)
    return ui


# ----------------------------------------------------------------------------
# Synthetic demo data (ONLY for smoke-testing the pipeline - not real signs)
# ----------------------------------------------------------------------------
def synth_image(cls_idx, rng):
    bg = rng.integers(30, 120, 3)
    img = np.full((200, 200, 3), bg, np.uint8)
    r = np.random.default_rng(1000 + cls_idx)
    angles, lengths = r.uniform(-60, 60, 5), r.uniform(25, 75, 5)
    cx, cy = 100 + int(rng.integers(-8, 9)), 125 + int(rng.integers(-8, 9))
    skin = tuple(int(v) for v in (rng.integers(120, 160), rng.integers(140, 180), rng.integers(190, 230)))
    cv2.ellipse(img, (cx, cy), (38, 34), 0, 0, 360, skin, -1)
    for k in range(5):
        base = (cx - 30 + k * 15, cy - 25)
        a = np.deg2rad(angles[k] + rng.normal(0, 3))
        L = lengths[k] * rng.uniform(0.93, 1.07)
        tip = (int(base[0] + L * np.sin(a)), int(base[1] - L * np.cos(a)))
        cv2.line(img, base, tip, skin, 12)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    return img


def make_demo(out_dir, per_class=50, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    marker = os.path.join(out_dir, ".signspell_demo")
    with open(marker, "w", encoding="utf-8") as f:
        f.write("Synthetic demo dataset generated for pipeline smoke-testing only (not real ASL photos).\n")
    for ci, c in enumerate(CLASSES):
        d = os.path.join(out_dir, c)
        os.makedirs(d, exist_ok=True)
        for i in range(per_class):
            write_image(os.path.join(d, f"{c}_{i:04d}.jpg"), synth_image(ci, rng))
    return out_dir
