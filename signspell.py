"""SignSpell - Real-Time ASL Hand Gesture Translator (Desktop GUI + CLI).

Usage:
    SignSpell.exe                     (launches the modern Desktop GUI directly)
    python signspell.py               (launches the modern Desktop GUI directly)
    python signspell.py menu          (legacy console interactive menu)
    python signspell.py train  --data DATA_DIR [--per-class 600] [--flip]
    python signspell.py collect --data DATA_DIR
    python signspell.py run
    python signspell.py demo-data
    python signspell.py selftest
"""
import argparse
import multiprocessing
import os
import sys
import tempfile
import time

# Prevent crashes in PyInstaller --windowed (--noconsole) builds when stdout/stderr is None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

import cv2
import numpy as np

import core

HERE = core.app_dir()
DEFAULT_DATA = os.path.join(HERE, "data")
DEFAULT_MODEL = os.path.join(HERE, "model.joblib")


def _is_demo_dataset(data_dir):
    if not data_dir or not os.path.isdir(data_dir):
        return False
    if os.path.exists(os.path.join(data_dir, ".signspell_demo")):
        return True
    for _dp, _dn, fn in os.walk(data_dir):
        if ".signspell_demo" in fn:
            return True
    return False


def _model_summary(model_path):
    if not os.path.exists(model_path):
        return "Not trained yet (GUI uses built-in 21-landmark AI out of the box)"
    try:
        import joblib
        d = joblib.load(model_path)
        acc = float(d.get("accuracy", 0.0)) * 100.0
        n_cls = len(d.get("classes", []))
        tag = "DEMO synthetic" if d.get("is_demo") else "Real dataset"
        created = d.get("created", "")
        return f"Ready ({n_cls} classes, {acc:.1f}% acc, {tag}" + (f", {created})" if created else ")")
    except Exception:
        return "Present (could not read metadata)"


def _data_summary(data_dir):
    if not os.path.isdir(data_dir):
        return "Not found yet (put Kaggle ASL dataset here or use Option 2)"
    items = core.list_images(data_dir)
    if not items:
        return "Empty (no class folders A-Z/del/nothing/space with images)"
    n_cls = len({c for _p, c in items})
    return f"{len(items)} images across {n_cls} classes"


# ----------------------------------------------------------------------------
def cmd_train(data, model_path, per_class, flip):
    items = core.list_images(data, per_class=per_class)
    if not items:
        print(f"No class folders (A-Z, del, nothing, space) with images found under:\n  {data}")
        return 1
    classes = sorted({c for _p, c in items})
    is_demo = _is_demo_dataset(data)
    print(f"Found {len(items)} images in {len(classes)} classes." + (" [DEMO synthetic]" if is_demo else ""))
    png = os.path.splitext(model_path)[0] + "_confusion.png"
    core.train(items, model_path, flip=flip, confusion_png=png, is_demo=is_demo)
    return 0


def _count_existing(data_dir, cls_name):
    d = os.path.join(data_dir, cls_name)
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.lower().endswith(core.IMG_EXT))


def cmd_collect(data):
    cap = core.open_camera()
    if cap is None:
        print("Could not open the camera.")
        return 1
    os.makedirs(data, exist_ok=True)
    keymap = {ord("1"): "space", ord("2"): "del", ord("0"): "nothing"}
    sel, rec, n, saved = None, False, 0, {}
    existing_counts = {}
    win = "SignSpell - Collect Samples"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = core.roi_box(w, h)
        n += 1
        if rec and sel and n % 3 == 0:
            d = os.path.join(data, sel)
            os.makedirs(d, exist_ok=True)
            core.write_image(os.path.join(d, f"cam_{int(time.time() * 1000)}.jpg"), frame[y1:y2, x1:x2])
            saved[sel] = saved.get(sel, 0) + 1
            existing_counts[sel] = existing_counts.get(sel, 0) + 1

        ui = frame.copy()
        box_color = (0, 0, 255) if rec else (0, 220, 255)
        cv2.rectangle(ui, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(ui, "Put your hand here", (x1, max(44, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2, cv2.LINE_AA)
        cv2.rectangle(ui, (0, 0), (w, 34), (22, 24, 30), -1)
        if sel:
            state_lbl = "RECORDING" if rec else "PAUSED"
            state_col = (80, 90, 255) if rec else (80, 255, 130)
            top_info = f"Class: {sel}  |  {state_lbl}  |  Session: {saved.get(sel, 0)}  |  Total: {existing_counts.get(sel, 0)}"
        else:
            state_col = (0, 220, 255)
            top_info = "Press A-Z (or 1=space, 2=del, 0=nothing) to select a class"
        cv2.putText(ui, top_info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, state_col, 1, cv2.LINE_AA)
        cv2.rectangle(ui, (0, h - 30), (w, h), (22, 24, 30), -1)
        cv2.putText(ui, "A-Z / 1=space 2=del 0=nothing : class  |  SPACE : record/pause  |  q : quit",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 210), 1, cv2.LINE_AA)

        cv2.imshow(win, ui)
        k = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k in (ord("q"), 27):
            break
        if k == 32:
            rec = not rec and sel is not None
        elif k in keymap:
            sel, rec = keymap[k], False
            existing_counts[sel] = _count_existing(data, sel)
        elif 97 <= k <= 122 or 65 <= k <= 90:
            sel, rec = chr(k).upper(), False
            existing_counts[sel] = _count_existing(data, sel)
    cap.release()
    cv2.destroyAllWindows()
    print("Saved frames:", saved or "none")
    return 0


def cmd_run(model_path):
    if not os.path.exists(model_path):
        print(f"No custom image model at {model_path}. Launch GUI directly for built-in 21-landmark AI!")
        return 1
    pred = core.Predictor(model_path)
    is_demo = bool(pred.meta.get("is_demo", False))
    cap = core.open_camera()
    if cap is None:
        print("Could not open the camera.")
        return 1
    state = core.SpellState()
    status, status_until = "", 0
    mirror_roi = False
    win = "SignSpell"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        box = core.roi_box(w, h)
        x1, y1, x2, y2 = box
        roi = frame[y1:y2, x1:x2]
        if mirror_roi:
            roi = cv2.flip(roi, 1)
        label, conf = pred.predict(roi)
        state.update(label, conf)
        if time.time() > status_until:
            status = ""
        sugg = core.suggest(state.text)
        cv2.imshow(win, core.draw_ui(frame, box, label, conf, state, sugg, status,
                                     mirror_roi=mirror_roi, is_demo=is_demo))
        k = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k in (ord("q"), 27):
            break
        elif k == ord("c"):
            state.text = ""
        elif k in (8, 127):
            state.text = state.text[:-1]
        elif k in (ord("1"), ord("2"), ord("3")) and len(sugg) >= k - 48:
            state.accept(sugg[k - 49])
        elif k == ord("m"):
            mirror_roi = not mirror_roi
            status = "Hand orientation flip: ON" if mirror_roi else "Hand orientation flip: OFF"
            status_until = time.time() + 2
        elif k == ord("s"):
            path = os.path.join(HERE, "transcript.txt")
            with open(path, "a", encoding="utf-8") as f:
                f.write(state.text.strip() + "\n")
            status, status_until = "Saved to transcript.txt", time.time() + 2
        elif k == ord("v"):
            ok_speak = core.speak(state.text)
            status, status_until = ("Speaking..." if ok_speak else "Speech works on Windows only"), time.time() + 2
    cap.release()
    cv2.destroyAllWindows()
    return 0


def cmd_demo(out):
    print(f"Generating SYNTHETIC demo images (pipeline smoke-test only) in:\n  {out}")
    core.make_demo(out, per_class=150)
    print("Done. Now run Train and point it at this folder.")
    return 0


# ----------------------------------------------------------------------------
def selftest(include_gui=True):
    """End-to-end check without a camera (HOG pipeline + 21-landmark AI + GUI)."""
    import landmarks
    fails = []

    def check(name, cond, extra=""):
        print(("PASS  " if cond else "FAIL  ") + name + (f"  {extra}" if extra else ""))
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "asl_alphabet_train", "asl_alphabet_train")
        core.make_demo(data, per_class=150, seed=1)
        items = core.list_images(os.path.join(tmp, "asl_alphabet_train"))
        check("dataset finder (nested Kaggle layout, 29 classes)",
              len({c for _p, c in items}) == 29 and len(items) == 29 * 150, f"{len(items)} images")

        model_path = os.path.join(tmp, "m.joblib")
        acc = core.train(items, model_path, confusion_png=os.path.join(tmp, "cm.png"),
                         log=lambda *_: None, is_demo=True)
        check("training accuracy on held-out synthetic data >= 90%", acc >= 0.90, f"{acc * 100:.1f}%")
        check("confusion matrix image written", os.path.exists(os.path.join(tmp, "cm.png")))

        pred = core.Predictor(model_path)
        rng = np.random.default_rng(99)
        ok = sum(pred.predict(core.synth_image(i, rng))[0] == core.CLASSES[i]
                 for i in range(29) for _ in range(3))
        check("fresh images predicted correctly (>= 75 of 87; chance would be ~3)", ok >= 75, f"{ok}/87")

        s = core.SpellState()
        for lab in ["H"] * 25 + ["nothing"] * 10 + ["I"] * 25 + ["nothing"] * 10 + ["space"] * 25:
            s.update(lab, 0.95)
        check("spelling state: 'H','I','space' -> 'HI '", s.text == "HI ", repr(s.text))
        s2 = core.SpellState()
        for lab in ["L"] * 25 + ["nothing"] * 10 + ["L"] * 25:
            s2.update(lab, 0.95)
        check("double letter needs a pause between: 'LL'", s2.text == "LL", repr(s2.text))
        s3 = core.SpellState()
        for lab in ["L"] * 60:
            s3.update(lab, 0.95)
        check("holding one sign does not repeat the letter", s3.text == "L", repr(s3.text))
        s4 = core.SpellState()
        s4.text = "HE"
        check("word suggestions for 'HE' include 'hello'", "hello" in core.suggest("HE", 3), str(core.suggest("HE", 3)))
        s4.accept("hello")
        check("accepting a suggestion", s4.text == "HELLO ", repr(s4.text))

        frame = np.full((480, 640, 3), 90, np.uint8)
        ui = core.draw_ui(frame, core.roi_box(640, 480), "H", 0.93, s4, ["hello"], "test")
        out_png = os.path.join(tempfile.gettempdir(), "signspell_ui_preview.png")
        cv2.imwrite(out_png, ui)
        check("UI renders", ui.shape == frame.shape and os.path.exists(out_png), out_png)

    # New 21-landmark AI & GUI checks
    tracker_ok = False
    try:
        tr = landmarks.HandTracker()
        tr.close()
        tracker_ok = True
    except Exception as exc:
        tracker_ok = False
        print(f"  HandTracker error: {exc}")
    check("MediaPipe 21-landmark HandTracker loads bundled hand_landmarker.task", tracker_ok)

    clf = landmarks.LandmarkASLClassifier()
    ok_r, ok_l = 0, 0
    for lab in landmarks.GESTURE_LABELS:
        p = landmarks.canonical_pose(lab)
        if clf.predict(p)[0] == lab:
            ok_r += 1
        pm = p.copy()
        pm[:, 0] = -pm[:, 0]
        if clf.predict(pm)[0] == lab:
            ok_l += 1
    n_g = len(landmarks.GESTURE_LABELS)
    check("21-landmark ASL classifier right-hand gestures", ok_r == n_g, f"{ok_r}/{n_g}")
    check("21-landmark ASL classifier left-hand mirrored gestures", ok_l == n_g, f"{ok_l}/{n_g}")

    diag = landmarks.render_gesture_diagram("V", size=140, dark=True)
    check("gesture diagram renderer", diag is not None and diag.shape == (140, 140, 3))

    if include_gui:
        gui_ok = False
        try:
            import gui
            app = gui.SignSpellApp(headless_test=True)
            app.root.update_idletasks()
            app.close()
            gui_ok = True
        except Exception as exc:
            print(f"  GUI test error: {exc}")
        check("Desktop GUI instantiates and closes cleanly", gui_ok)

    print("\nALL TESTS PASSED" if not fails else f"\n{len(fails)} TEST(S) FAILED: {fails}")
    return 0 if not fails else 1


# ----------------------------------------------------------------------------
def ask(prompt, default=None):
    v = input(prompt).strip().strip('"').strip("'")
    return v or default


def menu():
    while True:
        print("\n====================  SignSpell  ====================")
        print(f" Model   : {_model_summary(DEFAULT_MODEL)}")
        print(f" Dataset : {_data_summary(DEFAULT_DATA)}")
        print("-----------------------------------------------------")
        print(" 1) Train a model from a dataset folder")
        print(" 2) Collect my own samples with the camera")
        print(" 3) Run live recognition (custom image model)")
        print(" 4) Create synthetic demo data")
        print(" 5) Run self-test")
        print(" 6) Open Desktop GUI")
        print(" 0) Exit")
        c = ask("Choose: ")
        try:
            if c == "1":
                d = ask(f"Dataset folder [{DEFAULT_DATA}]: ", DEFAULT_DATA)
                pc = int(ask("Max images per class [600] (0 = all): ", "600"))
                fl = ask("Also train on mirrored copies? y/N: ", "n").lower() == "y"
                cmd_train(d, DEFAULT_MODEL, pc or None, fl)
            elif c == "2":
                cmd_collect(ask(f"Where to save [{DEFAULT_DATA}]: ", DEFAULT_DATA))
            elif c == "3":
                cmd_run(DEFAULT_MODEL)
            elif c == "4":
                cmd_demo(os.path.join(HERE, "demo_data"))
            elif c == "5":
                selftest()
            elif c == "6":
                import gui
                gui.run_gui()
            elif c == "0":
                return 0
            else:
                print("Invalid choice, enter 0-6.")
        except KeyboardInterrupt:
            print("\n(cancelled)")
        except Exception as e:
            print(f"Error: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="SignSpell")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("gui")
    sub.add_parser("menu")
    t = sub.add_parser("train")
    t.add_argument("--data", default=DEFAULT_DATA)
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--per-class", type=int, default=600)
    t.add_argument("--flip", action="store_true")
    c = sub.add_parser("collect")
    c.add_argument("--data", default=DEFAULT_DATA)
    r = sub.add_parser("run")
    r.add_argument("--model", default=DEFAULT_MODEL)
    sub.add_parser("demo-data")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "menu":
        return menu()
    if a.cmd == "train":
        return cmd_train(a.data, a.model, a.per_class, a.flip)
    if a.cmd == "collect":
        return cmd_collect(a.data)
    if a.cmd == "run":
        return cmd_run(a.model)
    if a.cmd == "demo-data":
        return cmd_demo(os.path.join(HERE, "demo_data"))
    if a.cmd == "selftest":
        return selftest()
    import gui
    return gui.run_gui()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
