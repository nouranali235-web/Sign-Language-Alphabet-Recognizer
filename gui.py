"""SignSpell Modern Desktop GUI (Tkinter + Pillow + OpenCV + MediaPipe 21-Landmark AI).

Double-clicking SignSpell.exe opens this graphical window directly:
- Click 'تشغيل الكاميرا' (Open Camera)
- Hold any gesture from the right-side Visual Gesture Guide (or PDF) in front of the camera
- Watch the 21-point AI hand skeleton track your fingers and type letters/words immediately!
"""
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import core
import landmarks

BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
BG_PANEL = "#162032"
BORDER = "#334155"
FG_TEXT = "#f1f5f9"
FG_MUTED = "#94a3b8"
ACCENT_CYAN = "#0ea5e9"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
ACCENT_BLUE = "#2563eb"

ENGINE_LANDMARKS = "تتبّع مفاصل اليد الذكي (جاهز فوراً بدون تدريب)"
ENGINE_CUSTOM = "نموذج الصور المخصص (model.joblib)"


class SignSpellApp:
    def __init__(self, root=None, headless_test=False):
        self.root = root or tk.Tk()
        self.root.title("SignSpell — مترجم لغة الإشارة الذكي بالذكاء الاصطناعي")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1180x760")
        self.root.minsize(1020, 680)
        if headless_test:
            self.root.withdraw()

        self.cap = None
        self.running = False
        self.after_id = None
        self.tracker = None
        self.lm_clf = None
        self.custom_pred = None
        self.mirror_roi = False
        self.state = core.SpellState(window=7, need=5, min_conf=0.55, hold=11)
        self.last_commit_time = 0.0
        self.last_commit_label = ""
        self._photo_refs = []
        self._video_photo = None
        self._syncing_text = False

        self.engine_var = tk.StringVar(value=ENGINE_LANDMARKS)
        self.status_var = tk.StringVar(value="● جاهز — اضغط «تشغيل الكاميرا» وابدأ الإشارة بيدك")
        self.text_var = tk.StringVar(value="")
        self.text_var.trace_add("write", self._on_entry_edited)

        self._build_ui()
        self._show_placeholder()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Dark.TCombobox", fieldbackground=BG_CARD, background=BG_CARD,
                        foreground=FG_TEXT, arrowcolor=FG_TEXT, bordercolor=BORDER)

        # ---- Top Header Bar ----
        header = tk.Frame(self.root, bg=BG_CARD, height=62, padx=16, pady=10,
                          highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill=tk.X, side=tk.TOP)

        title_lbl = tk.Label(
            header,
            text="SignSpell  |  مترجم لغة الإشارة الذكي بالذكاء الاصطناعي",
            bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 14, "bold"),
        )
        title_lbl.pack(side=tk.RIGHT)

        eng_frame = tk.Frame(header, bg=BG_CARD)
        eng_frame.pack(side=tk.LEFT)
        tk.Label(eng_frame, text="محرّك التعرّف:", bg=BG_CARD, fg=FG_MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side=tk.RIGHT, padx=(6, 0))
        self.engine_combo = ttk.Combobox(
            eng_frame, textvariable=self.engine_var, state="readonly", width=40,
            values=[ENGINE_LANDMARKS, ENGINE_CUSTOM], style="Dark.TCombobox",
            font=("Segoe UI", 9),
        )
        self.engine_combo.pack(side=tk.RIGHT)
        self.engine_combo.bind("<<ComboboxSelected>>", self._on_engine_change)

        # ---- Status Bar Strip ----
        status_bar = tk.Frame(self.root, bg=BG_PANEL, padx=16, pady=5)
        status_bar.pack(fill=tk.X, side=tk.TOP)
        self.status_lbl = tk.Label(
            status_bar, textvariable=self.status_var, bg=BG_PANEL, fg=ACCENT_CYAN,
            font=("Segoe UI", 10, "bold"), anchor="e",
        )
        self.status_lbl.pack(fill=tk.X)

        # ---- Main Split Body (Camera Stage + Right Gesture Guide) ----
        body = tk.Frame(self.root, bg=BG_DARK, padx=14, pady=10)
        body.pack(fill=tk.BOTH, expand=True)

        # Right column: Scrollable Visual Gesture Cheat-Sheet
        guide_outer = tk.Frame(body, bg=BG_CARD, width=390,
                               highlightbackground=BORDER, highlightthickness=1)
        guide_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        guide_outer.pack_propagate(False)

        guide_hdr = tk.Frame(guide_outer, bg="#172554", padx=10, pady=8)
        guide_hdr.pack(fill=tk.X)
        tk.Label(
            guide_hdr, text="دليل الحركات السريع — حرّك يدك أمام الكاميرا",
            bg="#172554", fg="#ffffff", font=("Segoe UI", 11, "bold"),
        ).pack(anchor="e")
        tk.Label(
            guide_hdr, text="ثبّت الحركة نصف ثانية لكتابة الحرف (اضغط أي بطاقة للتفاصيل)",
            bg="#172554", fg="#cbd5e1", font=("Segoe UI", 9),
        ).pack(anchor="e")

        canvas_wrap = tk.Frame(guide_outer, bg=BG_CARD)
        canvas_wrap.pack(fill=tk.BOTH, expand=True)
        self.guide_canvas = tk.Canvas(canvas_wrap, bg=BG_CARD, highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_wrap, orient=tk.VERTICAL, command=self.guide_canvas.yview)
        self.guide_inner = tk.Frame(self.guide_canvas, bg=BG_CARD)
        self.guide_inner.bind(
            "<Configure>",
            lambda _e: self.guide_canvas.configure(scrollregion=self.guide_canvas.bbox("all")),
        )
        self.guide_canvas.create_window((0, 0), window=self.guide_inner, anchor="nw")
        self.guide_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.LEFT, fill=tk.Y)
        self.guide_canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.guide_canvas.bind_all(
            "<MouseWheel>",
            lambda e: self.guide_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
            if self.guide_canvas.winfo_exists() else None,
        )
        self._populate_gesture_cards()

        # Left/Center column: Live Camera Stage
        cam_card = tk.Frame(body, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        cam_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(cam_card, bg="#0b1120", bd=0)
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # ---- Bottom Typing & Control Deck ----
        bottom = tk.Frame(self.root, bg=BG_CARD, padx=16, pady=12,
                          highlightbackground=BORDER, highlightthickness=1)
        bottom.pack(fill=tk.X, side=tk.BOTTOM)

        # Output Text Box
        txt_row = tk.Frame(bottom, bg=BG_CARD)
        txt_row.pack(fill=tk.X, pady=(0, 8))
        tk.Label(txt_row, text="النص المكتوب:", bg=BG_CARD, fg=FG_MUTED,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.RIGHT, padx=(8, 0))
        self.text_entry = tk.Entry(
            txt_row, textvariable=self.text_var, bg="#0b1120", fg="#ffffff",
            insertbackground="#38bdf8", font=("Consolas", 18, "bold"),
            relief=tk.FLAT, highlightbackground=ACCENT_CYAN, highlightthickness=1,
        )
        self.text_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 4))

        # Word Suggestions Row
        sugg_row = tk.Frame(bottom, bg=BG_CARD)
        sugg_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(sugg_row, text="اقتراحات الكلمات:", bg=BG_CARD, fg=FG_MUTED,
                 font=("Segoe UI", 10, "bold")).pack(side=tk.RIGHT, padx=(8, 0))
        self.sugg_buttons = []
        for i in range(3):
            b = tk.Button(
                sugg_row, text=f"[{i + 1}] —", bg=BG_PANEL, fg="#38bdf8",
                activebackground="#0369a1", activeforeground="#ffffff",
                relief=tk.FLAT, font=("Segoe UI", 10, "bold"), padx=14, pady=3,
                cursor="hand2", state=tk.DISABLED,
                command=lambda idx=i: self._accept_suggestion(idx),
            )
            b.pack(side=tk.RIGHT, padx=4)
            self.sugg_buttons.append(b)

        # Primary Action Buttons Row
        btn_row = tk.Frame(bottom, bg=BG_CARD)
        btn_row.pack(fill=tk.X)

        self.cam_btn = self._mk_btn(
            btn_row, "▶  تشغيل الكاميرا", ACCENT_GREEN, "#059669",
            self.toggle_camera, font_size=11, padx=20,
        )
        self.cam_btn.pack(side=tk.RIGHT, padx=(0, 6))

        self._mk_btn(btn_row, "␣  مسافة", "#334155", "#475569", self._add_space).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(btn_row, "⌫  حذف حرف", "#334155", "#475569", self._backspace).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(btn_row, "🗑  مسح الكل", "#7f1d1d", "#991b1b", self._clear_text).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(btn_row, "🔊  نطق النص", ACCENT_BLUE, "#1d4ed8", self._speak_text).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(btn_row, "💾  حفظ النص", "#0e7490", "#0891b2", self._save_text).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(btn_row, "⚙  تدريب وفحص", "#475569", "#64748b", self._open_tools_dialog).pack(side=tk.LEFT, padx=4)

    def _mk_btn(self, parent, text, bg, active_bg, cmd, font_size=10, padx=12):
        return tk.Button(
            parent, text=text, bg=bg, fg="#ffffff",
            activebackground=active_bg, activeforeground="#ffffff",
            relief=tk.FLAT, font=("Segoe UI", font_size, "bold"),
            padx=padx, pady=7, cursor="hand2", command=cmd,
        )

    def _populate_gesture_cards(self):
        # Put the easiest, most popular gestures first
        order = [
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "L",
            "O", "U", "V", "W", "Y", "space", "del", "K", "R", "S", "X",
        ]
        for idx, lab in enumerate(order):
            badge, desc = landmarks.GESTURE_INFO[lab]
            r, c = divmod(idx, 2)
            card = tk.Frame(self.guide_inner, bg=BG_PANEL, padx=6, pady=6,
                            highlightbackground=BORDER, highlightthickness=1, width=172)
            card.grid(row=r, column=c, padx=5, pady=5, sticky="nsew")

            bgr = landmarks.render_gesture_diagram(lab, size=110, dark=True)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self._photo_refs.append(photo)

            img_lbl = tk.Label(card, image=photo, bg=BG_PANEL, cursor="hand2")
            img_lbl.pack()
            txt_lbl = tk.Label(
                card, text=desc, bg=BG_PANEL, fg="#cbd5e1",
                font=("Segoe UI", 8), wraplength=156, justify="right", cursor="hand2",
            )
            txt_lbl.pack(fill=tk.X, pady=(4, 0))

            def _hint(_e, b=badge, d=desc):
                self.status_var.set(f"● حركة [{b}]: {d}")

            card.bind("<Button-1>", _hint)
            img_lbl.bind("<Button-1>", _hint)
            txt_lbl.bind("<Button-1>", _hint)

    def _show_placeholder(self):
        w, h = 720, 480
        canvas = np.full((h, w, 3), (32, 22, 15), dtype=np.uint8)
        # Decorative subtle hand diagram in center
        diag = landmarks.render_gesture_diagram("V", size=190, dark=True)
        dx = (w - 190) // 2
        dy = 95
        canvas[dy:dy + 190, dx:dx + 190] = diag
        cv2.putText(canvas, "SignSpell AI Ready", (w // 2 - 140, 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (240, 210, 60), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Click 'Start Camera' below, then show any gesture!",
                    (w // 2 - 235, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, "21-Point Hand Landmark AI  |  Works Offline  |  Left & Right Hand",
                    (w // 2 - 255, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1, cv2.LINE_AA)
        self._display_bgr(canvas)

    def _display_bgr(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lw = max(320, self.video_label.winfo_width() or 720)
        lh = max(240, self.video_label.winfo_height() or 480)
        ih, iw = rgb.shape[:2]
        scale = min(lw / iw, lh / ih)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        self._video_photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.video_label.configure(image=self._video_photo)

    # ------------------------------------------------------------------
    # Camera & AI Engine Lifecycle
    # ------------------------------------------------------------------
    def _ensure_engine_loaded(self):
        if self.engine_var.get() == ENGINE_LANDMARKS:
            if self.tracker is None:
                self.status_var.set("● جاري تحميل محرك تتبّع مفاصل اليد بالذكاء الاصطناعي...")
                self.root.update_idletasks()
                self.tracker = landmarks.HandTracker()
            if self.lm_clf is None:
                self.lm_clf = landmarks.LandmarkASLClassifier()
            return True
        # Custom image model mode
        model_path = os.path.join(core.app_dir(), "model.joblib")
        if not os.path.exists(model_path):
            messagebox.showwarning(
                "لا يوجد نموذج مخصص بعد",
                "لم يتم العثور على ملف model.joblib بعد.\n"
                "يمكنك استخدام «تتبّع مفاصل اليد الذكي» مباشرةً بدون تدريب، أو التدريب من زر «تدريب وفحص».",
            )
            self.engine_var.set(ENGINE_LANDMARKS)
            return self._ensure_engine_loaded()
        if self.custom_pred is None:
            self.custom_pred = core.Predictor(model_path)
        return True

    def _on_engine_change(self, _e=None):
        if self.running:
            try:
                self._ensure_engine_loaded()
                self.status_var.set(f"● تم التبديل إلى: {self.engine_var.get()}")
            except Exception as exc:
                messagebox.showerror("خطأ", str(exc))

    def toggle_camera(self):
        if self.running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        try:
            self._ensure_engine_loaded()
        except Exception as exc:
            messagebox.showerror("خطأ في تحميل الذكاء الاصطناعي", str(exc))
            return
        cap = core.open_camera(0)
        if cap is None:
            messagebox.showerror(
                "تعذّر فتح الكاميرا",
                "لم نتمكن من فتح كاميرا الويب.\nتأكد من توصيل الكاميرا وعدم استخدامها في برنامج آخر.",
            )
            return
        self.cap = cap
        self.running = True
        self.cam_btn.configure(text="⏹  إيقاف الكاميرا", bg=ACCENT_RED, activebackground="#dc2626")
        self.status_var.set("● الكاميرا تعمل — ارفع يدك أمام الكاميرا وثبّت الحركة نصف ثانية لكتابة الحرف")
        self._schedule_frame()

    def stop_camera(self):
        self.running = False
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except Exception:
                pass
            self.after_id = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.cam_btn.configure(text="▶  تشغيل الكاميرا", bg=ACCENT_GREEN, activebackground="#059669")
        self.status_var.set("● تم إيقاف الكاميرا — اضغط «تشغيل الكاميرا» للمتابعة")
        self._show_placeholder()

    def _schedule_frame(self):
        if not self.running or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.stop_camera()
            return

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if self.engine_var.get() == ENGINE_LANDMARKS and self.tracker is not None:
            pts, px_xy = self.tracker.detect(frame)
            if pts is not None:
                landmarks.draw_hand_skeleton(frame, px_xy)
                label, conf = self.lm_clf.predict(pts)
            else:
                label, conf = "nothing", 1.0
        else:
            box = core.roi_box(w, h)
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
            roi = frame[y1:y2, x1:x2]
            if self.mirror_roi:
                roi = cv2.flip(roi, 1)
            label, conf = self.custom_pred.predict(roi)

        committed = self.state.update(label, conf)
        if committed is not None:
            self.last_commit_time = time.time()
            self.last_commit_label = committed
            self._sync_text_from_state()

        self._draw_video_hud(frame, label, conf)
        self._display_bgr(frame)
        self.after_id = self.root.after(20, self._schedule_frame)

    def _draw_video_hud(self, frame, label, conf):
        """Draw compact translucent sign/confidence/progress HUD on top-left of live video."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (218, 152), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        border_col = (50, 220, 120) if (time.time() - self.last_commit_time) < 0.45 else (70, 95, 130)
        cv2.rectangle(frame, (12, 12), (218, 152), border_col, 2)

        shown = {"nothing": "-", "space": "SPC", "del": "DEL"}.get(label, label)
        fscale = 2.1 if len(shown) <= 1 else 1.5
        cv2.putText(frame, shown, (26, 78), cv2.FONT_HERSHEY_SIMPLEX, fscale,
                    (255, 255, 255), 4, cv2.LINE_AA)
        conf_txt = f"{conf * 100:.0f}%" if label != "nothing" else "No hand"
        cv2.putText(frame, conf_txt, (126, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (56, 189, 248), 2, cv2.LINE_AA)

        # Hold-to-type green progress bar
        bx, by, bw, bh = 24, 102, 180, 14
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (55, 65, 85), -1)
        cv2.rectangle(frame, (bx, by), (bx + int(bw * self.state.progress), by + bh), (16, 210, 110), -1)
        cv2.putText(frame, "Hold steady to type", (24, 138), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (203, 213, 225), 1, cv2.LINE_AA)

        if (time.time() - self.last_commit_time) < 0.7:
            cv2.putText(frame, f"Typed: {self.last_commit_label.upper()}", (234, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 140), 2, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Text, Suggestions, Voice, Save & Tools Dialog
    # ------------------------------------------------------------------
    def _sync_text_from_state(self):
        self._syncing_text = True
        self.text_var.set(self.state.text)
        self.text_entry.icursor(tk.END)
        self._syncing_text = False
        self._refresh_suggestions()

    def _on_entry_edited(self, *_args):
        if self._syncing_text:
            return
        self.state.text = self.text_var.get()
        self._refresh_suggestions()

    def _refresh_suggestions(self):
        sugg = core.suggest(self.state.text, 3)
        for i, btn in enumerate(self.sugg_buttons):
            if i < len(sugg):
                btn.configure(text=f"[{i + 1}] {sugg[i].upper()}", state=tk.NORMAL, bg="#0c4a6e")
            else:
                btn.configure(text=f"[{i + 1}] —", state=tk.DISABLED, bg=BG_PANEL)

    def _accept_suggestion(self, idx):
        sugg = core.suggest(self.state.text, 3)
        if idx < len(sugg):
            self.state.accept(sugg[idx])
            self._sync_text_from_state()

    def _add_space(self):
        self.state.text += " "
        self._sync_text_from_state()

    def _backspace(self):
        self.state.text = self.state.text[:-1]
        self._sync_text_from_state()

    def _clear_text(self):
        self.state.text = ""
        self._sync_text_from_state()

    def _speak_text(self):
        txt = self.state.text.strip()
        if not txt:
            self.status_var.set("● لا يوجد نص لنطقه حالياً")
            return
        ok = core.speak(txt)
        self.status_var.set("● جاري نطق النص صوتياً..." if ok else "● النطق الصوتي متاح على ويندوز فقط")

    def _save_text(self):
        txt = self.state.text.strip()
        if not txt:
            self.status_var.set("● لا يوجد نص لحفظه حالياً")
            return
        path = os.path.join(core.app_dir(), "transcript.txt")
        with open(path, "a", encoding="utf-8") as f:
            f.write(txt + "\n")
        self.status_var.set(f"● تم حفظ النص بنجاح في: {path}")

    def _open_tools_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("أدوات التدريب المخصص والفحص الذاتي")
        dlg.configure(bg=BG_DARK)
        dlg.geometry("560x420")
        dlg.transient(self.root)

        tk.Label(
            dlg, text="أدوات إضافية (اختيارية — البرنامج يعمل فوراً بدونها)",
            bg=BG_DARK, fg=FG_TEXT, font=("Segoe UI", 11, "bold"), pady=10,
        ).pack()

        log_box = tk.Text(dlg, bg="#0b1120", fg="#cbd5e1", font=("Consolas", 9),
                          height=14, relief=tk.FLAT, padx=8, pady=8)
        log_box.pack(fill=tk.BOTH, expand=True, padx=14, pady=6)

        def append_log(msg):
            if dlg.winfo_exists():
                dlg.after(0, lambda: (log_box.insert(tk.END, str(msg) + "\n"), log_box.see(tk.END)))

        def run_train():
            folder = filedialog.askdirectory(title="اختر مجلد صور التدريب (Kaggle ASL أو مجلد data)")
            if not folder:
                return
            append_log(f"Starting training on: {folder}")

            def _worker():
                try:
                    items = core.list_images(folder, per_class=600)
                    if not items:
                        append_log("No class folders (A-Z, del, nothing, space) found!")
                        return
                    out_m = os.path.join(core.app_dir(), "model.joblib")
                    png = os.path.join(core.app_dir(), "model_confusion.png")
                    core.train(items, out_m, flip=True, confusion_png=png, log=append_log)
                    self.custom_pred = None
                    append_log("DONE! You can now select 'نموذج الصور المخصص' from the top bar.")
                except Exception as exc:
                    append_log(f"Error: {exc}")

            threading.Thread(target=_worker, daemon=True).start()

        def run_selftest():
            append_log("Running full AI self-test ...")

            def _worker():
                import signspell
                import io
                import contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    signspell.selftest(include_gui=False)
                append_log(buf.getvalue())

            threading.Thread(target=_worker, daemon=True).start()

        row = tk.Frame(dlg, bg=BG_DARK, pady=10)
        row.pack(fill=tk.X, padx=14)
        self._mk_btn(row, "تدريب نموذج صور مخصص (Kaggle/data)", ACCENT_BLUE, "#1d4ed8", run_train).pack(side=tk.RIGHT, padx=4)
        self._mk_btn(row, "تشغيل الفحص الذاتي (Self-Test)", ACCENT_GREEN, "#059669", run_selftest).pack(side=tk.RIGHT, padx=4)

    def close(self):
        self.stop_camera()
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self):
        self.root.mainloop()


def run_gui():
    app = SignSpellApp()
    app.run()
    return 0
