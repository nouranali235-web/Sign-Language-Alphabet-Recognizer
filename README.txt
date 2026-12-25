SignSpell - Real-Time ASL Hand Gesture Translator (Desktop GUI, Works Offline Out of the Box)

QUICK START (Windows)
 1. Double-click SignSpell.exe -> the graphical desktop app opens immediately!
 2. Click "تشغيل الكاميرا" (Open Camera).
 3. Show any hand gesture from the right-side Visual Gesture Guide (or SignSpell_Guide_AR.pdf)
    in front of your webcam -> SignSpell tracks your 21 hand joints and types letters/words live!
 4. Click word suggestion pills [1] [2] [3], click "نطق النص" to hear it spoken aloud,
    or click "حفظ النص" to save into transcript.txt.

NO TRAINING NEEDED!
 SignSpell ships with a bundled MediaPipe 21-point Hand Landmarker + pre-trained neural
 network for 21 gestures (19 ASL letters: A, B, C, D, E, F, G, H, I, K, L, O, R, S, U, V,
 W, X, Y + SPACE open palm + DEL thumbs down) working for both left and right hands.

Optional: Click "أدوات التدريب والفحص" inside the GUI to train an additional custom image
model on Kaggle ASL Alphabet or your own webcam dataset.

Files:
  SignSpell.exe          Ready-to-run Windows Desktop GUI executable
  SignSpell_Guide_AR.pdf Full Arabic guide with illustrated hand gestures to try right away
  gui.py                 Modern Tkinter + Pillow desktop interface
  landmarks.py           MediaPipe 21-landmark tracker, bundled MLP classifier & diagram renderer
  core.py                Spelling logic, autocomplete, speech, and custom HOG+PCA+MLP trainer
  signspell.py           Entry point (GUI default + CLI tools + selftest)
  assets/                Bundled hand_landmarker.task + builtin_landmark_model.joblib
