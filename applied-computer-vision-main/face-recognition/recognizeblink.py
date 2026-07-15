"""
============================================================
LAB 4 (BONUS): Anti-Spoofing — Blink Detection
Script: recognize.py
Kompatibel dengan MediaPipe 0.10+ (Tasks API)
============================================================

CARA MENJALANKAN:
  pip install insightface onnxruntime opencv-python numpy mediapipe
  python recognize.py

  Saat pertama kali jalan, akan auto-download
  face_landmarker.task (~4MB) ke folder yang sama.

KONTROL WEBCAM:
  q       = keluar
  r       = rebuild database wajah
  l       = reset liveness semua wajah
  + / -   = naik/turun FR threshold
============================================================
"""

import cv2
import numpy as np
import pickle
import os
import sys
import time
import urllib.request
from pathlib import Path
from collections import deque

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR  = Path("known_faces")
DB_PATH          = "face_db.pkl"
MODEL_TASK_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "face_landmarker.task")
MODEL_TASK_URL   = ("https://storage.googleapis.com/mediapipe-models/"
                    "face_landmarker/face_landmarker/float16/1/face_landmarker.task")

# Face Recognition
FR_THRESHOLD     = 0.45
FR_MODEL         = "buffalo_s"
DET_SIZE         = (480, 480)
DETECT_EVERY     = 2
SCORE_SMOOTH     = 5
IOU_THRESH       = 0.35

# Liveness — Blink via blendshapes
# blink score > BLINK_THRESH = mata menutup
BLINK_THRESH     = 0.35
BLINK_CONSEC     = 2       # frame berturutan blink score tinggi = 1 kedipan
N_BLINKS_REQ     = 2       # kedipan untuk PASS
LIVENESS_TIMEOUT = 15.0    # detik timeout

# Blendshape index untuk kedipan mata
# Nama: "eyeBlinkLeft" = 9, "eyeBlinkRight" = 10
BLINK_LEFT_IDX   = 9
BLINK_RIGHT_IDX  = 10

COLOR_KNOWN   = (0, 200, 0)
COLOR_UNKNOWN = (0, 0, 220)
COLOR_PENDING = (0, 165, 255)
COLOR_FAIL    = (50, 50, 180)


# ============================================================
# DOWNLOAD HELPER
# ============================================================
def ensure_model_file():
    if os.path.exists(MODEL_TASK_PATH):
        size_mb = os.path.getsize(MODEL_TASK_PATH) / 1e6
        print(f"   face_landmarker.task ditemukan ({size_mb:.1f} MB)")
        return True

    print(f"   Mengunduh face_landmarker.task (~4MB) ...")
    print(f"   URL: {MODEL_TASK_URL}")
    try:
        def reporthook(count, block, total):
            pct = min(100, count * block * 100 // (total or 1))
            print(f"\r   Progress: {pct}%  ", end="", flush=True)
        urllib.request.urlretrieve(MODEL_TASK_URL, MODEL_TASK_PATH, reporthook)
        print(f"\r   ✅ Tersimpan: {MODEL_TASK_PATH}          ")
        return True
    except Exception as e:
        print(f"\n   ❌ Gagal download: {e}")
        print("   Download manual dan simpan ke:")
        print(f"   {MODEL_TASK_PATH}")
        return False


# ============================================================
# LOAD INSIGHTFACE
# ============================================================
def load_fr_model():
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name=FR_MODEL, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=DET_SIZE)
        print(f"✅ InsightFace '{FR_MODEL}' siap | det_size={DET_SIZE}")
        return app
    except ImportError:
        print("❌ pip install insightface onnxruntime opencv-python")
        sys.exit(1)


# ============================================================
# LOAD MEDIAPIPE 0.10+ (Tasks API + blendshapes)
# ============================================================
# Simpan hasil callback agar bisa diakses di loop utama
_mp_latest = {"faces": []}   # faces: list of {lms, blink_l, blink_r, bbox}

def _mp_callback(result, output_image, timestamp_ms):
    faces = []
    if result.face_landmarks:
        for i, lm_list in enumerate(result.face_landmarks):
            # Blendshape blink score
            blink_l, blink_r = 0.0, 0.0
            if result.face_blendshapes and i < len(result.face_blendshapes):
                bs = result.face_blendshapes[i]
                for cat in bs:
                    if cat.index == BLINK_LEFT_IDX:
                        blink_l = cat.score
                    elif cat.index == BLINK_RIGHT_IDX:
                        blink_r = cat.score

            # Simpan landmarks + score
            faces.append({
                "lms":     lm_list,
                "blink_l": blink_l,
                "blink_r": blink_r,
            })
    _mp_latest["faces"] = faces


def load_mp_model():
    try:
        import mediapipe as mp
        print(f"   MediaPipe versi: {mp.__version__}")
    except ImportError:
        print("❌ pip install mediapipe")
        sys.exit(1)

    if not ensure_model_file():
        sys.exit(1)

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_opts = mp_python.BaseOptions(model_asset_path=MODEL_TASK_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_faces=4,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,
        result_callback=_mp_callback,
    )
    landmarker = vision.FaceLandmarker.create_from_options(opts)
    print("✅ MediaPipe FaceLandmarker (Tasks API) siap")
    return landmarker


# ============================================================
# DATABASE
# ============================================================
def load_or_build_db(app):
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
        print(f"✅ Database: {len(db)} identitas → {list(db.keys())}")
        return db
    print("⚠ Database tidak ada → membangun dari known_faces/ ...")
    return build_database(app)


def build_database(app) -> dict:
    if not KNOWN_FACES_DIR.exists():
        KNOWN_FACES_DIR.mkdir()
        print(f"Folder '{KNOWN_FACES_DIR}' dibuat.")
        return {}

    db = {}
    print(f"\nMembangun database: {KNOWN_FACES_DIR.resolve()}")
    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        embs = []
        imgs = (list(person_dir.glob("*.jpg")) +
                list(person_dir.glob("*.jpeg")) +
                list(person_dir.glob("*.png")))
        print(f"\n📁 {name} ({len(imgs)} foto)")
        for p in sorted(imgs):
            img = cv2.imread(str(p))
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                print(f"   ⚠ Tidak ada wajah: {p.name}")
                continue
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
            embs.append(face.embedding)
            print(f"   ✓ {p.name}")
        if not embs:
            continue
        mean = np.stack(embs).mean(axis=0)
        db[name] = mean / (np.linalg.norm(mean) + 1e-8)
        print(f"   → Terdaftar ({len(embs)} foto)")

    if db:
        with open(DB_PATH, "wb") as f:
            pickle.dump(db, f)
        print(f"\n✅ Database disimpan: {len(db)} identitas")
    return db


# ============================================================
# FACE MATCHING
# ============================================================
def match_face(embedding, db, threshold=FR_THRESHOLD):
    if not db:
        return "Unknown", -1.0
    q = embedding / (np.linalg.norm(embedding) + 1e-8)
    best_name, best_sim = "Unknown", -1.0
    for name, ref in db.items():
        sim = float(np.dot(q, ref))
        if sim > best_sim:
            best_sim, best_name = sim, name
    return (best_name, best_sim) if best_sim >= threshold else ("Unknown", best_sim)


# ============================================================
# LIVENESS STATE — per wajah
# ============================================================
class LivenessState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.blink_count  = 0
        self.consec_above = 0   # frame berturutan blink score tinggi
        self.status       = "PENDING"
        self.start_time   = time.time()
        self.last_blink_score = 0.0

    @property
    def elapsed(self):
        return time.time() - self.start_time

    def update(self, blink_score):
        """
        blink_score = rata-rata eyeBlinkLeft + eyeBlinkRight (0-1)
        Semakin tinggi = mata semakin tertutup.
        """
        self.last_blink_score = blink_score
        if self.status != "PENDING":
            return

        if self.elapsed > LIVENESS_TIMEOUT:
            self.status = "FAIL"
            print("   ⛔ TIMEOUT — kemungkinan spoof!")
            return

        if blink_score > BLINK_THRESH:
            self.consec_above += 1
        else:
            # Score turun kembali → hitung sebagai 1 kedipan
            if self.consec_above >= BLINK_CONSEC:
                self.blink_count += 1
                print(f"   👁 Kedipan #{self.blink_count} (score={blink_score:.2f})")
                if self.blink_count >= N_BLINKS_REQ:
                    self.status = "PASS"
                    print("   ✅ LIVENESS PASS!")
            self.consec_above = 0


# ============================================================
# TRACKER (anti-kelip dari Lab 3) + liveness state
# ============================================================
def iou(a, b):
    xA, yA = max(a[0],b[0]), max(a[1],b[1])
    xB, yB = min(a[2],b[2]), min(a[3],b[3])
    inter  = max(0, xB-xA) * max(0, yB-yA)
    aA = (a[2]-a[0]) * (a[3]-a[1])
    aB = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (aA + aB - inter + 1e-6)


class FaceTrack:
    def __init__(self, box, name, sim):
        self.box      = box
        self.name     = name
        self.sim      = sim
        self.sim_hist = deque([sim], maxlen=SCORE_SMOOTH)
        self.miss     = 0
        self.liveness = LivenessState()

    def update(self, box, name, sim):
        self.box  = box
        self.miss = 0
        self.sim_hist.append(sim)
        self.sim  = float(np.mean(self.sim_hist))
        self.name = name


class FaceTracker:
    def __init__(self):
        self.tracks = []

    def update(self, detections):
        for t in self.tracks:
            t.miss += 1
        matched = set()
        for box, name, sim in detections:
            best_iou, best_i = IOU_THRESH, -1
            for i, t in enumerate(self.tracks):
                if i in matched:
                    continue
                v = iou(box, t.box)
                if v > best_iou:
                    best_iou, best_i = v, i
            if best_i >= 0:
                self.tracks[best_i].update(box, name, sim)
                matched.add(best_i)
            else:
                self.tracks.append(FaceTrack(box, name, sim))
        self.tracks = [t for t in self.tracks if t.miss < 8]

    def find_by_box(self, box, min_iou=0.2):
        best_t, best_v = None, min_iou
        for t in self.tracks:
            v = iou(box, t.box)
            if v > best_v:
                best_v, best_t = v, t
        return best_t

    def draw(self, frame):
        for t in self.tracks:
            alpha = max(0.25, 1.0 - t.miss * 0.12)
            x1, y1, x2, y2 = [int(v) for v in t.box]
            lv = t.liveness

            if lv.status == "PASS":
                disp = t.name if t.sim >= FR_THRESHOLD else "Unknown"
                color = COLOR_KNOWN if disp != "Unknown" else COLOR_UNKNOWN
                label = f"{disp} ({t.sim:.2f}) ✅"
            elif lv.status == "FAIL":
                color = COLOR_FAIL
                label = "SPOOF DETECTED ⛔"
            else:
                color = COLOR_PENDING
                rem   = max(0, LIVENESS_TIMEOUT - lv.elapsed)
                label = f"Kedip {lv.blink_count}/{N_BLINKS_REQ}x  [{rem:.0f}s]"

            ov = frame.copy()
            cv2.rectangle(ov, (x1,y1), (x2,y2), color, 2)
            cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            ly = max(th+14, y1)
            cv2.rectangle(frame, (x1, ly-th-10), (x1+tw+6, ly), color, -1)
            cv2.putText(frame, label, (x1+3, ly-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 2)
        return frame


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 58)
    print("  LAB 4: Face Recognition + Liveness Blink Detection")
    print("=" * 58)
    print(f"  Metode     : Blink Detection (MediaPipe Tasks API)")
    print(f"  Kedipan    : {N_BLINKS_REQ}x untuk PASS")
    print(f"  Timeout    : {LIVENESS_TIMEOUT:.0f} detik")
    print(f"  Blink thresh: {BLINK_THRESH} (blendshape score)")
    print(f"  FR thresh  : {FR_THRESHOLD}")
    print()

    app        = load_fr_model()
    landmarker = load_mp_model()
    db         = load_or_build_db(app)

    if not db:
        print("⚠ Database kosong! Isi known_faces/ lalu jalankan ulang.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam tidak ditemukan!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("\n🎥 Webcam aktif")
    print("   q=keluar | r=rebuild DB | l=reset liveness | +/-=threshold\n")

    import mediapipe as mp
    from mediapipe.tasks.python.vision import RunningMode

    tracker   = FaceTracker()
    frame_n   = 0
    fps_hist  = deque(maxlen=30)
    threshold = FR_THRESHOLD
    ts_ms     = 0   # timestamp untuk Tasks API (harus selalu naik)

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_n += 1
        h, w = frame.shape[:2]

        # ── STEP 1: InsightFace deteksi + embedding ──
        if frame_n % DETECT_EVERY == 0:
            faces = app.get(frame)
            dets  = []
            for face in faces:
                box       = [int(v) for v in face.bbox]
                name, sim = match_face(face.embedding, db, threshold)
                dets.append((box, name, sim))
            tracker.update(dets)

        # ── STEP 2: MediaPipe Tasks API — async via callback ──
        ts_ms += 33   # ~30fps timestamp (harus monoton naik)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        landmarker.detect_async(mp_image, ts_ms)

        # Ambil hasil dari callback (dari frame sebelumnya)
        for face_data in _mp_latest["faces"]:
            lms     = face_data["lms"]
            blink_l = face_data["blink_l"]
            blink_r = face_data["blink_r"]
            blink_score = (blink_l + blink_r) / 2.0

            # Perkiraan bbox dari landmarks untuk matching ke tracker
            xs     = [lm.x * w for lm in lms]
            ys     = [lm.y * h for lm in lms]
            mp_box = [min(xs), min(ys), max(xs), max(ys)]

            track = tracker.find_by_box(mp_box)
            if track:
                track.liveness.update(blink_score)

            # Visualisasi blink score bar (pojok kanan bawah)
            bx, by = w-130, h-90
            pct    = min(1.0, blink_score / 0.6)
            bc     = (0, 0, 220) if blink_score > BLINK_THRESH else (0, 200, 0)
            cv2.rectangle(frame, (bx, by), (bx+int(110*pct), by+16), bc, -1)
            cv2.rectangle(frame, (bx, by), (bx+110, by+16), (80,80,80), 1)
            cv2.putText(frame, f"BLINK:{blink_score:.2f}",
                        (bx, by-5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180,180,180), 1)

        # ── STEP 3: Gambar tracker ──
        frame = tracker.draw(frame)

        # ── HUD ──
        fps_hist.append(time.perf_counter() - t0)
        fps = 1.0 / (np.mean(fps_hist) + 1e-6)
        cv2.rectangle(frame, (0,0), (w,58), (15,15,15), -1)
        cv2.putText(frame, f"FPS:{fps:.1f}",
                    (10,22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
        cv2.putText(frame, f"Liveness: BLINK {N_BLINKS_REQ}x",
                    (10,46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200,165,0), 1)
        cv2.putText(frame, f"FR:{threshold:.2f} (+/-)",
                    (w-150,22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180,180,180), 1)
        cv2.putText(frame, "Orange=pending  Green=OK  DarkRed=spoof",
                    (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140,140,140), 1)

        cv2.imshow("Lab 4: Face Recognition + Liveness  [q|r|l|+/-]", frame)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord("q"):
            break
        elif key == ord("r"):
            print("\n🔄 Rebuild database...")
            db = build_database(app)
            tracker = FaceTracker()
        elif key == ord("l"):
            print("\n🔄 Reset liveness...")
            for t in tracker.tracks:
                t.liveness.reset()
        elif key in (ord("+"), ord("=")):
            threshold = min(0.9, round(threshold+0.05, 2))
            print(f"   FR threshold → {threshold:.2f}")
        elif key == ord("-"):
            threshold = max(0.1, round(threshold-0.05, 2))
            print(f"   FR threshold → {threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("Selesai.")


if __name__ == "__main__":
    main()
