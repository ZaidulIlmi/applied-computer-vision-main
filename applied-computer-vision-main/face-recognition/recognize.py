"""
============================================================
LAB 3: Membangun Sistem Face Recognition Lokal
Menggunakan InsightFace (ArcFace + RetinaFace)
versi ANTI-KELIP untuk CPU (AMD/Intel tanpa GPU)
============================================================

PERBAIKAN vs versi sebelumnya:
  - Tracking antar frame (IoU) → box tidak hilang tiba-tiba
  - Score smoothing (rolling average) → label tidak flip-flop
  - det_size lebih besar (480x480) → deteksi lebih stabil
  - Skip frame cerdas: DETECT_EVERY = 2 (bukan 3)
  - Tombol +/- untuk ubah threshold real-time di webcam

STRUKTUR FOLDER:
    known_faces/
        NamaOrang1/ → foto1.jpg, foto2.jpg, ...
        NamaOrang2/ → foto1.jpg, ...
    test_images/   → untuk evaluasi threshold

CARA MENJALANKAN:
    pip install insightface onnxruntime opencv-python numpy matplotlib
    python lab3_face_recognition.py
============================================================
"""

import cv2
import numpy as np
import pickle
import os
import sys
import time
from pathlib import Path
from collections import defaultdict, deque
import matplotlib.pyplot as plt

# ============================================================
# KONFIGURASI
# ============================================================
KNOWN_FACES_DIR  = Path("known_faces")
TEST_IMAGES_DIR  = Path("test_images")
DB_PATH          = "face_db.pkl"
THRESHOLD        = 0.45

MODEL_NAME       = "buffalo_s"   # buffalo_s: cepat di CPU | buffalo_l: lebih akurat

# --- Kunci anti-kelip ---
DET_SIZE         = (480, 480)    # lebih besar dari 320 → deteksi lebih stabil
DETECT_EVERY     = 2             # deteksi tiap N frame
WEBCAM_WIDTH     = 640
WEBCAM_HEIGHT    = 480
SCORE_SMOOTH     = 5             # rolling average similarity N frame terakhir
IOU_TRACK_THRESH = 0.35          # IoU minimum agar dianggap wajah yang sama

COLOR_KNOWN   = (0, 200, 0)
COLOR_UNKNOWN = (0, 0, 220)


# ============================================================
# LOAD MODEL
# ============================================================
def load_model():
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=DET_SIZE)
        print(f"✅ Model '{MODEL_NAME}' siap | det_size={DET_SIZE}")
        return app
    except ImportError:
        print("❌ InsightFace belum terinstall!")
        print("   pip install insightface onnxruntime opencv-python")
        sys.exit(1)


# ============================================================
# BUILD DATABASE
# ============================================================
def build_database(app) -> dict:
    if not KNOWN_FACES_DIR.exists():
        KNOWN_FACES_DIR.mkdir()
        print(f"Folder '{KNOWN_FACES_DIR}' dibuat. Isi dengan subfolder per orang.")
        return {}

    db = {}
    print(f"\n{'='*50}")
    print(f"Membangun database dari: {KNOWN_FACES_DIR.resolve()}")
    print(f"{'='*50}")

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        person_name = person_dir.name
        embeddings  = []
        img_files   = (list(person_dir.glob("*.jpg")) +
                       list(person_dir.glob("*.jpeg")) +
                       list(person_dir.glob("*.png")))

        print(f"\n📁 {person_name} ({len(img_files)} foto)")

        for img_path in sorted(img_files):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"   ⚠ Tidak dapat membaca: {img_path.name}")
                continue
            faces = app.get(img)
            if not faces:
                print(f"   ⚠ Tidak ada wajah: {img_path.name}")
                continue
            face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
            embeddings.append(face.embedding)
            print(f"   ✓ {img_path.name} (det_score={getattr(face,'det_score',0):.2f})")

        if not embeddings:
            print(f"   ✗ SKIP: Tidak ada wajah valid.")
            continue

        mean_emb = np.stack(embeddings).mean(axis=0)
        norm_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
        db[person_name] = norm_emb
        print(f"   → Terdaftar ({len(embeddings)} foto, dim={norm_emb.shape[0]})")

    if db:
        with open(DB_PATH, "wb") as f:
            pickle.dump(db, f)
        print(f"\n✅ Database disimpan: {DB_PATH} ({len(db)} identitas)")
    else:
        print("\n⚠ Database kosong.")

    return db


# ============================================================
# MATCHING
# ============================================================
def match_face(embedding: np.ndarray, db: dict, threshold: float = THRESHOLD):
    if not db:
        return "Unknown", -1.0
    query_norm = embedding / (np.linalg.norm(embedding) + 1e-8)
    best_name, best_sim = "Unknown", -1.0
    for name, ref_emb in db.items():
        sim = float(np.dot(query_norm, ref_emb))
        if sim > best_sim:
            best_sim, best_name = sim, name
    if best_sim < threshold:
        return "Unknown", best_sim
    return best_name, best_sim


# ============================================================
# FACE TRACKER — inti anti-kelip
# ============================================================
def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


class FaceTracker:
    """
    Tracker berbasis IoU dengan rolling average similarity.

    Cara kerja:
      - Setiap deteksi baru dicocokkan dengan track yang ada via IoU
      - Jika cocok → update track, tambah ke history similarity
      - History similarity di-average → label lebih stabil (tidak flip-flop)
      - Track yang lama tidak terdeteksi akan fade out lalu dihapus
    """
    def __init__(self, smooth_n=SCORE_SMOOTH):
        self.tracks   = []
        self.smooth_n = smooth_n
        self.max_miss = 8   # frame tanpa match sebelum track dihapus

    def update(self, detections):
        """detections: list of ([x1,y1,x2,y2], name, sim)"""
        for t in self.tracks:
            t["miss"] += 1

        matched = set()
        for det_box, det_name, det_sim in detections:
            best_iou, best_i = IOU_TRACK_THRESH, -1
            for i, t in enumerate(self.tracks):
                if i in matched:
                    continue
                iou = compute_iou(det_box, t["box"])
                if iou > best_iou:
                    best_iou, best_i = iou, i

            if best_i >= 0:
                t = self.tracks[best_i]
                t["box"]  = det_box
                t["miss"] = 0
                t["hist"].append(det_sim)
                smooth = float(np.mean(t["hist"]))
                t["sim"]   = smooth
                t["name"]  = det_name if smooth >= THRESHOLD else "Unknown"
                t["color"] = COLOR_KNOWN if t["name"] != "Unknown" else COLOR_UNKNOWN
                matched.add(best_i)
            else:
                self.tracks.append({
                    "box":   det_box,
                    "name":  det_name,
                    "sim":   det_sim,
                    "hist":  deque([det_sim], maxlen=self.smooth_n),
                    "miss":  0,
                    "color": COLOR_KNOWN if det_name != "Unknown" else COLOR_UNKNOWN,
                })

        self.tracks = [t for t in self.tracks if t["miss"] < self.max_miss]

    def draw(self, frame):
        for t in self.tracks:
            # Makin lama miss, makin transparan
            alpha = max(0.25, 1.0 - t["miss"] * 0.12)
            x1, y1, x2, y2 = [int(v) for v in t["box"]]
            color = t["color"]
            label = f"{t['name']} ({t['sim']:.2f})"

            ov = frame.copy()
            cv2.rectangle(ov, (x1, y1), (x2, y2), color, 2)
            cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th+14, y1)
            cv2.rectangle(frame, (x1, ly-th-10), (x1+tw+6, ly), color, -1)
            cv2.putText(frame, label, (x1+3, ly-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        return frame


# ============================================================
# LIVE WEBCAM — anti-kelip edition
# ============================================================
def live_recognition(app, db: dict, threshold: float = THRESHOLD):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam tidak ditemukan!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WEBCAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print(f"\n🎥 Webcam aktif | {WEBCAM_WIDTH}x{WEBCAM_HEIGHT}")
    print(f"   Kontrol: q=keluar | r=rebuild DB | +=naik threshold | -=turun threshold\n")

    tracker   = FaceTracker(smooth_n=SCORE_SMOOTH)
    frame_n   = 0
    fps_hist  = deque(maxlen=30)

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_n += 1

        # ── Deteksi tiap DETECT_EVERY frame ──
        if frame_n % DETECT_EVERY == 0:
            faces = app.get(frame)
            dets  = []
            for face in faces:
                box  = [int(v) for v in face.bbox]
                name, sim = match_face(face.embedding, db, threshold)
                dets.append((box, name, sim))
            tracker.update(dets)

        # ── Gambar dari tracker (tidak kelip) ──
        frame = tracker.draw(frame)

        # ── FPS & HUD ──
        fps_hist.append(time.perf_counter() - t0)
        fps = 1.0 / (np.mean(fps_hist) + 1e-6)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 58), (15, 15, 15), -1)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
        cv2.putText(frame, f"Threshold: {threshold:.2f}  ( +/- ubah )",
                    (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)
        cv2.putText(frame, f"Tracks: {len(tracker.tracks)}",
                    (w-130, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180,180,180), 1)

        cv2.imshow("Lab 3: Face Recognition  [q | r | +/-]", frame)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord("q"):
            break
        elif key == ord("r"):
            print("\n🔄 Rebuild database...")
            db = build_database(app)
            tracker = FaceTracker()
        elif key in (ord("+"), ord("=")):
            threshold = min(0.9, round(threshold + 0.05, 2))
            print(f"   Threshold → {threshold:.2f}")
        elif key == ord("-"):
            threshold = max(0.1, round(threshold - 0.05, 2))
            print(f"   Threshold → {threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam ditutup.")


# ============================================================
# RECOGNIZE SINGLE IMAGE
# ============================================================
def recognize_image(app, img_path: str, db: dict, threshold: float = THRESHOLD):
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Tidak dapat membaca: {img_path}")
        return None, []

    faces, results = app.get(img), []
    for face in faces:
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        name, sim = match_face(face.embedding, db, threshold)
        is_known  = (name != "Unknown")
        color     = COLOR_KNOWN if is_known else COLOR_UNKNOWN
        label     = f"{name} ({sim:.2f})"
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x1, y1-th-10), (x1+tw+4, y1), color, -1)
        cv2.putText(img, label, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        results.append({"name": name, "similarity": round(sim,4),
                        "recognized": is_known, "bbox": [x1,y1,x2,y2]})
    return img, results


# ============================================================
# EVALUASI THRESHOLD
# ============================================================
def evaluate_threshold(app, db: dict, test_dir: Path = TEST_IMAGES_DIR):
    if not test_dir.exists():
        print(f"⚠ Folder '{test_dir}' tidak ditemukan.")
        return
    img_files = (list(test_dir.glob("*.jpg")) +
                 list(test_dir.glob("*.jpeg")) +
                 list(test_dir.glob("*.png")))
    if not img_files:
        print("⚠ Tidak ada gambar di test_images/")
        return

    genuine_scores, impostor_scores = [], []
    print(f"\nEvaluasi {len(img_files)} gambar ...")

    for img_path in img_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        stem    = img_path.stem
        gt_name = stem.split("_")[0] if "_" in stem else None
        for face in app.get(img):
            name, sim = match_face(face.embedding, db, threshold=0.0)
            if gt_name and gt_name in db:
                (genuine_scores if name == gt_name else impostor_scores).append(sim)
            else:
                impostor_scores.append(sim)

    if not genuine_scores and not impostor_scores:
        print("Tidak ada data.")
        return

    thresholds = np.linspace(0.2, 0.8, 61)
    tar_list = [np.mean(np.array(genuine_scores)  >= t) if genuine_scores  else 0 for t in thresholds]
    far_list = [np.mean(np.array(impostor_scores) >= t) if impostor_scores else 0 for t in thresholds]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if genuine_scores:
        axes[0].hist(genuine_scores,  bins=20, alpha=0.7, color="green", label="Genuine")
    if impostor_scores:
        axes[0].hist(impostor_scores, bins=20, alpha=0.7, color="red",   label="Impostor")
    axes[0].axvline(THRESHOLD, color="navy", linestyle="--", label=f"τ={THRESHOLD}")
    axes[0].set_title("Distribusi Cosine Similarity")
    axes[0].set_xlabel("Cosine Similarity"); axes[0].set_ylabel("Frekuensi")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(far_list, tar_list, "b-o", markersize=3)
    axes[1].set_title("ROC Curve"); axes[1].set_xlabel("FAR"); axes[1].set_ylabel("TAR")
    axes[1].grid(True)

    axes[2].plot(thresholds, tar_list, "g-", label="TAR")
    axes[2].plot(thresholds, far_list, "r-", label="FAR")
    axes[2].axvline(THRESHOLD, color="navy", linestyle="--", label=f"τ={THRESHOLD}")
    axes[2].set_title("TAR & FAR vs Threshold")
    axes[2].set_xlabel("Threshold τ"); axes[2].set_ylabel("Rate")
    axes[2].legend(); axes[2].grid(True)

    plt.suptitle("Lab 3: Evaluasi Threshold", fontsize=12)
    plt.tight_layout()
    plt.savefig("lab3_threshold_evaluation.png", dpi=150)
    plt.show()

    print(f"\n{'Threshold':>10} | {'TAR':>6} | {'FAR':>6}")
    print("-" * 28)
    for tau in [0.30, 0.40, 0.45, 0.50, 0.60]:
        idx = np.argmin(np.abs(thresholds - tau))
        print(f"  τ={tau:.2f}    | {tar_list[idx]:.4f} | {far_list[idx]:.4f}")

    if genuine_scores:
        print(f"\n  Genuine  n={len(genuine_scores):3d} | mean={np.mean(genuine_scores):.4f} | std={np.std(genuine_scores):.4f}")
    if impostor_scores:
        print(f"  Impostor n={len(impostor_scores):3d} | mean={np.mean(impostor_scores):.4f} | std={np.std(impostor_scores):.4f}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 55)
    print("  LAB 3: Face Recognition — Anti-Kelip CPU Edition")
    print("=" * 55)
    print(f"  Model     : {MODEL_NAME}")
    print(f"  Det size  : {DET_SIZE}  (naik dari 320 → lebih stabil)")
    print(f"  Smoothing : {SCORE_SMOOTH} frame rolling average")
    print(f"  Threshold : {THRESHOLD}")

    app = load_model()

    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
        print(f"\n✅ Database: {len(db)} identitas → {list(db.keys())}")
    else:
        print("\n⚠ Database belum ada. Pilih menu 1 dulu.")
        db = {}

    while True:
        print("\n" + "─"*40)
        print("MENU:")
        print("  1 - Build/Rebuild database")
        print("  2 - Test gambar tunggal")
        print("  3 - Live webcam (anti-kelip)")
        print("  4 - Evaluasi threshold (ROC)")
        print("  5 - Keluar")
        print("─"*40)
        choice = input("Pilih [1-5]: ").strip()

        if choice == "1":
            db = build_database(app)
        elif choice == "2":
            img_path  = input("Path gambar: ").strip()
            tau_input = input(f"Threshold [default={THRESHOLD}]: ").strip()
            tau = float(tau_input) if tau_input else THRESHOLD
            result_img, results = recognize_image(app, img_path, db, tau)
            if result_img is not None:
                print(f"\nHasil ({len(results)} wajah):")
                for i, r in enumerate(results, 1):
                    status = "✓ DIKENALI" if r["recognized"] else "✗ UNKNOWN"
                    print(f"  [{i}] {status} → {r['name']} (sim={r['similarity']:.4f})")
                cv2.imwrite("lab3_result.jpg", result_img)
                plt.figure(figsize=(8,6))
                plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
                plt.axis("off"); plt.title(f"Face Recognition (τ={tau})")
                plt.tight_layout(); plt.savefig("lab3_single_result.png", dpi=150)
                plt.show()
        elif choice == "3":
            tau_input = input(f"Threshold [default={THRESHOLD}]: ").strip()
            tau = float(tau_input) if tau_input else THRESHOLD
            live_recognition(app, db, tau)
        elif choice == "4":
            evaluate_threshold(app, db)
        elif choice == "5":
            print("\n👋 Keluar.")
            break
        else:
            print("Pilihan tidak valid.")


if __name__ == "__main__":
    main()
