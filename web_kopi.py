import ipaddress
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
from flask import Flask, Response, jsonify, render_template_string
from ultralytics import YOLO

# Jika ingin mengunci ke folder tertentu, isi path-nya.
# Jika dikosongkan (""), otomatis mencari best.pt terbaru di runs/detect.
MANUAL_MODEL_PATH = r"runs\detect\train-4\weights\best.pt"

SOURCE = "http://154.20.77.190:8080/video"

# Pengaturan untuk uji deteksi 1 per 1 lebih akurat & fokus ke biji
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.25
MAX_DET = 300
MAX_BOX_AREA_RATIO = 0.35
TARGET_WIDTH = 800
IMG_SIZE = 640
JPEG_QUALITY = 80
STATS_INTERVAL_MS = 600


def cari_model_terbaru() -> str:
    if MANUAL_MODEL_PATH and Path(MANUAL_MODEL_PATH).exists():
        return MANUAL_MODEL_PATH

    detect_dir = Path("runs") / "detect"
    if detect_dir.exists():
        kandidat = []
        for best_file in detect_dir.glob("*/weights/best.pt"):
            kandidat.append((best_file.stat().st_mtime, str(best_file)))
        if kandidat:
            kandidat.sort(reverse=True)
            return kandidat[0][1]

    return r"runs\detect\train\weights\best.pt"


MODEL_PATH = cari_model_terbaru()
print(f"[INFO] Memakai model: {MODEL_PATH}")

app = Flask(__name__)
model = YOLO(MODEL_PATH)
print(f"[INFO] Kelas di model: {model.names}")

lock = threading.Lock()
latest_frame = None
latest_stats = {
    "total": 0,
    "bagus": 0,
    "tidak_bagus": 0,
    "persen_bagus": 0.0,
    "persen_tidak_bagus": 0.0,
    "status": "Menunggu kamera...",
    "peringatan_jaringan": "",
    "ada_kopi": False,
}


def cek_ip_sumber(source: str) -> str:
    try:
        parsed = urlparse(source)
        host = parsed.hostname
        if not host or host == "localhost":
            return ""
        ip_obj = ipaddress.ip_address(host)
        if not ip_obj.is_private:
            return (
                f"IP {host} bukan IP privat/lokal (kemungkinan IP 4G/seluler). "
                "Hubungkan HP & laptop ke Wi-Fi/hotspot yang sama lalu pakai IP lokal (192.168.x.x / 10.x.x.x)."
            )
    except ValueError:
        pass
    return ""


def klasifikasi_label(raw_label: str) -> str:
    label = raw_label.strip().lower().replace("-", "_")
    if label in ("bagus", "bijibagus", "biji_bagus", "good", "sehat"):
        return "bagus"
    if label in (
        "tidak_bagus",
        "tidak bagus",
        "bijirusak",
        "biji_rusak",
        "rusak",
        "cacat",
        "defect",
        "bad",
    ):
        return "tidak_bagus"
    return "lainnya"


def gambar_penanda_biji(annotated, x1, y1, x2, y2, color):
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

    overlay = annotated.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    cv2.circle(annotated, (cx, cy), 4, color, -1)


def proses_deteksi_biji(frame, result, peringatan=""):
    annotated = frame.copy()
    h, w = frame.shape[:2]
    frame_area = max(h * w, 1)
    names = result.names

    bagus = 0
    tidak_bagus = 0
    item_ke = 0

    if result.boxes is not None and len(result.boxes) > 0:
        xyxy_list = result.boxes.xyxy.tolist()
        cls_list = result.boxes.cls.tolist()
        conf_list = result.boxes.conf.tolist()

        for box, cls_id, conf_val in zip(xyxy_list, cls_list, conf_list):
            x1, y1, x2, y2 = map(int, box)
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            box_area = (x2 - x1) * (y2 - y1)
            if (box_area / frame_area) > MAX_BOX_AREA_RATIO:
                continue

            raw_name = names.get(int(cls_id), str(int(cls_id)))
            kategori = klasifikasi_label(raw_name)

            if kategori == "bagus":
                bagus += 1
                color = (94, 197, 34)  # hijau (#22c55e dalam BGR)
                teks_kelas = "bagus"
            elif kategori == "tidak_bagus":
                tidak_bagus += 1
                color = (68, 68, 239)  # merah (#ef4444 dalam BGR)
                teks_kelas = "tidak_bagus"
            else:
                color = (11, 158, 245)  # oranye (#f59e0b dalam BGR)
                teks_kelas = raw_name

            item_ke += 1
            gambar_penanda_biji(annotated, x1, y1, x2, y2, color)

            label_teks = f"#{item_ke} {teks_kelas} {conf_val:.2f}"
            (tw, th), _ = cv2.getTextSize(label_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            top_y = max(y1 - 6, th + 6)
            cv2.rectangle(
                annotated,
                (x1, top_y - th - 4),
                (x1 + tw + 6, top_y + 2),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label_teks,
                (x1 + 3, top_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

    total = bagus + tidak_bagus
    persen_bagus = round((bagus / total * 100), 1) if total > 0 else 0.0
    persen_tidak_bagus = round((tidak_bagus / total * 100), 1) if total > 0 else 0.0

    if total == 0:
        status = "Tidak ada biji kopi terdeteksi"
        ada_kopi = False
    else:
        status = f"Terdeteksi {total} biji kopi"
        ada_kopi = True

    stats = {
        "total": total,
        "bagus": bagus,
        "tidak_bagus": tidak_bagus,
        "persen_bagus": persen_bagus,
        "persen_tidak_bagus": persen_tidak_bagus,
        "status": status,
        "peringatan_jaringan": peringatan,
        "ada_kopi": ada_kopi,
    }
    return annotated, stats


def buka_kamera(source):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def resize_ringan(frame, target_width=TARGET_WIDTH):
    h, w = frame.shape[:2]
    if w > target_width:
        new_h = int(h * (target_width / w))
        return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
    return frame


def loop_deteksi():
    global latest_frame, latest_stats
    peringatan = cek_ip_sumber(SOURCE)
    cap = buka_kamera(SOURCE)
    gagal_baca = 0

    while True:
        if cap is None:
            with lock:
                latest_stats["status"] = "Menghubungkan ke kamera..."
                latest_stats["peringatan_jaringan"] = peringatan
                latest_stats["ada_kopi"] = False
            time.sleep(1.0)
            cap = buka_kamera(SOURCE)
            continue

        cap.grab()
        ret, frame = cap.retrieve()
        if not ret or frame is None or frame.size == 0 or len(frame.shape) < 2:
            ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0 or len(frame.shape) < 2:
            gagal_baca += 1
            if gagal_baca >= 15:
                with lock:
                    latest_stats["status"] = "Stream terputus, mencoba sambung ulang..."
                    latest_stats["peringatan_jaringan"] = peringatan
                    latest_stats["ada_kopi"] = False
                cap.release()
                cap = None
                gagal_baca = 0
                time.sleep(0.5)
            else:
                time.sleep(0.02)
            continue

        gagal_baca = 0
        frame = resize_ringan(frame, TARGET_WIDTH)

        results = model(
            frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            max_det=MAX_DET,
            verbose=False,
        )
        annotated, stats = proses_deteksi_biji(
            frame, results[0], peringatan=peringatan
        )

        ok, buffer = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if ok:
            with lock:
                latest_frame = buffer.tobytes()
                latest_stats = stats


HTML_PAGE = """
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Monitoring Deteksi Biji Kopi</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: #0f172a; color: #f8fafc; min-height: 100vh; padding: 24px; }
    .container { max-width: 1140px; margin: 0 auto; }
    .header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
    .title { font-size: 1.5rem; font-weight: 700; }
    .badge { padding: 8px 14px; border-radius: 999px; font-size: 0.9rem; font-weight: 600; background: #1e293b; border: 1px solid #334155; }
    .badge.warn { background: #451a03; border-color: #d97706; color: #fde68a; }
    .badge.ok { background: #052e16; border-color: #16a34a; color: #bbf7d0; }
    .net-alert { margin-bottom: 16px; padding: 12px 16px; border-radius: 12px; background: #450a0a; border: 1px solid #dc2626; color: #fecaca; font-size: 0.92rem; display: none; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 16px; padding: 16px; box-shadow: 0 10px 25px rgba(0,0,0,0.25); }
    .stream-box img { width: 100%; border-radius: 12px; display: block; background: #020617; min-height: 280px; object-fit: cover; }
    .empty-alert { margin-top: 12px; padding: 12px 14px; border-radius: 10px; background: #451a03; border: 1px solid #b45309; color: #fde68a; font-size: 0.92rem; display: none; }
    .stat-list { display: flex; flex-direction: column; gap: 14px; }
    .stat-item { background: #0f172a; border: 1px solid #334155; border-radius: 12px; padding: 14px; }
    .stat-label { font-size: 0.85rem; color: #94a3b8; margin-bottom: 4px; }
    .stat-value { font-size: 1.6rem; font-weight: 700; }
    .good { color: #4ade80; }
    .bad { color: #f87171; }
    .sub { font-size: 0.9rem; color: #cbd5e1; margin-top: 2px; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="title">Deteksi Kualitas Biji Kopi (Live Stream)</div>
      <div id="statusBadge" class="badge">Menghubungkan...</div>
    </div>

    <div id="netAlert" class="net-alert"></div>

    <div class="grid">
      <div class="card stream-box">
        <img src="/video_feed" alt="Stream Kamera Biji Kopi" />
        <div id="emptyAlert" class="empty-alert">
          Tidak ada biji kopi yang terdeteksi pada kamera saat ini. Arahkan kamera ke biji kopi.
        </div>
      </div>

      <div class="card stat-list">
        <div class="stat-item">
          <div class="stat-label">Total Biji Kopi Terdeteksi</div>
          <div id="totalVal" class="stat-value">0</div>
        </div>

        <div class="stat-item">
          <div class="stat-label">Biji Kopi Bagus</div>
          <div id="bagusVal" class="stat-value good">0</div>
          <div id="persenBagus" class="sub">0.0%</div>
        </div>

        <div class="stat-item">
          <div class="stat-label">Biji Kopi Tidak Bagus</div>
          <div id="tdkBagusVal" class="stat-value bad">0</div>
          <div id="persenTdkBagus" class="sub">0.0%</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const INTERVAL_MS = __STATS_INTERVAL_MS__;

    async function refreshStats() {
      try {
        const res = await fetch("/stats");
        const data = await res.json();

        document.getElementById("totalVal").textContent = data.total;
        document.getElementById("bagusVal").textContent = data.bagus;
        document.getElementById("persenBagus").textContent = data.persen_bagus.toFixed(1) + "%";
        document.getElementById("tdkBagusVal").textContent = data.tidak_bagus;
        document.getElementById("persenTdkBagus").textContent = data.persen_tidak_bagus.toFixed(1) + "%";

        const badge = document.getElementById("statusBadge");
        const alertBox = document.getElementById("emptyAlert");
        const netAlert = document.getElementById("netAlert");

        badge.textContent = data.status;

        if (data.peringatan_jaringan) {
          netAlert.style.display = "block";
          netAlert.textContent = data.peringatan_jaringan;
        } else {
          netAlert.style.display = "none";
        }

        if (data.ada_kopi) {
          badge.className = "badge ok";
          alertBox.style.display = "none";
        } else {
          badge.className = "badge warn";
          alertBox.style.display = "block";
        }
      } catch (e) {
        console.error(e);
      }
    }

    setInterval(refreshStats, INTERVAL_MS);
    refreshStats();
  </script>
</body>
</html>
""".replace("__STATS_INTERVAL_MS__", str(STATS_INTERVAL_MS))


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/stats")
def stats():
    with lock:
        return jsonify(latest_stats)


def gen_frames():
    while True:
        with lock:
            frame_bytes = latest_frame
        if frame_bytes is None:
            time.sleep(0.1)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(0.04)


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    worker = threading.Thread(target=loop_deteksi, daemon=True)
    worker.start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)