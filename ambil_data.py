import random
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template_string, request

# Samakan dengan sumber kamera di web_kopi.py (atau ganti ke 0 untuk webcam laptop)
SOURCE = "http://154.20.77.190:8080/video"

# Kotak kecil di tengah agar pas membungkus 1 butir biji kopi (relatif 0.0 - 1.0)
DEFAULT_BOX_CX = 0.50
DEFAULT_BOX_CY = 0.50
DEFAULT_BOX_W = 0.14
DEFAULT_BOX_H = 0.16

TARGET_WIDTH = 800
JPEG_QUALITY = 85
VAL_RATIO = 0.20  # 20% val, 80% train

# Pengaturan ambil 10 foto sekaligus per sekali klik
BURST_COUNT = 10
BURST_DELAY = 0.15  # detik antar frame saat burst

BASE_DIR = Path(__file__).resolve().parent
RAW_BAGUS = BASE_DIR / "foto_mentah" / "bagus"
RAW_TDK_BAGUS = BASE_DIR / "foto_mentah" / "tidak_bagus"

for folder in [
    RAW_BAGUS,
    RAW_TDK_BAGUS,
    BASE_DIR / "data" / "images" / "train",
    BASE_DIR / "data" / "images" / "val",
    BASE_DIR / "data" / "labels" / "train",
    BASE_DIR / "data" / "labels" / "val",
]:
    folder.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
lock = threading.Lock()
latest_frame = None
latest_raw_frame = None
status_kamera = "Menghubungkan ke kamera..."


def buka_kamera(source):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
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


def loop_kamera():
    global latest_frame, latest_raw_frame, status_kamera
    cap = buka_kamera(SOURCE)
    gagal = 0

    while True:
        if cap is None:
            with lock:
                status_kamera = "Menghubungkan ke kamera..."
            time.sleep(1.0)
            cap = buka_kamera(SOURCE)
            continue

        cap.grab()
        ret, frame = cap.retrieve()
        if not ret or frame is None or frame.size == 0:
            ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0:
            gagal += 1
            if gagal >= 15:
                with lock:
                    status_kamera = "Kamera terputus, menyambung ulang..."
                cap.release()
                cap = None
                gagal = 0
                time.sleep(0.5)
            else:
                time.sleep(0.02)
            continue

        gagal = 0
        frame = resize_ringan(frame, TARGET_WIDTH)

        # Kotak panduan kecil di tengah layar (lebih kontras agar mudah dipaskan ke biji)
        preview = frame.copy()
        h, w = preview.shape[:2]
        x1 = int((DEFAULT_BOX_CX - DEFAULT_BOX_W / 2) * w)
        y1 = int((DEFAULT_BOX_CY - DEFAULT_BOX_H / 2) * h)
        x2 = int((DEFAULT_BOX_CX + DEFAULT_BOX_W / 2) * w)
        y2 = int((DEFAULT_BOX_CY + DEFAULT_BOX_H / 2) * h)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 2)

        ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with lock:
                latest_raw_frame = frame.copy()
                latest_frame = buf.tobytes()
                status_kamera = "Kamera aktif"


def hitung_jumlah_foto():
    bagus_files = (
        list(RAW_BAGUS.glob("*.jpg"))
        + list(RAW_BAGUS.glob("*.jpeg"))
        + list(RAW_BAGUS.glob("*.png"))
    )
    tdk_files = (
        list(RAW_TDK_BAGUS.glob("*.jpg"))
        + list(RAW_TDK_BAGUS.glob("*.jpeg"))
        + list(RAW_TDK_BAGUS.glob("*.png"))
    )
    return len(bagus_files), len(tdk_files)


def simpan_sampel_burst(kelas: str, jumlah: int = BURST_COUNT, jeda: float = BURST_DELAY):
    if kelas not in ("bagus", "tidak_bagus"):
        return False, "Kelas tidak valid."

    tersimpan = []
    class_id = 0 if kelas == "bagus" else 1

    for i in range(jumlah):
        with lock:
            if latest_raw_frame is None:
                if i == 0:
                    return False, "Frame kamera belum tersedia."
                break
            frame_simpan = latest_raw_frame.copy()
            n_bagus, n_tdk = hitung_jumlah_foto()
            nomor = (n_bagus + 1) if kelas == "bagus" else (n_tdk + 1)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            nama_dasar = f"{kelas}_{nomor:03d}_{stamp}"
            nama_jpg = f"{nama_dasar}.jpg"
            nama_txt = f"{nama_dasar}.txt"

            raw_target = (RAW_BAGUS if kelas == "bagus" else RAW_TDK_BAGUS) / nama_jpg
            cv2.imwrite(str(raw_target), frame_simpan, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            split = "val" if random.random() < VAL_RATIO else "train"
            img_target = BASE_DIR / "data" / "images" / split / nama_jpg
            lbl_target = BASE_DIR / "data" / "labels" / split / nama_txt

            cv2.imwrite(str(img_target), frame_simpan, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            lbl_target.write_text(
                f"{class_id} {DEFAULT_BOX_CX:.6f} {DEFAULT_BOX_CY:.6f} {DEFAULT_BOX_W:.6f} {DEFAULT_BOX_H:.6f}\n",
                encoding="utf-8",
            )
            tersimpan.append(nama_jpg)

        if i < jumlah - 1 and jeda > 0:
            time.sleep(jeda)

    if not tersimpan:
        return False, "Tidak ada foto yang berhasil disimpan."

    n_bagus_baru, n_tdk_baru = hitung_jumlah_foto()
    return True, {
        "pesan": f"Tersimpan {len(tersimpan)} foto '{kelas}' (terakhir: {tersimpan[-1]})",
        "jumlah_tersimpan": len(tersimpan),
        "bagus": n_bagus_baru,
        "tidak_bagus": n_tdk_baru,
        "total": n_bagus_baru + n_tdk_baru,
    }


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Input Dataset Biji Kopi</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
    body { background: #0f172a; color: #f8fafc; min-height: 100vh; padding: 24px; }
    .container { max-width: 1100px; margin: 0 auto; }
    .top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; flex-wrap: wrap; gap: 10px; }
    .title { font-size: 1.45rem; font-weight: 700; }
    .pill { background: #1e293b; border: 1px solid #334155; padding: 7px 14px; border-radius: 999px; font-size: 0.9rem; }
    .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; }
    @media (max-width: 850px) { .grid { grid-template-columns: 1fr; } }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 16px; padding: 16px; }
    .stream img { width: 100%; border-radius: 12px; display: block; background: #020617; min-height: 280px; }
    .btn-group { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; }
    button { border: none; border-radius: 12px; padding: 14px 16px; font-size: 1rem; font-weight: 700; cursor: pointer; transition: transform 0.08s ease, opacity 0.15s ease; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    button:active { transform: scale(0.98); }
    .btn-bagus { background: #22c55e; color: #052e16; }
    .btn-tdk { background: #ef4444; color: #450a0a; }
    .stat-box { background: #0f172a; border: 1px solid #334155; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    .stat-label { color: #94a3b8; font-size: 0.85rem; }
    .stat-val { font-size: 1.7rem; font-weight: 700; margin-top: 2px; }
    .good { color: #4ade80; }
    .bad { color: #f87171; }
    .msg { margin-top: 12px; padding: 12px; border-radius: 10px; background: #0f172a; border: 1px solid #334155; font-size: 0.9rem; color: #cbd5e1; min-height: 44px; }
    .hint { margin-top: 10px; font-size: 0.82rem; color: #94a3b8; line-height: 1.45; }
  </style>
</head>
<body>
  <div class="container">
    <div class="top">
      <div class="title">Perekam Dataset Manual Biji Kopi (Burst 10x)</div>
      <div id="camStatus" class="pill">Menghubungkan...</div>
    </div>

    <div class="grid">
      <div class="card stream">
        <img src="/video_feed" alt="Kamera Input Dataset" />
        <div class="btn-group">
          <button id="btnBagus" class="btn-bagus" onclick="simpan('bagus')">+ Simpan BAGUS (10x)</button>
          <button id="btnTdk" class="btn-tdk" onclick="simpan('tidak_bagus')">+ Simpan TIDAK BAGUS (10x)</button>
        </div>
        <div id="msgBox" class="msg">Posisikan 1 biji kopi di kotak kuning tengah, lalu klik tombol (otomatis mengambil 10 foto beruntun).</div>
        <div class="hint">
          Sekali klik akan mengambil <b>10 foto</b> beruntun (<code>BURST_COUNT = 10</code>, jeda <code>0.15s</code>). Coba geser/putar sedikit biji selama proses ~1,5 detik agar 10 foto punya variasi.
        </div>
      </div>

      <div class="card">
        <div class="stat-box">
          <div class="stat-label">Total Foto Mentah</div>
          <div id="totalVal" class="stat-val">0</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Kelas Bagus (id: 0)</div>
          <div id="bagusVal" class="stat-val good">0</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Kelas Tidak Bagus (id: 1)</div>
          <div id="tdkVal" class="stat-val bad">0</div>
        </div>
      </div>
    </div>
  </div>

  <script>
    async function muatInfo() {
      try {
        const res = await fetch("/info");
        const d = await res.json();
        document.getElementById("camStatus").textContent = d.status_kamera;
        document.getElementById("totalVal").textContent = d.total;
        document.getElementById("bagusVal").textContent = d.bagus;
        document.getElementById("tdkVal").textContent = d.tidak_bagus;
      } catch (e) {}
    }

    async function simpan(kelas) {
      const msgBox = document.getElementById("msgBox");
      const btnBagus = document.getElementById("btnBagus");
      const btnTdk = document.getElementById("btnTdk");
      btnBagus.disabled = true;
      btnTdk.disabled = true;
      msgBox.textContent = `Sedang mengambil 10 foto '${kelas}'...`;

      try {
        const res = await fetch("/simpan", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kelas })
        });
        const d = await res.json();
        if (!d.ok) {
          msgBox.textContent = d.pesan;
          return;
        }
        msgBox.textContent = d.data.pesan;
        document.getElementById("totalVal").textContent = d.data.total;
        document.getElementById("bagusVal").textContent = d.data.bagus;
        document.getElementById("tdkVal").textContent = d.data.tidak_bagus;
      } catch (e) {
        msgBox.textContent = "Gagal menyimpan data.";
      } finally {
        btnBagus.disabled = false;
        btnTdk.disabled = false;
      }
    }

    setInterval(muatInfo, 1500);
    muatInfo();
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/info")
def info():
    b, t = hitung_jumlah_foto()
    with lock:
        st = status_kamera
    return jsonify({"status_kamera": st, "bagus": b, "tidak_bagus": t, "total": b + t})


@app.route("/simpan", methods=["POST"])
def simpan():
    data = request.get_json(silent=True) or {}
    kelas = data.get("kelas", "")
    ok, hasil = simpan_sampel_burst(kelas)
    if not ok:
        return jsonify({"ok": False, "pesan": hasil}), 400
    return jsonify({"ok": True, "data": hasil})


def gen_frames():
    while True:
        with lock:
            buf = latest_frame
        if buf is None:
            time.sleep(0.1)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf + b"\r\n"
        time.sleep(0.04)


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    t = threading.Thread(target=loop_kamera, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)