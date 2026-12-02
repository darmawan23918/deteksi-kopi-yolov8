# ==========================================
# 1. IMPORT LIBRARY
# ==========================================

import time
import cv2
from ultralytics import YOLO


# ==========================================
# 2. KONFIGURASI MODEL DAN KAMERA
# ==========================================

# Lokasi model YOLO hasil training terbaru
MODEL_PATH = r"runs\detect\train-3\weights\best.pt"

# Alamat IP Webcam dari HP
SOURCE = "http://154.20.77.190:8080/video"

# Batas minimum confidence deteksi (dinaikkan agar latar kosong tidak memicu kotak palsu)
CONF_THRESHOLD = 0.40

# Batas lebar frame untuk menjaga performa deteksi real-time di CPU
TARGET_WIDTH = 800


# ==========================================
# 3. FUNGSI MEMBUKA KAMERA
# ==========================================

def open_camera(source):
    # Membuka koneksi kamera IP Webcam
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Memeriksa apakah kamera berhasil dibuka
    if not cap.isOpened():
        cap.release()
        return None

    return cap


def resize_frame(frame, target_width=TARGET_WIDTH):
    h, w = frame.shape[:2]
    if w > target_width:
        new_h = int(h * (target_width / w))
        return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
    return frame


# ==========================================
# 4. FUNGSI MENGHITUNG BIJI KOPI
# ==========================================

def hitung_biji_kopi(result):

    # Mengambil nama kelas dari model YOLO
    names = result.names

    jumlah_bagus = 0
    jumlah_tidak_bagus = 0

    # Memeriksa hasil deteksi objek
    if result.boxes is not None and result.boxes.cls is not None:

        for cls_id in result.boxes.cls.tolist():

            # Mengambil nama kelas objek
            label = names.get(int(cls_id), "").strip().lower()

            # Menghitung biji kopi berkualitas
            if label in ("bagus", "bijibagus", "biji_bagus"):
                jumlah_bagus += 1

            # Menghitung biji kopi cacat
            elif label in ("tidak_bagus", "tidak bagus",
                           "bijirusak", "biji_rusak", "rusak"):
                jumlah_tidak_bagus += 1

    # Menghitung total biji kopi
    total = jumlah_bagus + jumlah_tidak_bagus

    # Menghitung persentase kualitas biji kopi
    persen_bagus = (jumlah_bagus / total * 100) if total > 0 else 0.0

    persen_tidak_bagus = (
        jumlah_tidak_bagus / total * 100
    ) if total > 0 else 0.0

    return jumlah_bagus, jumlah_tidak_bagus, total, persen_bagus, persen_tidak_bagus


# ==========================================
# 5. FUNGSI MENAMPILKAN PANEL REKAP
# ==========================================

def gambar_panel_rekap(frame, bagus, tidak_bagus, total,
                       persen_bagus, persen_tidak_bagus):

    # Membuat salinan frame untuk panel transparan
    overlay = frame.copy()

    # Jika tidak ada biji kopi yang terdeteksi
    if total == 0:

        cv2.rectangle(overlay, (12, 12), (430, 106),
                      (25, 25, 25), -1)

        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(
            frame,
            "Status: Tidak ada biji kopi terdeteksi",
            (22, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 215, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            "Arahkan kamera ke biji kopi | Tekan 'q' keluar",
            (22, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        return frame

    # Membuat panel rekap hasil deteksi
    cv2.rectangle(overlay, (12, 12), (420, 152),
                  (20, 20, 20), -1)

    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Menentukan teks dan warna hasil deteksi
    teks_baris = [
        (f"Total Biji Kopi     : {total}",
         (255, 255, 255), 40),

        (f"Biji Kopi Bagus     : {bagus} ({persen_bagus:.1f}%)",
         (80, 225, 100), 72),

        (f"Biji Kopi Tdk Bagus : {tidak_bagus} ({persen_tidak_bagus:.1f}%)",
         (75, 95, 245), 104),

        ("Tekan 'q' untuk keluar",
         (195, 195, 195), 136),
    ]

    # Menampilkan setiap baris informasi
    for teks, warna, y_pos in teks_baris:

        font_scale = 0.54 if y_pos == 136 else 0.64
        thickness = 1 if y_pos == 136 else 2

        cv2.putText(
            frame,
            teks,
            (22, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            warna,
            thickness,
            cv2.LINE_AA,
        )

    return frame


# ==========================================
# 6. FUNGSI UTAMA PROGRAM
# ==========================================

def main():

    # Memuat model YOLO hasil pelatihan
    model = YOLO(MODEL_PATH)
    print("Kelas model:", model.names)

    # Menghubungkan kamera HP melalui IP Webcam
    cap = open_camera(SOURCE)

    # Memeriksa koneksi kamera
    if cap is None:
        raise RuntimeError(
            f"Tidak bisa membuka stream IP Webcam ({SOURCE}). "
            "Cek alamat IP/port di HP dan pastikan server sudah aktif."
        )

    print("Deteksi biji kopi aktif. Tekan 'q' pada jendela video untuk keluar.")

    # Perulangan untuk mendeteksi video secara real-time
    while True:

        # Membuang frame lama di buffer agar lebih real-time
        cap.grab()
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            ret, frame = cap.read()

        # Jika kamera terputus
        if not ret or frame is None or frame.size == 0:

            print("Stream sempat terputus, mencoba menghubungkan ulang...")

            cap.release()
            time.sleep(0.5)

            cap = open_camera(SOURCE)
            continue

        frame = resize_frame(frame, TARGET_WIDTH)

        # Melakukan deteksi biji kopi menggunakan YOLO
        results = model(frame, conf=CONF_THRESHOLD, verbose=False)

        # Menggambar kotak deteksi dan label objek
        annotated_frame = results[0].plot()

        # Menghitung jumlah biji kopi berdasarkan kelas
        bagus, tidak_bagus, total, persen_bagus, persen_tidak_bagus = hitung_biji_kopi(results[0])

        # Menampilkan panel informasi hasil deteksi
        annotated_frame = gambar_panel_rekap(
            annotated_frame,
            bagus,
            tidak_bagus,
            total,
            persen_bagus,
            persen_tidak_bagus,
        )

        # Menampilkan hasil deteksi pada layar laptop
        cv2.imshow("Deteksi Biji Kopi - IP Webcam", annotated_frame)

        # Menghentikan program jika tombol q ditekan
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Menutup koneksi kamera
    cap.release()

    # Menutup seluruh jendela OpenCV
    cv2.destroyAllWindows()


# ==========================================
# 7. MENJALANKAN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()