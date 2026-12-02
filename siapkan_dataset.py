import random
import shutil
from pathlib import Path
from PIL import Image

# Lokasi folder mentah yang baru dibuat di proyek
SOURCE_ROOT = Path(r"C:\praktikum-pcd-kopi\foto_mentah")

# Folder tujuan dataset YOLO di proyek praktikum
DEST_ROOT = Path(r"C:\praktikum-pcd-kopi\data")

# 0: bagus, 1: tidak_bagus (sesuai data.yaml)
CLASS_MAP = {
    "bagus": 0,
    "tidak_bagus": 1,
}

# Batasi jumlah per kelas agar seimbang (isi None jika ingin pakai semua)
MAX_PER_CLASS = 100

# 80% train, 20% val
TRAIN_RATIO = 0.8

# Ukuran bounding box relatif di tengah gambar (0.0 - 1.0)
BOX_W = 0.45
BOX_H = 0.45

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    random.seed(42)
    total_copied = 0

    for folder_name, class_id in CLASS_MAP.items():
        src_folder = SOURCE_ROOT / folder_name
        if not src_folder.exists():
            print(f"[PERINGATAN] Folder tidak ditemukan: {src_folder}")
            continue

        files = [
            f for f in src_folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMG_EXTS
        ]
        random.shuffle(files)

        if MAX_PER_CLASS is not None and len(files) > MAX_PER_CLASS:
            files = files[:MAX_PER_CLASS]

        split_idx = int(len(files) * TRAIN_RATIO)
        splits = {
            "train": files[:split_idx],
            "val": files[split_idx:],
        }

        for split_name, split_files in splits.items():
            img_out_dir = DEST_ROOT / "images" / split_name
            lbl_out_dir = DEST_ROOT / "labels" / split_name
            img_out_dir.mkdir(parents=True, exist_ok=True)
            lbl_out_dir.mkdir(parents=True, exist_ok=True)

            for idx, src_img in enumerate(split_files, start=1):
                base_name = f"{folder_name}_{split_name}_{idx:04d}"
                dst_img = img_out_dir / f"{base_name}{src_img.suffix.lower()}"
                dst_lbl = lbl_out_dir / f"{base_name}.txt"

                with Image.open(src_img) as im:
                    im.verify()

                shutil.copy2(src_img, dst_img)
                with open(dst_lbl, "w", encoding="utf-8") as f:
                    f.write(f"{class_id} 0.500000 0.500000 {BOX_W:.6f} {BOX_H:.6f}\n")

                total_copied += 1

        print(f"Selesai memproses '{folder_name}': dipakai {len(files)} gambar (kelas {class_id}).")

    print(f"Total gambar tersalin ke '{DEST_ROOT}': {total_copied}")


if __name__ == "__main__":
    main()