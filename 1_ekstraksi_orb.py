"""TAHAP 1: Ekstraksi fitur ORB dari semua foto latih.

Keluaran (folder hasil/):
  - orb_train.npz        : descriptor tiap gambar (jumlah_keypoint x 32)
  - daftar_train.csv     : 1 baris = 1 gambar (path, label, jajanan, jumlah keypoint)
  - visual_keypoint/     : gambar dengan keypoint tergambar (untuk dilihat/laporan)
"""
import csv
import os

import cv2
import numpy as np

import config
import fitur


def main():
    os.makedirs(os.path.join(config.HASIL_DIR, "visual_keypoint"), exist_ok=True)
    daftar = fitur.daftar_gambar(config.DATASET_DIR)
    print(f"Total foto latih: {len(daftar)}  "
          f"(susu={sum(d['label'] for d in daftar)}, tidak={sum(1 - d['label'] for d in daftar)})")

    semua = {}
    baris = []
    for i, d in enumerate(daftar):
        gray = fitur.praproses(d["path"])
        kp, desc = fitur.ekstrak_orb(gray)
        semua[f"d{i}"] = desc
        baris.append([i, d["path"], d["label"], d["jajanan"], len(kp)])

        vis = cv2.drawKeypoints(gray, kp, None, color=(0, 255, 0),
                                flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
        cv2.imwrite(os.path.join(config.HASIL_DIR, "visual_keypoint", f"{i:03d}_{d['jajanan']}.jpg"), vis)
        print(f"[{i + 1}/{len(daftar)}] {d['jajanan']:28s} keypoint={len(kp):4d}  descriptor={desc.shape}")

    np.savez_compressed(os.path.join(config.HASIL_DIR, "orb_train.npz"), **semua)
    with open(os.path.join(config.HASIL_DIR, "daftar_train.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "path", "label_susu", "jajanan", "jumlah_keypoint"])
        w.writerows(baris)
    print("Selesai. Hasil ada di folder:", config.HASIL_DIR)


if __name__ == "__main__":
    main()
