"""Fungsi bersama: baca daftar gambar, praproses, ekstraksi ORB, dan histogram BoVW."""
import os
import re

import cv2
import numpy as np

import config

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def urut_alami(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def label_dari_folder(nama_folder):
    n = nama_folder.lower()
    if n.startswith("tidak"):
        return 0
    if n.startswith("mengandung"):
        return 1
    return None


def nama_jajanan(path_relatif_dalam_kelas, nama_file):
    """Nama jajanan dari subfolder; bila foto langsung di folder kelas, ambil dari nama file."""
    bagian = path_relatif_dalam_kelas.split(os.sep)
    if bagian[0] not in ("", "."):
        return bagian[0]
    stem = os.path.splitext(nama_file)[0]
    return re.sub(r"\s*\(\d+\)\s*$", "", stem)


def daftar_gambar(root):
    hasil = []
    for kelas in sorted(os.listdir(root)):
        p_kelas = os.path.join(root, kelas)
        label = label_dari_folder(kelas)
        if label is None or not os.path.isdir(p_kelas):
            continue
        for d, subdirs, files in os.walk(p_kelas):
            subdirs.sort()
            for f in sorted(files, key=urut_alami):
                if f.lower().endswith(EXT):
                    rel = os.path.relpath(d, p_kelas)
                    hasil.append({"path": os.path.join(d, f), "label": label,
                                  "jajanan": nama_jajanan(rel, f)})
    return hasil


def baca_gambar(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {path}")
    return img


def praproses(path):
    img = baca_gambar(path)
    kecil = cv2.resize(img, config.UKURAN, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(kecil, cv2.COLOR_BGR2GRAY)


_orb = None


def ekstrak_orb(gray):
    """Hasil: (keypoint, descriptor). descriptor berbentuk (jumlah_keypoint, 32) bertipe uint8."""
    global _orb
    if _orb is None:
        _orb = cv2.ORB_create(nfeatures=config.N_FEATURES)
    kp, desc = _orb.detectAndCompute(gray, None)
    if desc is None:
        desc = np.zeros((0, 32), np.uint8)
    return kp, desc


def ke_bit(desc):
    return np.unpackbits(desc, axis=1).astype(np.float32)


def histogram_bovw(desc, kmeans):
    """Hitung berapa kali tiap 'kata visual' muncul, lalu normalkan (jumlah = 1). Panjang = UKURAN_KAMUS."""
    k = kmeans.n_clusters
    if len(desc) == 0:
        return np.zeros(k, np.float32)
    idx = kmeans.predict(ke_bit(desc))
    h = np.bincount(idx, minlength=k).astype(np.float32)
    return h / h.sum()