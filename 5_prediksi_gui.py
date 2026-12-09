"""TAHAP 5: Aplikasi GUI 2 Halaman — Deteksi Alergen Susu pada Kemasan Jajanan.

Halaman 1 (Input):
  - Pilihan di atas kamera: Buka Kamera Laptop & Pilih dari Galeri.
  - Pratinjau kamera / foto yang dipilih di tengah.
  - Tombol Periksa di bawah kamera untuk memproses dan pindah ke halaman hasil.

Halaman 2 (Hasil):
  - Menampilkan gambar yang diinputkan pengguna.
  - Hasil deteksi (mengandung alergen susu / tidak / tidak dapat dipastikan) dan informasi penting saja.
  - Tombol Scan Ulang untuk kembali ke halaman input.

Jalankan:
  python 5_prediksi_gui.py
"""
import csv
import json
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import joblib
import numpy as np

import config
import fitur

BG_UTAMA = "#F3FAF5"
BG_HEADER = "#E9F5EE"
BG_KARTU = "#FFFFFF"
BG_PREVIEW_IDLE = "#E5E7EB"
GARIS_KARTU = "#D5E5DA"
TEKS_UTAMA = "#1E293B"
TEKS_SUB = "#64748B"
HIJAU_UTAMA = "#3D9A62"
HIJAU_HOVER = "#2F8050"

GAYA_STATUS = {
    "susu": {
        "pill_bg": "#FEE2E2",
        "pill_fg": "#B91C1C",
        "accent": "#DC2626",
        "circle_bg": "#FEF2F2",
        "badge_teks": "!  Mengandung Alergen Susu",
        "label_nilai": "Tingkat Keyakinan",
        "pesan": config.PESAN_SUSU,
    },
    "tidak": {
        "pill_bg": "#DCFCE7",
        "pill_fg": "#15803D",
        "accent": "#3D9A62",
        "circle_bg": "#EBF8F0",
        "badge_teks": "✓  Tidak Mengandung Alergen Susu",
        "label_nilai": "Tingkat Keyakinan",
        "pesan": config.PESAN_TIDAK,
    },
    "ragu": {
        "pill_bg": "#FEF3C7",
        "pill_fg": "#B45309",
        "accent": "#D97706",
        "circle_bg": "#FFFBEB",
        "badge_teks": "?  Tidak Dapat Dipastikan",
        "label_nilai": "Kemiripan Kemasan",
        "pesan": config.PESAN_RAGU,
    },
}


def format_jajanan(nama):
    return nama.replace("_", " ").title()


def muat_model():
    kmeans = joblib.load(os.path.join(config.HASIL_DIR, "kamus_bovw.joblib"))
    knn = joblib.load(os.path.join(config.HASIL_DIR, "knn.joblib"))

    bovw_csv = os.path.join(config.HASIL_DIR, "daftar_latih_bovw.csv")
    csv_path = bovw_csv if os.path.exists(bovw_csv) else os.path.join(config.HASIL_DIR, "daftar_train.csv")
    daftar_latih = []
    if os.path.exists(csv_path):
        with open(csv_path, encoding="utf-8") as f:
            daftar_latih = list(csv.DictReader(f))

    ringkasan = {}
    eval_path = os.path.join(config.HASIL_DIR, "ringkasan_evaluasi.json")
    if os.path.exists(eval_path):
        with open(eval_path, encoding="utf-8") as f:
            ringkasan = json.load(f)

    return kmeans, knn, daftar_latih, ringkasan


def praproses_bgr(img_bgr):
    """Praproses gambar BGR di memori persis seperti fitur.praproses."""
    kecil = cv2.resize(img_bgr, config.UKURAN, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(kecil, cv2.COLOR_BGR2GRAY), kecil


def prediksi_bgr(img_bgr, kmeans, knn, daftar_latih=None):
    """Jalankan ekstraksi ORB + histogram BoVW + klasifikasi KNN pada array BGR."""
    t0 = time.perf_counter()
    gray, _ = praproses_bgr(img_bgr)
    kp, desc = fitur.ekstrak_orb(gray)
    x = fitur.histogram_bovw(desc, kmeans).reshape(1, -1)

    proba = knn.predict_proba(x)[0]
    classes = list(knn.classes_)
    p_susu = float(proba[classes.index(1)]) if 1 in classes else 0.0
    p_tidak = 1.0 - p_susu
    yakin = max(p_susu, p_tidak)

    jarak_arr, indeks_arr = knn.kneighbors(x, return_distance=True)
    metrik = getattr(knn, "metric", "euclidean")
    jrk_teratas = float(jarak_arr[0][0]) if len(jarak_arr[0]) else 1.0
    kemiripan_teratas = max(0.0, 1.0 - jrk_teratas) if metrik == "cosine" else (1.0 / (1.0 + jrk_teratas))

    produk_mirip = "-"
    if len(indeks_arr[0]) and daftar_latih:
        idx0 = int(indeks_arr[0][0])
        if idx0 < len(daftar_latih):
            produk_mirip = format_jajanan(daftar_latih[idx0]["jajanan"])

    ambang_mirip = getattr(config, "AMBANG_MIRIP", 0.0)
    pesan_khusus = None
    if len(desc) < 50:
        jenis = "ragu"
        pesan_khusus = "Gambar kurang jelas atau terlalu jauh. Periksa komposisi pada kemasan."
    elif metrik == "cosine" and kemiripan_teratas < ambang_mirip:
        jenis = "ragu"
        pesan_khusus = "Kemasan belum dikenali di data latih. Periksa komposisi pada kemasan."
    elif yakin < config.AMBANG_YAKIN:
        jenis = "ragu"
    elif p_susu >= 0.5:
        jenis = "susu"
    else:
        jenis = "tidak"

    waktu_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "jenis": jenis,
        "pesan": pesan_khusus or GAYA_STATUS[jenis]["pesan"],
        "p_susu": p_susu,
        "p_tidak": p_tidak,
        "yakin": yakin,
        "kemiripan_teratas": kemiripan_teratas,
        "produk_mirip": produk_mirip,
        "n_kp": len(desc),
        "kp": kp,
        "waktu_ms": waktu_ms,
    }


def hitung_roi_kotak(frame_shape):
    """Hitung kotak scan tengah dengan rasio 3:4 sesuai UKURAN dataset (600x800)."""
    h, w = frame_shape[:2]
    rasio_target = config.UKURAN[0] / config.UKURAN[1]
    roi_h = int(h * 0.84)
    roi_w = int(roi_h * rasio_target)
    if roi_w > int(w * 0.86):
        roi_w = int(w * 0.86)
        roi_h = int(roi_w / rasio_target)
    x1 = max(0, (w - roi_w) // 2)
    y1 = max(0, (h - roi_h) // 2)
    x2 = min(w, x1 + roi_w)
    y2 = min(h, y1 + roi_h)
    return x1, y1, x2, y2


def gambar_overlay_kamera(frame_bgr, rect, status_jenis=None, teks_bawah=None):
    """Gambar bingkai panduan scan pada umpan kamera laptop."""
    x1, y1, x2, y2 = rect
    hasil = frame_bgr.copy()

    mask_luar = np.ones(hasil.shape[:2], dtype=bool)
    mask_luar[y1:y2, x1:x2] = False
    hasil[mask_luar] = (hasil[mask_luar].astype(np.float32) * 0.6).astype(np.uint8)

    warna_map = {"susu": (38, 38, 220), "tidak": (98, 154, 61), "ragu": (6, 119, 217)}
    warna = warna_map.get(status_jenis, (98, 154, 61))
    panjang = max(18, min(x2 - x1, y2 - y1) // 6)
    for p0, p1, p2 in [
        ((x1, y1), (x1 + panjang, y1), (x1, y1 + panjang)),
        ((x2, y1), (x2 - panjang, y1), (x2, y1 + panjang)),
        ((x1, y2), (x1 + panjang, y2), (x1, y2 - panjang)),
        ((x2, y2), (x2 - panjang, y2), (x2, y2 - panjang)),
    ]:
        cv2.line(hasil, p0, p1, warna, 3)
        cv2.line(hasil, p0, p2, warna, 3)

    if teks_bawah:
        cv2.putText(hasil, teks_bawah, (x1 + 8, max(24, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    return hasil


def bgr_ke_photoimage(img_bgr, maks_w, maks_h):
    """Konversi array BGR OpenCV menjadi tk.PhotoImage via PPM."""
    h, w = img_bgr.shape[:2]
    skala = min(maks_w / max(w, 1), maks_h / max(h, 1))
    nw = max(1, int(w * skala))
    nh = max(1, int(h * skala))
    interp = cv2.INTER_AREA if skala < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    header = f"P6\n{nw} {nh}\n255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes())


class Aplikasi:
    def __init__(self, root, kmeans, knn, daftar_latih, ringkasan):
        self.root = root
        self.kmeans = kmeans
        self.knn = knn
        self.daftar_latih = daftar_latih
        self.ringkasan = ringkasan

        self.cap = None
        self.kamera_aktif = False
        self.after_id = None
        self.frame_terakhir = None
        self.gambar_input = None
        self.hasil_terakhir = None
        self.photo_input_ref = None
        self.photo_hasil_ref = None

        self._bangun_ui()
        self._tampilkan_halaman_input()
        self.root.bind("<space>", self._on_space)
        self.root.protocol("WM_DELETE_WINDOW", self._tutup_aplikasi)

    def _bangun_ui(self):
        self.root.title("Deteksi Alergen Susu pada Kemasan Jajanan (ORB + BoVW + KNN)")
        self.root.geometry("880x680")
        self.root.minsize(760, 600)
        self.root.configure(bg=BG_UTAMA)

        # ---- Header Atas (Selalu Tampil) ----
        header = tk.Frame(self.root, bg=BG_HEADER, padx=26, pady=14)
        header.pack(fill="x")

        ikon_hdr = tk.Canvas(header, width=44, height=44, bg=BG_HEADER, highlightthickness=0)
        ikon_hdr.pack(side="left", padx=(0, 12))
        ikon_hdr.create_oval(2, 2, 42, 42, fill="#C8EAD5", outline="")
        ikon_hdr.create_oval(7, 7, 37, 37, fill=HIJAU_UTAMA, outline="")
        ikon_hdr.create_text(22, 22, text="✓", font=("Segoe UI", 15, "bold"), fill="#FFFFFF")

        hdr_teks = tk.Frame(header, bg=BG_HEADER)
        hdr_teks.pack(side="left", fill="x", expand=True)
        tk.Label(
            hdr_teks,
            text="Deteksi Alergen Susu",
            font=("Segoe UI", 18, "bold"),
            fg=TEKS_UTAMA,
            bg=BG_HEADER,
        ).pack(anchor="w")
        tk.Label(
            hdr_teks,
            text="Ketahui dengan cepat apakah kemasan jajanan mengandung susu atau tidak",
            font=("Segoe UI", 10),
            fg=TEKS_SUB,
            bg=BG_HEADER,
        ).pack(anchor="w")

        k_val = getattr(self.knn, "n_neighbors", config.K_TETANGGA)
        metrik = getattr(self.knn, "metric", config.KNN_METRIC)
        tk.Label(
            header,
            text=f"KNN (k={k_val}, {metrik})",
            font=("Segoe UI", 9, "bold"),
            fg="#1F6D42",
            bg="#D6EFE0",
            padx=14,
            pady=6,
        ).pack(side="right")

        # Kontainer berganti halaman
        self.kontainer = tk.Frame(self.root, bg=BG_UTAMA, padx=48, pady=18)
        self.kontainer.pack(fill="both", expand=True)

        self._bangun_halaman_input()
        self._bangun_halaman_hasil()

    def _bangun_halaman_input(self):
        self.hal_input = tk.Frame(self.kontainer, bg=BG_UTAMA)

        # Pilihan di atas kamera: Buka Kamera & Galeri
        bar_atas = tk.Frame(self.hal_input, bg=BG_UTAMA)
        bar_atas.pack(pady=(0, 12))

        self.btn_kamera = tk.Button(
            bar_atas,
            text="Buka Kamera",
            font=("Segoe UI", 10, "bold"),
            bg=HIJAU_UTAMA,
            fg="#FFFFFF",
            activebackground=HIJAU_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            padx=20,
            pady=8,
            cursor="hand2",
            command=self.toggle_kamera,
        )
        self.btn_kamera.pack(side="left", padx=6)

        self.btn_galeri = tk.Button(
            bar_atas,
            text="Pilih dari Galeri",
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg=TEKS_UTAMA,
            activebackground="#F1F5F9",
            relief="solid",
            bd=1,
            padx=20,
            pady=7,
            cursor="hand2",
            command=self.pilih_foto_galeri,
        )
        self.btn_galeri.pack(side="left", padx=6)

        # Kotak Kamera / Pratinjau Input
        wadah = tk.Frame(self.hal_input, bg=BG_PREVIEW_IDLE)
        wadah.pack(fill="both", expand=True, pady=(0, 16))
        wadah.pack_propagate(False)

        self.canvas_input = tk.Canvas(wadah, bg=BG_PREVIEW_IDLE, highlightthickness=0)
        self.canvas_input.pack(fill="both", expand=True)
        self.canvas_input.bind("<Configure>", lambda _e: self._refresh_canvas_input())

        # Tombol Periksa tepat di bawah kamera
        self.btn_periksa = tk.Button(
            self.hal_input,
            text="Periksa",
            font=("Segoe UI", 12, "bold"),
            bg="#94A3B8",
            fg="#FFFFFF",
            activebackground=HIJAU_HOVER,
            activeforeground="#FFFFFF",
            disabledforeground="#E2E8F0",
            relief="flat",
            padx=48,
            pady=11,
            cursor="hand2",
            state="disabled",
            command=self.periksa_input,
        )
        self.btn_periksa.pack()

    def _bangun_halaman_hasil(self):
        self.hal_hasil = tk.Frame(self.kontainer, bg=BG_UTAMA)

        # Gambar yang diinputkan pengguna
        wadah_foto = tk.Frame(
            self.hal_hasil, bg=BG_KARTU, highlightbackground=GARIS_KARTU, highlightthickness=1, padx=8, pady=8
        )
        wadah_foto.pack(fill="both", expand=True, pady=(0, 14))
        wadah_foto.pack_propagate(False)

        self.canvas_hasil_foto = tk.Canvas(wadah_foto, bg="#F8FAFC", highlightthickness=0)
        self.canvas_hasil_foto.pack(fill="both", expand=True)
        self.canvas_hasil_foto.bind("<Configure>", lambda _e: self._tampilkan_foto_di_hasil())

        # Kartu Hasil Deteksi (informasi penting saja)
        kartu = tk.Frame(
            self.hal_hasil, bg=BG_KARTU, highlightbackground=GARIS_KARTU, highlightthickness=1, padx=24, pady=16
        )
        kartu.pack(fill="x", pady=(0, 16))

        self.canvas_ikon = tk.Canvas(kartu, width=82, height=82, bg=BG_KARTU, highlightthickness=0)
        self.canvas_ikon.pack(side="left", padx=(0, 22))

        kanan = tk.Frame(kartu, bg=BG_KARTU)
        kanan.pack(side="left", fill="x", expand=True)

        self.lbl_badge = tk.Label(
            kanan,
            text="",
            font=("Segoe UI", 12, "bold"),
            padx=14,
            pady=5,
        )
        self.lbl_badge.pack(anchor="w")

        self.lbl_pesan = tk.Label(
            kanan,
            text="",
            font=("Segoe UI", 10),
            fg=TEKS_UTAMA,
            bg=BG_KARTU,
            wraplength=560,
            justify="left",
        )
        self.lbl_pesan.pack(anchor="w", pady=(8, 6))

        baris_skor = tk.Frame(kanan, bg=BG_KARTU)
        baris_skor.pack(fill="x")

        self.lbl_subnilai = tk.Label(baris_skor, text="Tingkat Keyakinan:", font=("Segoe UI", 9), fg=TEKS_SUB, bg=BG_KARTU)
        self.lbl_subnilai.pack(side="left")
        self.lbl_persen = tk.Label(baris_skor, text="", font=("Segoe UI", 14, "bold"), fg=TEKS_UTAMA, bg=BG_KARTU)
        self.lbl_persen.pack(side="left", padx=(6, 14))

        self._nilai_bar = 0.0
        self._warna_bar = HIJAU_UTAMA
        self.canvas_bar = tk.Canvas(baris_skor, height=12, bg="#E2E8F0", highlightthickness=0)
        self.canvas_bar.pack(side="left", fill="x", expand=True, pady=5)
        self.bar_fill = self.canvas_bar.create_rectangle(0, 0, 0, 12, fill=HIJAU_UTAMA, width=0)
        self.canvas_bar.bind("<Configure>", lambda _e: self._gambar_bar())

        self.lbl_info_penting = tk.Label(
            kanan,
            text="",
            font=("Segoe UI", 9),
            fg=TEKS_SUB,
            bg=BG_KARTU,
        )
        self.lbl_info_penting.pack(anchor="w", pady=(6, 0))

        # Tombol kembali ke halaman input
        tk.Button(
            self.hal_hasil,
            text="↻  Periksa Kemasan Lain",
            font=("Segoe UI", 11, "bold"),
            bg=HIJAU_UTAMA,
            fg="#FFFFFF",
            activebackground=HIJAU_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            padx=34,
            pady=10,
            cursor="hand2",
            command=self.kembali_ke_input,
        ).pack()

    def _tampilkan_halaman_input(self):
        self.hal_hasil.pack_forget()
        self.hal_input.pack(fill="both", expand=True)
        self._refresh_canvas_input()

    def _tampilkan_halaman_hasil(self):
        self.hal_input.pack_forget()
        self.hal_hasil.pack(fill="both", expand=True)
        self.root.update_idletasks()
        self._tampilkan_foto_di_hasil()
        self._gambar_bar()

    def _set_tombol_periksa(self, aktif):
        if aktif:
            self.btn_periksa.config(state="normal", bg=HIJAU_UTAMA)
        else:
            self.btn_periksa.config(state="disabled", bg="#94A3B8")

    def _refresh_canvas_input(self):
        if self.kamera_aktif:
            return
        if self.gambar_input is not None:
            self._tampilkan_di_canvas(self.canvas_input, self.gambar_input, "input")
            return

        c = self.canvas_input
        c.delete("all")
        w = max(320, c.winfo_width())
        h = max(200, c.winfo_height())

        pad_x, pad_y, pjg = 28, 20, 26
        for p0, p1, p2 in [
            ((pad_x, pad_y), (pad_x + pjg, pad_y), (pad_x, pad_y + pjg)),
            ((w - pad_x, pad_y), (w - pad_x - pjg, pad_y), (w - pad_x, pad_y + pjg)),
            ((pad_x, h - pad_y), (pad_x + pjg, h - pad_y), (pad_x, h - pad_y - pjg)),
            ((w - pad_x, h - pad_y), (w - pad_x - pjg, h - pad_y), (w - pad_x, h - pad_y - pjg)),
        ]:
            c.create_line(*p0, *p1, fill=HIJAU_UTAMA, width=3)
            c.create_line(*p0, *p2, fill=HIJAU_UTAMA, width=3)

        cx, cy = w // 2, h // 2 - 18
        c.create_rectangle(cx - 24, cy - 15, cx + 24, cy + 15, outline="#334155", width=2.5)
        c.create_rectangle(cx - 10, cy - 22, cx + 10, cy - 15, outline="#334155", width=2)
        c.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, outline="#334155", width=2.5)

        c.create_text(cx, cy + 36, text="Masukkan Gambar Kemasan", font=("Segoe UI", 13, "bold"), fill=TEKS_UTAMA)
        c.create_text(
            cx,
            cy + 62,
            text="Pilih 'Buka Kamera' untuk memindai langsung atau 'Pilih dari Galeri'",
            font=("Segoe UI", 9),
            fill=TEKS_SUB,
        )

    def _tampilkan_di_canvas(self, canvas, img_bgr, slot):
        maks_w = max(300, canvas.winfo_width() - 12)
        maks_h = max(180, canvas.winfo_height() - 12)
        foto = bgr_ke_photoimage(img_bgr, maks_w, maks_h)
        if slot == "input":
            self.photo_input_ref = foto
        else:
            self.photo_hasil_ref = foto
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2, image=foto, anchor="center")

    def _tampilkan_foto_di_hasil(self):
        if self.gambar_input is not None:
            self._tampilkan_di_canvas(self.canvas_hasil_foto, self.gambar_input, "hasil")

    def _gambar_ikon_susu(self, jenis):
        c = self.canvas_ikon
        c.delete("all")
        gaya = GAYA_STATUS[jenis]
        c.create_oval(3, 3, 79, 79, fill=gaya["circle_bg"], outline="")

        c.create_polygon(26, 25, 40, 17, 54, 25, fill="#DBEAFE", outline="#3B82F6", width=1.8)
        c.create_rectangle(26, 25, 54, 62, fill="#FFFFFF", outline="#3B82F6", width=1.8)
        c.create_rectangle(26, 25, 54, 33, fill="#93C5FD", outline="#3B82F6", width=1.5)
        c.create_oval(34, 39, 46, 51, fill="#DBEAFE", outline="#60A5FA", width=1.2)

        if jenis == "tidak":
            c.create_oval(50, 48, 72, 70, fill="#FFFFFF", outline="#DC2626", width=2.5)
            c.create_line(54, 52, 68, 66, fill="#DC2626", width=2.5)
        elif jenis == "susu":
            c.create_oval(50, 48, 72, 70, fill="#DC2626", outline="#FFFFFF", width=2)
            c.create_text(61, 59, text="!", font=("Segoe UI", 11, "bold"), fill="#FFFFFF")
        elif jenis == "ragu":
            c.create_oval(50, 48, 72, 70, fill="#D97706", outline="#FFFFFF", width=2)
            c.create_text(61, 59, text="?", font=("Segoe UI", 11, "bold"), fill="#FFFFFF")

    def _buka_capture(self, idx=0):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            cap.release()
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        return None

    def toggle_kamera(self):
        if self.kamera_aktif:
            self.hentikan_kamera()
            self._set_tombol_periksa(self.gambar_input is not None)
            self._refresh_canvas_input()
        else:
            self.mulai_kamera()

    def mulai_kamera(self):
        self.btn_kamera.config(text="Menghubungkan...", state="disabled")
        self.root.update_idletasks()

        cap = None
        for idx in (0, 1):
            cap = self._buka_capture(idx)
            if cap is not None:
                break

        if cap is None:
            self.btn_kamera.config(text="Buka Kamera", state="normal")
            messagebox.showerror(
                "Kamera Tidak Tersedia",
                "Tidak dapat membuka kamera laptop.\nPastikan kamera tidak sedang dipakai aplikasi lain.",
            )
            return

        self.cap = cap
        self.kamera_aktif = True
        self.gambar_input = None
        self.btn_kamera.config(text="Tutup Kamera", bg="#DC2626", activebackground="#B91C1C", state="normal")
        self._set_tombol_periksa(True)
        self._loop_kamera()

    def hentikan_kamera(self):
        self.kamera_aktif = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_kamera.config(text="Buka Kamera", bg=HIJAU_UTAMA, activebackground=HIJAU_HOVER)

    def _loop_kamera(self):
        if not self.kamera_aktif or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.hentikan_kamera()
            self._set_tombol_periksa(False)
            self._refresh_canvas_input()
            messagebox.showwarning("Koneksi Kamera Terputus", "Gagal membaca frame dari kamera laptop.")
            return

        self.frame_terakhir = frame
        rect = hitung_roi_kotak(frame.shape)
        tampilan = gambar_overlay_kamera(frame, rect, None, "Arahkan kemasan ke kotak lalu klik Periksa")
        self._tampilkan_di_canvas(self.canvas_input, tampilan, "input")
        self.after_id = self.root.after(30, self._loop_kamera)

    def pilih_foto_galeri(self):
        awal = os.path.abspath(config.DATA_UJI_DIR) if os.path.isdir(config.DATA_UJI_DIR) else os.path.expanduser("~")
        path = filedialog.askopenfilename(
            title="Pilih foto jajanan dari galeri",
            initialdir=awal,
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua file", "*.*")],
        )
        if not path:
            return
        if self.kamera_aktif:
            self.hentikan_kamera()

        try:
            img = fitur.baca_gambar(path)
        except Exception as exc:
            messagebox.showerror("Gagal Membuka Foto", str(exc))
            return

        self.gambar_input = img
        self._set_tombol_periksa(True)
        self._tampilkan_di_canvas(self.canvas_input, img, "input")

    def _on_space(self, _event=None):
        if self.hal_input.winfo_ismapped() and str(self.btn_periksa["state"]) == "normal":
            self.periksa_input()

    def periksa_input(self):
        if self.kamera_aktif and self.frame_terakhir is not None:
            frame = self.frame_terakhir.copy()
            x1, y1, x2, y2 = hitung_roi_kotak(frame.shape)
            self.gambar_input = frame[y1:y2, x1:x2]
            self.hentikan_kamera()

        if self.gambar_input is None:
            return

        res = prediksi_bgr(self.gambar_input, self.kmeans, self.knn, self.daftar_latih)
        self._isi_halaman_hasil(res)
        self._tampilkan_halaman_hasil()

    def _isi_halaman_hasil(self, res):
        self.hasil_terakhir = res
        gaya = GAYA_STATUS[res["jenis"]]

        self._gambar_ikon_susu(res["jenis"])
        self.lbl_badge.config(text=gaya["badge_teks"], fg=gaya["pill_fg"], bg=gaya["pill_bg"])
        self.lbl_pesan.config(text=res["pesan"])
        self.lbl_subnilai.config(text=f"{gaya['label_nilai']}:")

        nilai = res["kemiripan_teratas"] if res["jenis"] == "ragu" else res["yakin"]
        self.lbl_persen.config(text=f"{nilai * 100:.1f}%")
        self._nilai_bar = nilai
        self._warna_bar = gaya["accent"]
        self._gambar_bar()

        self.lbl_info_penting.config(
            text=f"Kemiripan kemasan: {res['kemiripan_teratas'] * 100:.1f}%  •  Keypoint ORB: {res['n_kp']} titik"
        )

    def _gambar_bar(self):
        lebar = self.canvas_bar.winfo_width()
        if lebar <= 1:
            return
        self.canvas_bar.coords(self.bar_fill, 0, 0, lebar * self._nilai_bar, 12)
        self.canvas_bar.itemconfig(self.bar_fill, fill=self._warna_bar)

    def kembali_ke_input(self):
        if self.kamera_aktif:
            self.hentikan_kamera()
        self.frame_terakhir = None
        self.gambar_input = None
        self.hasil_terakhir = None
        self.photo_input_ref = None
        self.photo_hasil_ref = None
        self._set_tombol_periksa(False)
        self._tampilkan_halaman_input()

    def _tutup_aplikasi(self):
        self.hentikan_kamera()
        self.root.destroy()


def main():
    try:
        kmeans, knn, daftar_latih, ringkasan = muat_model()
    except FileNotFoundError:
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror(
            "Model Belum Siap",
            "File model belum ditemukan di folder 'hasil/'.\n"
            "Jalankan dulu:\n"
            "  python 2_bangun_kamus_bovw.py\n"
            "  python 3_latih_knn.py",
        )
        r.destroy()
        return

    root = tk.Tk()
    Aplikasi(root, kmeans, knn, daftar_latih, ringkasan)
    root.mainloop()


if __name__ == "__main__":
    main()
