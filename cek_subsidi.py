# ============================================================
# OTOMATISASI CEK SUBSIDI PUPUK
# Website: https://pupukbersubsidi.pertanian.go.id/ceksubsidi/search
# ============================================================
# Cara pakai:
# 1. Ubah bagian KONFIGURASI DATA di bawah
# 2. Install dependency: pip install -r requirements.txt
# 3. Jalankan: python cek_subsidi.py
# ============================================================

from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import ddddocr
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select, WebDriverWait


# ============================================================
# KONFIGURASI DATA  <-- UBAH DATA DI SINI SAJA
# ============================================================
# Isi sesuai opsi yang tampil di website (boleh exact / sebagian).
# Nama petani harus sesuai KTP.

PROVINSI = "SUMATERA UTARA"           # contoh: "JAWA TIMUR"
KABUPATEN_KOTA = "KAB. SERDANG BEDAGAI"    # contoh: "KAB. MALANG" / "KOTA SURABAYA"
KECAMATAN = "TELUK MENGKUDU"                    # contoh: "DAMPIT"
DESA = "SIALANG BUAH"                         # contoh: "SUKOREJO"
KELOMPOK_TANI = "KARYA TANI"                # contoh: "BERSAMA/KARYA TANI"
NAMA_PETANI = "Gino"                  # contoh: "BUDI SANTOSO"

# Opsi browser / runtime
HEADLESS = False                 # True = browser tidak tampil
MAX_CAPTCHA_RETRY = 8            # ulang captcha jika gagal
CAPTCHA_ERROR_WAIT = 3           # jeda saat muncul pesan "Captcha salah... tunggu 3 detik"
PAGE_LOAD_TIMEOUT = 40           # detik
ELEMENT_TIMEOUT = 25             # detik
KEEP_BROWSER_OPEN = True         # True = biarkan browser terbuka setelah selesai
SAVE_CAPTCHA_DEBUG = True        # simpan captcha + hasil OCR
OUTPUT_DIR = Path("output")      # folder hasil
# ============================================================


URL = "https://pupukbersubsidi.pertanian.go.id/ceksubsidi/search"


class CaptchaSolver:
    """OCR captcha sederhana: ddddocr + preprocessing OpenCV."""

    def __init__(self) -> None:
        self.ocr = ddddocr.DdddOcr(show_ad=False)

    @staticmethod
    def _preprocess(image_bytes: bytes) -> bytes:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return image_bytes

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Pastikan teks hitam di background putih
        if np.mean(th) < 127:
            th = 255 - th

        th = cv2.medianBlur(th, 3)
        ok, buf = cv2.imencode(".png", th)
        return buf.tobytes() if ok else image_bytes

    @staticmethod
    def _clean_text(text: str) -> str:
        text = (text or "").strip()
        return re.sub(r"[^A-Za-z0-9]", "", text)

    @staticmethod
    def _is_subsequence(short_text: str, long_text: str) -> bool:
        iterator = iter(long_text.lower())
        return all(char in iterator for char in short_text.lower())

    def _ocr_variants(self, image_bytes: bytes) -> list[tuple[str, str]]:
        variants: list[tuple[str, bytes]] = [("raw", image_bytes), ("preprocess", self._preprocess(image_bytes))]

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for scale in (2, 3, 4):
                resized = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                ok, gray_buf = cv2.imencode(".png", resized)
                if ok:
                    variants.append((f"gray_x{scale}", gray_buf.tobytes()))

                _, otsu = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                ok, otsu_buf = cv2.imencode(".png", otsu)
                if ok:
                    variants.append((f"otsu_x{scale}", otsu_buf.tobytes()))

                # Tebalkan huruf tipis seperti I/L/T yang sering hilang di OCR.
                inverted = 255 - otsu
                kernel = np.ones((2, 2), np.uint8)
                thick = 255 - cv2.dilate(inverted, kernel, iterations=1)
                ok, thick_buf = cv2.imencode(".png", thick)
                if ok:
                    variants.append((f"thick_x{scale}", thick_buf.tobytes()))

        results: list[tuple[str, str]] = []
        for name, data in variants:
            text = self._clean_text(self.ocr.classification(data))
            if text:
                results.append((name, text))
        return results

    def solve(self, image_bytes: bytes) -> str:
        results = self._ocr_variants(image_bytes)
        if not results:
            return ""

        raw_text = results[0][1]
        candidates = []
        for _, text in results:
            if text not in candidates:
                candidates.append(text)

        # Jika OCR mentah tampak kehilangan karakter tipis, pilih kandidat lebih panjang
        # yang masih mengandung urutan karakter OCR mentah (contoh: 4fsPf -> 4LfsPf).
        if 3 <= len(raw_text) <= 6:
            expanded = [
                text for text in candidates
                if len(raw_text) < len(text) <= 6 and self._is_subsequence(raw_text, text)
            ]
            if expanded:
                return max(expanded, key=len)
            return raw_text

        def score(text: str) -> tuple[int, int]:
            length_ok = 1 if 4 <= len(text) <= 6 else 0
            return (length_ok, -abs(len(text) - 5))

        return max(candidates, key=score)


def buat_driver() -> webdriver.Chrome:
    options = Options()
    if HEADLESS:
        options.add_argument("--headless=new")
    options.add_argument("--start-maximized")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--lang=id-ID")
    options.add_experimental_option("excludeSwitches", ["enable-logging"])

    driver = webdriver.Chrome(options=options)
    driver.set_page_load_timeout(PAGE_LOAD_TIMEOUT)
    return driver


def tunggu_select_siap(driver: webdriver.Chrome, select_id: str, min_options: int = 2) -> None:
    WebDriverWait(driver, ELEMENT_TIMEOUT).until(
        lambda d: len(Select(d.find_element(By.ID, select_id)).options) >= min_options
    )


def pilih_dropdown(driver: webdriver.Chrome, select_id: str, teks: str) -> str:
    """Pilih opsi berdasarkan teks exact / partial (case-insensitive)."""
    if not teks or not str(teks).strip():
        raise ValueError(
            f"Nilai untuk dropdown '{select_id}' masih kosong. "
            "Isi di bagian KONFIGURASI DATA."
        )

    target = str(teks).strip().lower()
    select_el = driver.find_element(By.ID, select_id)
    select = Select(select_el)

    matched_label = None
    matched_value = None

    # 1) exact match
    for opt in select.options:
        label = (opt.text or "").strip()
        if label.lower() == target:
            matched_label = label
            matched_value = opt.get_attribute("value")
            break

    # 2) partial match
    if matched_label is None:
        for opt in select.options:
            label = (opt.text or "").strip()
            if not label or label.startswith("-") or label.startswith("--"):
                continue
            low = label.lower()
            if target in low or low in target:
                matched_label = label
                matched_value = opt.get_attribute("value")
                break

    if matched_label is None:
        opsi = [(o.text or "").strip() for o in select.options if (o.text or "").strip()]
        raise RuntimeError(
            f"Tidak menemukan opsi '{teks}' pada dropdown #{select_id}.\n"
            f"Contoh opsi tersedia: {opsi[:20]}"
        )

    # Set value + trigger event agar AJAX Select2 jalan
    driver.execute_script(
        """
        const el = arguments[0];
        const value = arguments[1];
        if (window.jQuery) {
            jQuery(el).val(value).trigger('change');
        } else {
            el.value = value;
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }
        """,
        select_el,
        matched_value,
    )
    print(f"[OK] {select_id}: {matched_label}")
    return matched_label


def isi_input(driver: webdriver.Chrome, by: By, locator: str, value: str) -> None:
    el = WebDriverWait(driver, ELEMENT_TIMEOUT).until(
        EC.presence_of_element_located((by, locator))
    )
    el.clear()
    el.send_keys(value)


def isi_form_wilayah_dan_nama(driver: webdriver.Chrome) -> None:
    print("[*] Mengisi wilayah & nama...")
    pilih_dropdown(driver, "propinsi", PROVINSI)
    tunggu_select_siap(driver, "kota")
    time.sleep(0.35)

    pilih_dropdown(driver, "kota", KABUPATEN_KOTA)
    tunggu_select_siap(driver, "kec")
    time.sleep(0.35)

    pilih_dropdown(driver, "kec", KECAMATAN)
    tunggu_select_siap(driver, "desa")
    time.sleep(0.35)

    pilih_dropdown(driver, "desa", DESA)
    tunggu_select_siap(driver, "idpoktan")
    time.sleep(0.35)

    pilih_dropdown(driver, "idpoktan", KELOMPOK_TANI)
    isi_input(driver, By.NAME, "nama_petani", NAMA_PETANI)
    print(f"[OK] nama_petani: {NAMA_PETANI}")


def ambil_captcha_bytes(driver: webdriver.Chrome) -> bytes:
    img = WebDriverWait(driver, ELEMENT_TIMEOUT).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "img[src*='generate_captcha']"))
    )
    # Screenshot elemen = captcha yang terikat session form saat ini
    return img.screenshot_as_png


def refresh_captcha(driver: webdriver.Chrome) -> None:
    """Refresh gambar captcha tanpa mengosongkan form."""
    img = driver.find_element(By.CSS_SELECTOR, "img[src*='generate_captcha']")
    driver.execute_script(
        """
        const img = arguments[0];
        const base = 'generate_captcha.php';
        img.src = base + '?t=' + Date.now();
        """,
        img,
    )
    # kosongkan input captcha
    captcha_input = driver.find_element(By.ID, "captcha_input")
    captcha_input.clear()
    time.sleep(0.8)


def captcha_gagal(driver: webdriver.Chrome) -> bool:
    page = driver.page_source.lower()
    indikasi = [
        "captcha salah",
        "proses kembali ke halaman pencarian data",
        "tunggu 3 detik",
        "kode captcha",
        "salah captcha",
        "captcha tidak sesuai",
        "security code",
        "kode keamanan",
    ]
    return any(x in page for x in indikasi)


def simpan_debug(image_bytes: bytes, text: str, attempt: int) -> None:
    if not SAVE_CAPTCHA_DEBUG:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img_path = OUTPUT_DIR / f"captcha_attempt_{attempt}.png"
    txt_path = OUTPUT_DIR / f"captcha_attempt_{attempt}.txt"
    img_path.write_bytes(image_bytes)
    txt_path.write_text(text, encoding="utf-8")
    print(f"[DEBUG] captcha: {img_path} => '{text}'")

def simpan_screenshot_full_page(driver: webdriver.Chrome, path: Path) -> None:
    """Simpan screenshot panjang seluruh halaman, bukan hanya viewport."""
    original_size = driver.get_window_size()
    metrics = driver.execute_script(
        """
        return {
            width: Math.max(
                document.body.scrollWidth,
                document.body.offsetWidth,
                document.documentElement.clientWidth,
                document.documentElement.scrollWidth,
                document.documentElement.offsetWidth
            ),
            height: Math.max(
                document.body.scrollHeight,
                document.body.offsetHeight,
                document.documentElement.clientHeight,
                document.documentElement.scrollHeight,
                document.documentElement.offsetHeight
            )
        };
        """
    )

    width = max(int(metrics.get("width", 1366)), 1366)
    height = max(int(metrics.get("height", 768)), 768)

    try:
        driver.set_window_size(width, height)
        time.sleep(0.5)
        driver.save_screenshot(str(path))
    finally:
        driver.set_window_size(original_size["width"], original_size["height"])


def cek_subsidi() -> None:
    wajib = {
        "PROVINSI": PROVINSI,
        "KABUPATEN_KOTA": KABUPATEN_KOTA,
        "KECAMATAN": KECAMATAN,
        "DESA": DESA,
        "KELOMPOK_TANI": KELOMPOK_TANI,
        "NAMA_PETANI": NAMA_PETANI,
    }
    kosong = [k for k, v in wajib.items() if not str(v).strip()]
    if kosong:
        raise SystemExit(
            "Masih ada data kosong di KONFIGURASI DATA: "
            + ", ".join(kosong)
            + "\nBuka file cek_subsidi.py dan isi variabelnya."
        )

    solver = CaptchaSolver()
    driver = buat_driver()
    wait = WebDriverWait(driver, ELEMENT_TIMEOUT)

    try:
        print("[*] Membuka halaman cek subsidi...")
        driver.get(URL)
        wait.until(EC.presence_of_element_located((By.ID, "propinsi")))
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "img[src*='generate_captcha']")))

        isi_form_wilayah_dan_nama(driver)

        for attempt in range(1, MAX_CAPTCHA_RETRY + 1):
            print(f"[*] OCR captcha (percobaan {attempt}/{MAX_CAPTCHA_RETRY})...")

            # Pastikan masih di halaman form
            if "search" not in driver.current_url.lower() or not driver.find_elements(By.ID, "captcha_input"):
                driver.get(URL)
                wait.until(EC.presence_of_element_located((By.ID, "propinsi")))
                isi_form_wilayah_dan_nama(driver)

            captcha_bytes = ambil_captcha_bytes(driver)
            captcha_text = solver.solve(captcha_bytes)
            simpan_debug(captcha_bytes, captcha_text, attempt)

            if not captcha_text:
                print("[!] OCR kosong, refresh captcha...")
                refresh_captcha(driver)
                continue

            captcha_input = driver.find_element(By.ID, "captcha_input")
            captcha_input.clear()
            captcha_input.send_keys(captcha_text)
            print(f"[OK] Captcha diisi: {captcha_text}")

            driver.find_element(By.CSS_SELECTOR, "button[type='submit']").click()

            # Tunggu proses submit
            time.sleep(1.0)

            # Website bisa membuka search_hasil.php berisi pesan:
            # "Captcha salah. proses kembali ke halaman Pencarian Data,tunggu 3 detik"
            # Halaman seperti ini bukan hasil sukses, jadi tunggu 3 detik lalu isi ulang form.
            if captcha_gagal(driver):
                print(
                    "[!] Captcha salah terdeteksi. "
                    f"Tunggu {CAPTCHA_ERROR_WAIT} detik, kembali ke halaman pencarian..."
                )
                time.sleep(CAPTCHA_ERROR_WAIT)
                driver.get(URL)
                wait.until(EC.presence_of_element_located((By.ID, "propinsi")))
                wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "img[src*='generate_captcha']")))
                isi_form_wilayah_dan_nama(driver)
                continue

            current = driver.current_url.lower()
            on_result_page = "search_hasil" in current

            if on_result_page:
                print("[OK] Form terkirim, halaman hasil terbuka.")
                break

            # Masih di form: cek apakah captcha salah / validasi gagal
            if driver.find_elements(By.ID, "captcha_input"):
                print("[!] Captcha mungkin salah / form belum lolos. Refresh captcha & coba lagi...")
                # Jika form masih ada, cukup refresh captcha.
                # Jika form ter-reset, isi ulang.
                if driver.find_elements(By.ID, "propinsi"):
                    # Pastikan nama masih terisi
                    try:
                        nama = driver.find_element(By.NAME, "nama_petani").get_attribute("value") or ""
                        if not nama.strip():
                            isi_form_wilayah_dan_nama(driver)
                    except Exception:
                        isi_form_wilayah_dan_nama(driver)
                    refresh_captcha(driver)
                else:
                    driver.get(URL)
                    wait.until(EC.presence_of_element_located((By.ID, "propinsi")))
                    isi_form_wilayah_dan_nama(driver)
                continue

            # Kasus lain: anggap sudah pindah / selesai
            break
        else:
            raise RuntimeError("Gagal melewati captcha setelah beberapa percobaan.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        screenshot = OUTPUT_DIR / "hasil_pencarian.png"
        html_path = OUTPUT_DIR / "hasil_pencarian.html"
        simpan_screenshot_full_page(driver, screenshot)
        html_path.write_text(driver.page_source, encoding="utf-8")

        print("=" * 60)
        print("SELESAI")
        print(f"URL hasil : {driver.current_url}")
        print(f"Screenshot: {screenshot.resolve()}")
        print(f"HTML hasil: {html_path.resolve()}")
        print("=" * 60)

        if KEEP_BROWSER_OPEN:
            print("Browser dibiarkan terbuka. Tekan ENTER untuk menutup...")
            try:
                input()
            except EOFError:
                time.sleep(15)
    finally:
        try:
            driver.quit()
        except Exception:
            pass


if __name__ == "__main__":
    cek_subsidi()

