# Otomatisasi Cek Subsidi Pupuk

Script Selenium + OCR untuk mengisi form di:
https://pupukbersubsidi.pertanian.go.id/ceksubsidi/search

## Fitur
- Data form dikonfigurasi lewat variabel di bagian atas `cek_subsidi.py`
- Dropdown berjenjang (Provinsi → Kab/Kota → Kecamatan → Desa → Poktan)
- Captcha diambil dari elemen `generate_captcha.php` di halaman
- OCR captcha otomatis (ddddocr + preprocessing OpenCV)
- Retry captcha jika gagal
- Simpan screenshot + HTML hasil ke folder `output/`

## Install
```bash
pip install -r requirements.txt
```

Pastikan Google Chrome terpasang.

## Cara pakai
1. Buka `cek_subsidi.py`
2. Ubah bagian **KONFIGURASI DATA**:

```python
PROVINSI = "JAWA TIMUR"
KABUPATEN_KOTA = "KAB. MALANG"
KECAMATAN = "..."
DESA = "..."
KELOMPOK_TANI = "..."
NAMA_PETANI = "..."
```

3. Jalankan:

```bash
python cek_subsidi.py
```

## Catatan
- Teks dropdown boleh exact atau sebagian (case-insensitive)
- Jika OCR captcha sering meleset, naikkan `MAX_CAPTCHA_RETRY`
- File debug captcha ada di `output/captcha_attempt_*.png`
