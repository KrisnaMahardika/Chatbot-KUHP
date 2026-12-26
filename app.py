"""Chatbot KUHP: antarmuka Streamlit untuk pipeline RAG berbasis bukti.

Jalankan dari root repo (supaya path data/ yang relatif ikut benar):

    streamlit run app.py

Butuh server Ollama yang terjangkau (OLLAMA_BASE_URL di src/pre_retrieval.py) dengan model LLM_MODEL,
dan indeks di data/index/langchain/ (lihat indexing_langchain.ipynb).

Empat hasil yang ditampilkan berbeda (GenerationResult.status):
  jawab        jawaban + sitasi pasal (teks pasal bisa dibuka)
  abstain      bukti belum cukup: daftar pasal terkait, tanpa klaim yang gagal verifikasi
  klarifikasi  pertanyaan balik; jawaban pengguna berikutnya digabung dengan pertanyaan awal
  berhenti     di luar cakupan KUHP, atau nomor pasal tidak ada
"""
from __future__ import annotations

import html
import re
import sys
import time
import traceback
import uuid
from datetime import date
from pathlib import Path
from urllib.parse import quote

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:  # macOS: torch harus termuat sebelum faiss (lihat "Catatan macOS" di src/retrieval.py)
    import torch  # noqa: F401
except ImportError:
    pass

import streamlit as st

from generation import ask
from pre_retrieval import LLM_MODEL, OLLAMA_BASE_URL
from retrieval import load_resources

# ============================================================
# KONFIGURASI
# ============================================================

# Diteruskan ke ask(). Ganti dengan konfigurasi terbaik dari evaluasi retrieval-mu.
KONFIGURASI = dict(
    method="hybrid",
    top_k=5,
    use_reranker=True,
    use_rewriting=True,
    use_expansion=True,
    use_scope_gate=True,
)
VERIFY = True  # False = tanpa verifikasi bukti (hanya untuk perbandingan)

LABEL_LANGKAH = {
    "cari": "Mencari pasal yang relevan",
    "generate": "Menyusun jawaban dari pasal yang ditemukan",
    "verifikasi": "Memverifikasi jawaban terhadap teks pasal",
    "revisi": "Jawaban belum lolos verifikasi, menyusun ulang",
}
LABEL_TAHAP = {"cari": "Mencari pasal", "generate": "Menyusun jawaban", "verifikasi": "Memverifikasi bukti"}
NAMA_STATUS = {
    "jawab": "Dijawab dengan sitasi pasal",
    "abstain": "Abstain (bukti belum cukup)",
    "klarifikasi": "Meminta klarifikasi",
    "berhenti": "Berhenti (di luar cakupan atau pasal tidak ada)",
}


# ============================================================
# TEMA DESAIN: sidebar navy gelap · area utama putih · aksen biru
# ============================================================

NAMA_APLIKASI = "Chatbot KUHP"

# Kartu contoh di halaman awal: (judul, pertanyaan yang dikirim saat diklik)
KARTU = [
    ("Pencurian", "Apa hukuman untuk orang yang mencuri motor?"),
    ("Isi Pasal", "Apa isi pasal 476?"),
    ("Penganiayaan", "Apa ancaman pidana untuk penganiayaan yang menyebabkan luka berat?"),
    ("Penipuan", "Kapan suatu perbuatan dianggap penipuan?"),
]

# Ikon garis (Lucide, lisensi ISC), dipasang lewat CSS mask supaya warnanya bisa diatur
_IKON = {
    "scale": '<path d="M12 3v18"/><path d="m19 8 3 8a5 5 0 0 1-6 0zV7"/><path d="M3 7h1a17 17 0 0 0 8-2 17 17 0 0 0 8 2h1"/><path d="m5 8 3 8a5 5 0 0 1-6 0zV7"/><path d="M7 21h10"/>',
    "berkas": '<path d="M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z"/><path d="M14 2v5a1 1 0 0 0 1 1h5"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "buku": '<path d="M12 5v16"/><path d="M20.001 19A2 2 0 0 0 22 17V5a2 2 0 0 0-1.999-2L16 3.002A5 5 0 0 0 12 5a5 5 0 0 0-4-2H4a2 2 0 0 0-2 2v12a2 2 0 0 0 1.999 2H8a5 5 0 0 1 4 2 5 5 0 0 1 4-2z"/>',
    "perisai": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "obrolan": '<path d="M22 17a2 2 0 0 1-2 2H6.828a2 2 0 0 0-1.414.586l-2.202 2.202A.71.71 0 0 1 2 21.286V5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2z"/>',
    "kirim": '<path d="M10.03 15.76a3 3 0 0 0-1.8-1.8l-5.71-2.08a1 1 0 0 1 .1-1.8l17-7a1 1 0 0 1 1.3 1.3l-7 17a1 1 0 0 1-1.86-.04z"/><path d="M20.7 3.3 9.34 14.66"/>',
    "gerigi": '<path d="M9.671 4.136a2.34 2.34 0 0 1 4.659 0 2.34 2.34 0 0 0 3.319 1.915 2.34 2.34 0 0 1 2.33 4.033 2.34 2.34 0 0 0 0 3.831 2.34 2.34 0 0 1-2.33 4.033 2.34 2.34 0 0 0-3.319 1.915 2.34 2.34 0 0 1-4.659 0 2.34 2.34 0 0 0-3.32-1.915 2.34 2.34 0 0 1-2.33-4.033 2.34 2.34 0 0 0 0-3.831A2.34 2.34 0 0 1 6.35 6.051a2.34 2.34 0 0 0 3.319-1.915"/><circle cx="12" cy="12" r="3"/>',
    "menu": '<path d="M4 5h16"/><path d="M4 12h16"/><path d="M4 19h16"/>',
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
}


def _url_ikon(isi: str) -> str:
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
        f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{isi}</svg>"
    )
    return f'url("data:image/svg+xml,{quote(svg)}")'


_VARIABEL_IKON = "".join(f"--i-{nama}:{_url_ikon(isi)};" for nama, isi in _IKON.items())

TEMA_CSS = """
<style>
:root{
    __IKON__
    --biru:#2C5CF2;
    --biru-muda:#EFF6FF;
    --navy:#10172A;
    --navy-2:#1F283B;
    --teks:#1E293B;
    --teks-2:#475569;
    --teks-3:#64748B;
    --garis:#E2E8F0;
    --abu:#F3F3F5;
    --huruf:ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
}

/* ---------- Dasar (dipaksa terang, juga saat sistem memakai mode gelap) ---------- */
html, body, .stApp{ color-scheme:light; }
.stApp{ background:#fff; color:var(--teks); }
.stApp, .stApp :is(p, li, h1, h2, h3, h4, label, button, textarea, input, table, summary){
    font-family:var(--huruf);
}
.stApp :is(p, li, h1, h2, h3, h4, label){ color:var(--teks); }
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style:only-child),
[data-testid="stElementContainer"]:has(.tanda){ display:none; }
.stMainBlockContainer, [data-testid="stMainBlockContainer"]{
    max-width:800px;
    padding:78px 16px 2rem 16px;
}

/* Ikon: satu elemen kosong yang dipotong sesuai bentuk SVG */
.ikon{
    display:inline-block;
    background:currentColor;
    -webkit-mask:var(--bentuk) center / contain no-repeat;
    mask:var(--bentuk) center / contain no-repeat;
}
.ikon-scale{ --bentuk:var(--i-scale); }
.ikon-info{ --bentuk:var(--i-info); }

/* ---------- Bar atas ---------- */
[data-testid="stHeader"]{ background:transparent; height:61px; }
[data-testid="stDecoration"]{ display:none; }
/* header bawaan tembus klik (supaya tombol menu di bawahnya bisa ditekan), kecuali tombol miliknya sendiri */
[data-testid="stHeader"], [data-testid="stHeader"] div{ pointer-events:none; }
[data-testid="stHeader"] :is(button, a, [data-testid="stStatusWidget"]), [data-testid="stHeader"] :is(button, a) *{ pointer-events:auto; }
.st-key-bar_atas{
    position:fixed;
    top:0; right:0; left:256px;
    height:61px;
    z-index:999980;
    display:flex;
    flex-direction:row !important;
    flex-wrap:nowrap;
    align-items:center;
    gap:12px;
    padding:0 200px 0 16px;
    background:#fff;
    border-bottom:1px solid var(--garis);
}
.st-key-bar_atas > div{ width:auto !important; flex:0 0 auto; }
.st-key-bar_atas > div:last-child{ flex:1 1 auto; min-width:0; }
.st-key-tombol_menu button{
    width:36px; height:36px; min-height:36px; padding:0;
    border:none; background:transparent; border-radius:8px;
}
.st-key-tombol_menu button:hover{ background:var(--abu); }
.st-key-tombol_menu button > div{ display:none; }
.st-key-tombol_menu button::before{
    content:""; width:20px; height:20px; background:var(--teks);
    -webkit-mask:var(--i-menu) center / contain no-repeat; mask:var(--i-menu) center / contain no-repeat;
}
.st-key-bar_atas [data-testid="stMarkdownContainer"]{ margin:0; }
.judul-halaman{
    font-size:16px; font-weight:600; color:var(--teks);
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{ background:var(--navy); border:none; }
.stApp:not(:has([data-testid="stExpandSidebarButton"])) section[data-testid="stSidebar"]:not([aria-expanded="false"]){ width:256px !important; min-width:256px !important; max-width:256px !important; }
[data-testid="stSidebarResizeHandle"]{ display:none; }
[data-testid="stSidebarContent"]{ padding-left:0; padding-right:0; scrollbar-gutter:auto; }
[data-testid="stSidebarUserContent"]{ width:100%; padding:16px 16px 100px 16px; }
[data-testid="stSidebarUserContent"] > div{ width:100%; }
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.tanda){ display:none; }
[data-testid="stSidebar"] :is(p, span, div, strong){ color:#fff; }
[data-testid="stSidebar"] button{
    width:100%;
    border:none;
    border-radius:8px;
    background:transparent;
    justify-content:flex-start;
    text-align:left;
}
[data-testid="stSidebar"] button:hover{ background:var(--navy-2); }
[data-testid="stSidebar"] [class*="st-key-"]{ width:100%; }
[data-testid="stSidebar"] [data-testid="stButton"],
[data-testid="stSidebar"] [data-testid="stButton"] > div{ width:100%; }

/* Tombol konsultasi baru + garis pemisah di bawahnya */
.st-key-konsultasi_baru{
    border-bottom:1px solid var(--navy-2);
    margin:0 -16px;
    padding:0 16px 16px 16px;
    width:calc(100% + 32px) !important;
    max-width:none !important;
}
.st-key-konsultasi_baru button{ background:var(--navy-2); min-height:36px; gap:12px; padding:0 16px; }
.st-key-konsultasi_baru button:hover{ background:#2A354C; }
.st-key-konsultasi_baru button::before{
    content:""; flex:0 0 16px; height:16px; background:#fff;
    -webkit-mask:var(--i-plus) center / contain no-repeat; mask:var(--i-plus) center / contain no-repeat;
}
.st-key-konsultasi_baru button > div, .st-key-konsultasi_baru button > div > span{ flex:0 0 auto !important; justify-content:flex-start !important; }
.st-key-konsultasi_baru p{ font-size:14px; font-weight:500; }

/* Daftar riwayat: ikon obrolan, judul, tanggal */
.st-key-daftar_riwayat{ gap:4px; margin:0 -4px; width:calc(100% + 8px) !important; max-width:none !important; }
.st-key-daftar_riwayat button{ align-items:center; gap:12px; padding:8px 8px; min-height:56px; }
.st-key-daftar_riwayat button::before{
    content:""; flex:0 0 16px; height:16px; background:#94A3B8;
    -webkit-mask:var(--i-obrolan) center / contain no-repeat; mask:var(--i-obrolan) center / contain no-repeat;
}
.st-key-daftar_riwayat button > div{ min-width:0; flex:1; justify-content:flex-start; }
.st-key-daftar_riwayat button > div > span{ min-width:0; justify-content:flex-start; }
.st-key-daftar_riwayat button [data-testid="stMarkdownContainer"]{ min-width:0; width:100%; }
.st-key-daftar_riwayat button p{ font-size:12px; line-height:18px; color:#94A3B8; text-align:left; white-space:nowrap; }
.st-key-daftar_riwayat button strong{
    display:block; font-size:14px; line-height:20px; font-weight:600;
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
}
[class*="st-key-aktif_"] button{ background:var(--navy-2); }

/* Kaki sidebar: identitas aplikasi + tombol info */
.st-key-kaki_sidebar{
    position:fixed;
    left:0; bottom:0;
    width:256px !important;
    height:85px;
    display:flex;
    flex-direction:row !important;
    flex-wrap:nowrap;
    align-items:center;
    justify-content:space-between;
    padding:0 16px 0 28px;
    background:var(--navy);
    border-top:1px solid var(--navy-2);
}
.st-key-kaki_sidebar > div{ width:auto !important; flex:0 0 auto; }
.merek{ display:flex; align-items:center; gap:12px; }
.merek .bulat{ width:32px; height:32px; border-radius:50%; background:var(--biru); display:flex; align-items:center; justify-content:center; }
.merek .bulat .ikon{ width:16px; height:16px; }
.merek .nama{ font-size:14px; font-weight:600; line-height:18px; }
.merek .peran{ font-size:12px; line-height:16px; color:#94A3B8 !important; }
.st-key-kaki_sidebar [data-testid="stPopover"] button{ width:32px; height:32px; min-height:32px; padding:0; justify-content:center; }
.st-key-kaki_sidebar [data-testid="stPopover"] button > div{ display:none; }
.st-key-kaki_sidebar [data-testid="stPopover"] button::before{
    content:""; width:16px; height:16px; background:#CBD5E1;
    -webkit-mask:var(--i-gerigi) center / contain no-repeat; mask:var(--i-gerigi) center / contain no-repeat;
}
[data-testid="stPopoverBody"]{ background:#fff !important; border:1px solid var(--garis); }
[data-testid="stPopoverBody"] :is(p, strong, li){ color:var(--teks) !important; font-size:13px; }

/* ---------- Halaman awal ---------- */
.st-key-halaman_awal{ gap:16px; }
.hero{ text-align:center; padding-bottom:32px; }
.hero .logo{
    width:64px; height:64px; margin:0 auto 16px auto; border-radius:12px;
    background:var(--biru); color:#fff; display:flex; align-items:center; justify-content:center;
}
.hero .logo .ikon{ width:32px; height:32px; }
.hero .judul{ font-size:36px; line-height:40px; font-weight:700; color:var(--teks); margin-bottom:16px; }
.hero .sub{ font-size:18px; line-height:28px; color:var(--teks-2); max-width:720px; margin:0 auto; }

[class*="st-key-kartu_"], [class*="st-key-kartu_"] [data-testid="stButton"],
[class*="st-key-kartu_"] [data-testid="stButton"] > div{ width:100%; }
[class*="st-key-kartu_"] button{
    width:100%; min-height:102px; height:100%;
    line-height:20px;
    display:flex; align-items:flex-start; justify-content:flex-start; gap:16px;
    padding:16px; text-align:left;
    background:#fff; border:1px solid var(--garis); border-radius:12px;
}
[class*="st-key-kartu_"] button:hover{ border-color:var(--biru); background:#fff; box-shadow:0 2px 10px rgba(44,92,242,.10); }
[class*="st-key-kartu_"] button::before{
    content:""; flex:0 0 40px; height:40px; border-radius:8px;
    background:var(--bentuk) center / 20px 20px no-repeat, var(--biru-muda);
}
/* Ikon kartu berwarna biru: SVG diberi warna langsung */
.st-key-kartu_0{ --bentuk:__K0__; }
.st-key-kartu_1{ --bentuk:__K1__; }
.st-key-kartu_2{ --bentuk:__K2__; }
.st-key-kartu_3{ --bentuk:__K3__; }
[class*="st-key-kartu_"] button > div{ flex:1; min-width:0; justify-content:flex-start; }
[class*="st-key-kartu_"] button > div > span{ justify-content:flex-start; }
[class*="st-key-kartu_"] button :is(div, span, p){ white-space:normal; overflow:visible; text-overflow:clip; }
[class*="st-key-kartu_"] button :is(div, span, p){ line-height:20px; }
[class*="st-key-kartu_"] button p{ margin:0; font-size:14px; color:var(--teks-2); text-align:left; }
[class*="st-key-kartu_"] button strong{ display:block; font-size:16px; line-height:24px; font-weight:600; color:var(--teks); margin-bottom:4px; }

.disclaimer{
    display:flex; gap:12px; margin-top:16px; padding:16px 24px 16px 17px;
    background:#FFFBEB; border:1px solid #FDE68A; border-radius:12px;
    font-size:14px; line-height:20px; color:#92400E;
}
.disclaimer .ikon{ flex:0 0 20px; height:20px; margin-top:2px; color:#D97706; }
.disclaimer b{ color:#92400E; }

/* ---------- Gelembung chat ---------- */
[data-testid="stChatMessage"]{ background:transparent; padding:0; gap:12px; margin-bottom:8px; }
[data-testid="stChatMessageAvatarAssistant"]{
    width:32px; height:32px; border-radius:8px; background:var(--biru); position:relative;
}
[data-testid="stChatMessageAvatarAssistant"] > *{ display:none; }
[data-testid="stChatMessageAvatarAssistant"]::after{
    content:""; position:absolute; inset:8px; background:#fff;
    -webkit-mask:var(--i-scale) center / contain no-repeat; mask:var(--i-scale) center / contain no-repeat;
}
[data-testid="stChatMessageContent"]{
    background:#fff; border:1px solid var(--garis); border-radius:12px;
    padding:14px 18px; font-size:15px; line-height:1.6;
}
[data-testid="stChatMessageAvatarUser"]{ display:none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){ flex-direction:row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{
    flex:0 1 auto; width:auto; max-width:78%; background:var(--biru); border-color:var(--biru);
    margin:0 0 0 auto;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p{ color:#fff; }

/* ---------- Kotak pesan (abstain, klarifikasi, berhenti, galat) ---------- */
[data-testid="stAlert"] :is([data-testid="stAlertContainer"], [data-baseweb="notification"]){
    background:#FFFBEB; border:1px solid #FDE68A; border-radius:12px;
}
[data-testid="stAlert"] :is(p, li, code){ color:#92400E; font-size:14px; }
[data-testid="stElementContainer"]:has(.tanda-klarifikasi) + [data-testid="stElementContainer"] [data-testid="stAlert"] :is([data-testid="stAlertContainer"], [data-baseweb="notification"]){
    background:var(--biru-muda); border-color:#BFDBFE;
}
[data-testid="stElementContainer"]:has(.tanda-klarifikasi) + [data-testid="stElementContainer"] [data-testid="stAlert"] p{ color:#1E3A8A; }
[data-testid="stElementContainer"]:has(.tanda-berhenti, .tanda-galat) + [data-testid="stElementContainer"] [data-testid="stAlert"] :is([data-testid="stAlertContainer"], [data-baseweb="notification"]){
    background:#FEF2F2; border-color:#FECACA;
}
[data-testid="stElementContainer"]:has(.tanda-berhenti, .tanda-galat) + [data-testid="stElementContainer"] [data-testid="stAlert"] :is(p, code){ color:#991B1B; }

/* ---------- Dasar hukum, Detail Proses, status, tabel, kode, tombol ---------- */
.detail-label{
    font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
    color:var(--biru); margin:.6rem 0 .25rem 0;
}
:is([data-testid="stExpander"], [data-testid="stStatus"]) details{
    background:#fff; border:1px solid var(--garis); border-radius:8px;
}
:is([data-testid="stExpander"], [data-testid="stStatus"]) summary{ background:#fff; color:var(--teks); font-size:14px; }
:is([data-testid="stExpander"], [data-testid="stStatus"]) summary:hover{ background:#F8FAFC; }
[data-testid="stTable"] table{ font-size:13px; color:var(--teks); }
[data-testid="stTable"] :is(th, td){ color:var(--teks); border-color:var(--garis); }
[data-testid="stTable"] th{ background:#F8FAFC; }
.stApp [data-testid="stCode"] :is(pre, code){ background:#F8FAFC; color:var(--teks); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{ color:var(--teks-3); opacity:1; }
[data-testid="stExpander"] :is(summary, [data-testid="stExpanderDetails"]), [data-testid="stTable"] :is(div, table, tr, th, td){ border-color:var(--garis) !important; }
[data-testid="stChatMessage"] .stButton button{ background:#fff; border:1px solid var(--garis); border-radius:8px; color:var(--teks); }
[data-testid="stChatMessage"] .stButton button:hover{ border-color:var(--biru); }

/* ---------- Kolom input ---------- */
[data-testid="stBottom"]{ background:#fff; border-top:1px solid var(--garis); }
[data-testid="stBottom"] > div{ background:#fff; }
[data-testid="stBottomBlockContainer"]{ max-width:896px; padding:16px 16px 17px 16px; }
[data-testid="stBottomBlockContainer"]::after{
    content:"Ini asisten AI. Selalu verifikasi informasi hukum dengan advokat.";
    display:block; margin-top:8px; font-family:var(--huruf); font-size:12px; line-height:16px; color:var(--teks-3);
}
/* Kotak abu-abu setinggi 60px, tombol kirim berdiri sendiri di kanannya */
[data-testid="stChatInput"]{
    position:relative; width:calc(100% - 72px); min-height:60px;
    display:flex; align-items:center;
    background:var(--abu); border-radius:8px;
}
[data-testid="stChatInput"]:focus-within{ box-shadow:0 0 0 2px rgba(44,92,242,.35); }
[data-testid="stChatInput"] > div{ width:100%; background:transparent !important; border:none !important; box-shadow:none !important; }
[data-testid="stChatInput"] :is(div, textarea){ background-color:transparent !important; }
[data-testid="stChatInput"] div:has([data-testid="stChatInputSubmitButton"]){ position:static !important; overflow:visible !important; }
[data-testid="stChatInput"] textarea{ color:var(--teks); -webkit-text-fill-color:var(--teks); caret-color:var(--teks); font-size:16px; }
[data-testid="stChatInput"] textarea::placeholder{ color:#717182; -webkit-text-fill-color:#717182; }
[data-testid="stChatInputSubmitButton"]{
    position:absolute !important; right:-72px; bottom:0;
    width:60px !important; height:60px !important; border-radius:8px !important;
    background:var(--biru) !important; border:none;
}
[data-testid="stChatInputSubmitButton"]:disabled{ background:#818088 !important; }
[data-testid="stChatInputSubmitButton"] > *{ display:none !important; }
[data-testid="stChatInputSubmitButton"]::after{
    content:""; display:block; margin:auto; width:20px; height:20px; background:#fff;
    -webkit-mask:var(--i-kirim) center / contain no-repeat; mask:var(--i-kirim) center / contain no-repeat;
}

/* ---------- Layar sempit: sidebar memakai tombol bawaan Streamlit ---------- */
@media (min-width:769px){
    [data-testid="stSidebarHeader"]{ display:none; }
    /* sidebar ditutup lewat tombol bawaan: beri tempat untuk tombol buka bawaan */
    .stApp:has([data-testid="stExpandSidebarButton"], section[data-testid="stSidebar"][aria-expanded="false"]) .st-key-bar_atas{ left:0; padding-left:64px; }
    .stApp:has([data-testid="stExpandSidebarButton"], section[data-testid="stSidebar"][aria-expanded="false"]) .st-key-tombol_menu{ display:none; }
}
@media (max-width:768px){
    .st-key-bar_atas{ left:0; padding-left:64px; padding-right:110px; }
    .st-key-tombol_menu{ display:none; }
    .hero .judul{ font-size:28px; line-height:34px; }
    .hero .sub{ font-size:16px; line-height:24px; }
}
</style>
"""

# Ikon kartu dibuat terpisah karena warnanya ditanam di SVG
for _i, _nama in enumerate(("berkas", "buku", "perisai", "info")):
    TEMA_CSS = TEMA_CSS.replace(f"__K{_i}__", _url_ikon(_IKON[_nama]).replace("stroke%3D%27black%27", "stroke%3D%27%232C5CF2%27"))
TEMA_CSS = TEMA_CSS.replace("__IKON__", _VARIABEL_IKON)


# ============================================================
# HELPER TAMPILAN
# ============================================================

def tanda(kelas: str) -> None:
    """Penanda tak terlihat: CSS memakainya untuk mewarnai kotak pesan tepat sesudahnya."""
    st.markdown(f'<span class="tanda tanda-{kelas}"></span>', unsafe_allow_html=True)


def label_detail(teks: str) -> None:
    """Judul bagian kecil bergaya huruf kapital (pengganti teks tebal)."""
    st.markdown(f'<div class="detail-label">{teks}</div>', unsafe_allow_html=True)


def teks_pasal(doc) -> str:
    """Isi pasal untuk ditampilkan: tanpa judul "Pasal N" di awal, baris (ayat) dipertahankan."""
    teks = re.sub(r"^\s*Pasal\s+\d+\s*", "", doc.page_content).strip()
    for karakter in ("*", "_", "$", "`"):  # jangan dibaca sebagai markdown / LaTeX
        teks = teks.replace(karakter, "\\" + karakter)
    return teks.replace("\n", "  \n")


def judul_bab(doc) -> str:
    """'BAB XXIV - TINDAK PIDANA PENCURIAN' -> 'Tindak pidana pencurian'. Kosong kalau tidak ada."""
    bab = doc.metadata.get("bab") or ""
    return bab.split(" - ", 1)[-1].strip().capitalize() if bab else ""


def rincian_waktu(waktu: list[tuple[str, float]], selesai: float) -> list[dict]:
    """[(tahap, waktu mulai)] -> baris tabel (tahap, lama). Tahap sesudah 'revisi' diberi nomor percobaan."""
    baris, percobaan = [], 1
    for i, (nama, mulai) in enumerate(waktu):
        if nama == "revisi":
            percobaan += 1
            continue
        akhir = waktu[i + 1][1] if i + 1 < len(waktu) else selesai
        label = LABEL_TAHAP[nama] + (f" (percobaan {percobaan})" if percobaan > 1 else "")
        baris.append({"Tahap": label, "Waktu (detik)": f"{akhir - mulai:.1f}"})
    return baris


def tampilkan_sitasi(h) -> None:
    """Dasar hukum: tiap pasal yang disitasi jawaban, dengan teks pasalnya."""
    if not h.cited_pasal:
        return
    per_nomor = {}
    for d in h.context_docs:
        try:
            per_nomor[int(d.metadata.get("pasal", d.id))] = d
        except (TypeError, ValueError):
            pass
    label_detail("Dasar hukum")
    for nomor in h.cited_pasal:
        doc = per_nomor.get(nomor)
        bab = judul_bab(doc) if doc else ""
        with st.expander(f"Pasal {nomor}" + (f"  ·  {bab}" if bab else "")):
            if doc:
                st.markdown(teks_pasal(doc))
            else:
                st.caption("Teks pasal tidak tersedia di konteks.")


def tampilkan_detail(pesan: dict) -> None:
    """Detail Proses (tertutup secara bawaan): status, percobaan, verifikasi, waktu, pasal hasil retrieval."""
    h, v = pesan["hasil"], pesan["hasil"].verification
    with st.expander("Detail Proses"):
        st.markdown(f"**Hasil:** {NAMA_STATUS.get(h.status, h.status)}")
        if pesan["diproses"] != pesan["asli"]:
            st.markdown(f"**Pertanyaan yang diproses:** {pesan['diproses']}")
        if v.raw:  # raw kosong = verifikasi tidak dijalankan (klarifikasi, berhenti, verify=False)
            st.markdown(f"**Percobaan menyusun jawaban:** {h.attempts}  \n**Verdict verifikator:** {v.supported}")
        if v.unsupported_claims:
            label_detail("Klaim yang ditolak verifikasi")
            for klaim in v.unsupported_claims:
                st.markdown(f"- {klaim}")
        if pesan["waktu"]:
            label_detail("Waktu per tahap")
            st.table(pesan["waktu"])
        if h.context_docs:
            disitasi = set(h.cited_pasal)
            baris = []
            for d in h.context_docs:
                skor = d.metadata.get("score")
                baris.append({
                    "Pasal": str(d.metadata.get("pasal", d.id)),
                    "Skor": f"{skor:.4f}" if isinstance(skor, (int, float)) else "-",
                    "Disitasi": "ya" if d.metadata.get("pasal") in disitasi else "tidak",
                })
            label_detail("Pasal hasil retrieval")
            st.table(baris)
        if v.raw:
            label_detail("Keluaran verifikator")
            st.code(v.raw, language=None)


_TANDA_KONEKSI = ("ConnectError", "ConnectionError", "ConnectionRefused", "ConnectTimeout", "Max retries")


def pesan_galat(galat: str) -> str:
    """Pesan untuk pengguna: baris terakhir traceback (penyebab sebenarnya), plus saran Ollama
    hanya kalau galatnya memang soal koneksi."""
    baris = [b.strip() for b in galat.strip().splitlines() if b.strip()]
    penyebab = (baris[-1] if baris else "galat tidak diketahui").replace("`", "'")
    teks = f"Pertanyaan tidak dapat diproses.\n\n`{penyebab}`"
    if any(t in galat for t in _TANDA_KONEKSI):
        teks += (
            f"\n\nServer Ollama di `{OLLAMA_BASE_URL}` tidak terjangkau. Pastikan server berjalan "
            f"dan model `{LLM_MODEL}` tersedia, lalu coba lagi."
        )
    return teks


def tampilkan_balasan(pesan: dict, indeks: int, terakhir: bool) -> None:
    if pesan.get("galat"):
        tanda("galat")
        st.error(pesan_galat(pesan["galat"]))
        with st.expander("Detail galat"):
            st.code(pesan["galat"], language=None)
        return

    h = pesan["hasil"]
    if h.status == "jawab":
        st.markdown(h.answer)
        tampilkan_sitasi(h)
    elif h.status == "abstain":
        tanda("abstain")
        st.warning(h.answer)
    else:  # klarifikasi, berhenti
        tanda(h.status)
        st.info(h.answer)
        if h.status == "klarifikasi" and terakhir and konsultasi_aktif()["klarifikasi_untuk"]:
            st.caption("Jawaban kamu berikutnya digabung dengan pertanyaan sebelumnya.")
            st.button(
                "Ganti dengan pertanyaan baru",
                key=f"baru_{st.session_state.id_konsultasi_aktif}_{indeks}",
                on_click=lambda: konsultasi_aktif().update(klarifikasi_untuk=None),
            )
    tampilkan_detail(pesan)


# ============================================================
# PEMROSESAN
# ============================================================

@st.cache_resource(show_spinner="Memuat data pasal dan indeks...")
def muat_resources():
    return load_resources()


def proses(pertanyaan: str, asli: str, res) -> dict:
    """Jalankan ask() dengan indikator langkah. Mengembalikan pesan asisten untuk disimpan di riwayat."""
    waktu: list[tuple[str, float]] = []
    status = st.status("Memproses pertanyaan", expanded=True)

    def on_step(nama: str) -> None:
        waktu.append((nama, time.perf_counter()))
        # expanded=True wajib diulang: update() tanpa expanded menghapus status "terbuka" (kotak langkah menutup)
        status.update(label=LABEL_LANGKAH[nama], expanded=True)
        status.write(LABEL_LANGKAH[nama])

    mulai = time.perf_counter()
    try:
        hasil = ask(pertanyaan, res=res, verify=VERIFY, on_step=on_step, **KONFIGURASI)
    except Exception:  # noqa: BLE001  (Ollama tidak terjangkau, model tidak ada, dsb.)
        status.update(label="Gagal memproses pertanyaan", state="error", expanded=False)
        return {"peran": "assistant", "galat": traceback.format_exc(), "diproses": pertanyaan, "asli": asli}
    selesai = time.perf_counter()
    status.update(label=f"Selesai dalam {selesai - mulai:.0f} detik", state="complete", expanded=False)
    return {
        "peran": "assistant",
        "hasil": hasil,
        "diproses": pertanyaan,
        "asli": asli,
        "waktu": rincian_waktu(waktu, selesai),
    }


# ============================================================
# RIWAYAT KONSULTASI (sidebar)
# ============================================================

JUDUL_BARU = "Konsultasi Baru"


def buat_konsultasi() -> None:
    """Buat konsultasi kosong dan jadikan aktif. Tiap konsultasi punya riwayat dan klarifikasinya sendiri."""
    id_baru = str(uuid.uuid4())
    st.session_state.semua_konsultasi[id_baru] = {
        "judul": JUDUL_BARU,
        "riwayat": [],
        "klarifikasi_untuk": None,  # pertanyaan awal yang menunggu klarifikasi
        "dibuat": date.today(),
    }
    st.session_state.id_konsultasi_aktif = id_baru


def konsultasi_aktif() -> dict:
    """Konsultasi yang sedang dibuka (dibuat otomatis kalau belum ada)."""
    if "semua_konsultasi" not in st.session_state:
        st.session_state.semua_konsultasi = {}
    if "id_konsultasi_aktif" not in st.session_state:
        buat_konsultasi()
    return st.session_state.semua_konsultasi[st.session_state.id_konsultasi_aktif]


# ============================================================
# HALAMAN
# ============================================================

BULAN = ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des")


def label_tanggal(tanggal: date) -> str:
    selisih = (date.today() - tanggal).days
    if selisih <= 0:
        return "Hari ini"
    return "Kemarin" if selisih == 1 else f"{tanggal.day} {BULAN[tanggal.month - 1]}"


def aman_markdown(teks: str) -> str:
    """Judul dari pengguna dipakai sebagai label tombol: jangan dibaca sebagai markdown."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$:])", r"\\\1", " ".join(teks.split()))


def ikon(nama: str) -> str:
    return f'<span class="ikon ikon-{nama}"></span>'


st.set_page_config(page_title=NAMA_APLIKASI, page_icon="⚖️", layout="centered", initial_sidebar_state="expanded")
st.markdown(TEMA_CSS, unsafe_allow_html=True)

konsultasi = konsultasi_aktif()
st.session_state.setdefault("sidebar_terbuka", True)

try:
    res = muat_resources()
except Exception as e:  # noqa: BLE001
    st.error(
        "Data pasal atau indeks tidak bisa dimuat. Pastikan indeks sudah dibuat (indexing_langchain.ipynb) "
        "dan app dijalankan dari root repo."
    )
    st.exception(e)
    st.stop()

riwayat: list[dict] = konsultasi["riwayat"]

# Input dibaca lebih dulu supaya sidebar, judul, dan halaman awal langsung mengikuti pertanyaan baru
teks = st.chat_input("Ajukan pertanyaan hukum...") or st.session_state.pop("pertanyaan_kartu", None)
if teks:
    awal = konsultasi["klarifikasi_untuk"]
    diproses = f"{awal} {teks}" if awal else teks
    if konsultasi["judul"] == JUDUL_BARU:  # judul riwayat diambil dari pertanyaan pertama
        konsultasi["judul"] = (teks[:38] + "…") if len(teks) > 38 else teks
    riwayat.append({"peran": "user", "teks": teks})

with st.sidebar:
    if st.button("Konsultasi Baru", key="konsultasi_baru"):
        if konsultasi["riwayat"]:  # konsultasi yang masih kosong tidak perlu digandakan
            buat_konsultasi()
        st.rerun()

    with st.container(key="daftar_riwayat"):
        # Terbaru lebih dulu; konsultasi yang belum berisi pertanyaan tidak ditampilkan
        for id_k, k in reversed(list(st.session_state.semua_konsultasi.items())):
            if not k["riwayat"]:
                continue
            awalan = "aktif" if id_k == st.session_state.id_konsultasi_aktif else "riwayat"
            label = f"**{aman_markdown(k['judul'])}** {label_tanggal(k.get('dibuat', date.today()))}"
            if st.button(label, key=f"{awalan}_{id_k}"):
                st.session_state.id_konsultasi_aktif = id_k
                st.rerun()

    with st.container(key="kaki_sidebar"):
        st.markdown(
            f'<div class="merek"><div class="bulat">{ikon("scale")}</div>'
            f'<div><div class="nama">{NAMA_APLIKASI}</div><div class="peran">Asisten Hukum</div></div></div>',
            unsafe_allow_html=True,
        )
        with st.popover("Info sistem"):
            st.markdown(
                f"**Model:** {LLM_MODEL}  \n"
                f"**Retrieval:** {KONFIGURASI['method']}, top {KONFIGURASI['top_k']}  \n"
                f"**Reranker:** {'aktif' if KONFIGURASI['use_reranker'] else 'nonaktif'}  \n"
                f"**Verifikasi bukti:** {'aktif' if VERIFY else 'nonaktif'}"
            )

with st.container(key="bar_atas"):
    st.button(
        "Menu",
        key="tombol_menu",
        on_click=lambda: st.session_state.update(sidebar_terbuka=not st.session_state.sidebar_terbuka),
    )
    judul = "Konsultasi Baru" if konsultasi["judul"] == JUDUL_BARU else konsultasi["judul"]
    gaya = ""
    if not st.session_state.sidebar_terbuka:
        gaya = (
            "<style>@media (min-width:769px){[data-testid='stSidebar']{display:none}"
            ".st-key-bar_atas{left:0 !important}"
            "[data-testid='stSidebarCollapsedControl']{display:none !important}}</style>"
        )
    st.markdown(f'<div class="judul-halaman">{html.escape(judul)}</div>{gaya}', unsafe_allow_html=True)

halaman_awal = st.empty()  # satu tempat tetap, supaya kartu langsung hilang saat pertanyaan diproses
if not riwayat:
    with halaman_awal.container(key="halaman_awal"):
        st.markdown(
            f'<div class="hero"><div class="logo">{ikon("scale")}</div>'
            f'<div class="judul">{NAMA_APLIKASI}</div>'
            '<div class="sub">Teman riset hukum pidana berbasis AI. Ajukan pertanyaan, dapatkan jawaban '
            "bersitasi pasal, dan telusuri KUHP (UU No. 1 Tahun 2023).</div></div>",
            unsafe_allow_html=True,
        )
        for baris in (0, 2):
            for i, kolom in zip((baris, baris + 1), st.columns(2)):
                judul_kartu, tanya = KARTU[i]
                kolom.button(
                    f"**{judul_kartu}** {tanya}",
                    key=f"kartu_{i}",
                    on_click=lambda t=tanya: st.session_state.update(pertanyaan_kartu=t),
                )
        st.markdown(
            f'<div class="disclaimer">{ikon("info")}<div><b>Disclaimer:</b> Asisten AI ini hanya memberikan '
            "informasi hukum berdasarkan teks KUHP dan bukan nasihat hukum. Untuk kasus yang spesifik, "
            "konsultasikan dengan advokat.</div></div>",
            unsafe_allow_html=True,
        )

for i, pesan in enumerate(riwayat):
    with st.chat_message(pesan["peran"]):
        if pesan["peran"] == "user":
            st.markdown(pesan["teks"])
        else:
            tampilkan_balasan(pesan, i, terakhir=(i == len(riwayat) - 1))

if teks:
    with st.chat_message("assistant"):
        balasan = proses(diproses, teks, res)
    riwayat.append(balasan)
    hasil = balasan.get("hasil")
    konsultasi["klarifikasi_untuk"] = diproses if hasil and hasil.status == "klarifikasi" else None
    st.rerun()