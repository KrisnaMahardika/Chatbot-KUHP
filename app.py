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

import re
import sys
import time
import traceback
import uuid
from pathlib import Path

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
# TEMA DESAIN: "Hukum" (Navy · Emas · Kertas Ivory)
# ============================================================

TEMA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Lora:ital,wght@0,400;0,500;0,600;1,400&family=Inter:wght@400;500;600&display=swap');

:root{
    --navy-950:#0B1626;
    --navy-900:#12213D;
    --navy-800:#1B2E52;
    --gold:#B8964F;
    --gold-light:#D9C08A;
    --ivory:#F6F3EA;
    --paper:#FDFBF5;
    --burgundy:#6E2A33;
    --ink:#242527;
    --hairline:#E1D6B8;
}

/* ---------- Dasar ---------- */
html, body, .stApp, [data-testid="stMarkdownContainer"]{
    font-family:'Lora', serif;
}
html, body{
    color:var(--ink);
}
.stApp{
    background:var(--ivory);
}
.stApp :is(p, li, h1, h2, h3, h4, label){
    color:var(--ink);
}
[data-testid="stHeader"]{
    background:transparent;
}
[data-testid="stBottom"] > div{
    background:var(--ivory);
}
/* Jangan timpa font ikon Material Symbols (mis. panah expander),
   kalau tidak teksnya akan muncul mentah seperti "keyboard_double_arrow_left" */
[data-testid="stIconMaterial"],
span[class*="material-symbols"],
span[class*="material-icons"]{
    font-family:'Material Symbols Outlined', 'Material Symbols Rounded', 'Material Icons' !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{
    background:linear-gradient(180deg, var(--navy-950) 0%, var(--navy-900) 100%);
    border-right:1px solid var(--gold);
}
[data-testid="stSidebar"] *{
    color:var(--ivory) !important;
    font-family:'Inter', sans-serif;
}
[data-testid="stSidebar"] [data-testid="stIconMaterial"],
[data-testid="stSidebar"] span[class*="material-symbols"],
[data-testid="stSidebar"] span[class*="material-icons"]{
    font-family:'Material Symbols Outlined', 'Material Symbols Rounded', 'Material Icons' !important;
    color:var(--gold-light) !important;
}
.sidebar-emblem{
    text-align:center;
    padding:1.1rem 0 0.6rem 0;
}
.sidebar-emblem .mark{
    font-size:2.1rem;
    display:block;
    filter:drop-shadow(0 0 6px rgba(184,150,79,0.45));
}
.sidebar-emblem .title{
    font-family:'Playfair Display', serif;
    font-weight:700;
    font-size:1.02rem;
    letter-spacing:.03em;
    margin-top:.25rem;
    color:var(--gold-light) !important;
}
.sidebar-emblem .subtitle{
    font-size:.68rem;
    letter-spacing:.14em;
    text-transform:uppercase;
    color:#9DAAC4 !important;
}
.sidebar-divider{
    border:none;
    border-top:1px solid rgba(184,150,79,0.35);
    margin:.9rem 0 .7rem 0;
}
.sidebar-section-label{
    font-size:.7rem;
    letter-spacing:.14em;
    text-transform:uppercase;
    color:#9DAAC4 !important;
    margin:0 0 .4rem .1rem;
    font-family:'Inter', sans-serif;
}
[data-testid="stSidebar"] .stButton button{
    background:transparent;
    border:1px solid rgba(184,150,79,0.4);
    border-radius:6px;
    justify-content:flex-start;
    text-align:left;
    font-size:.82rem;
    padding:.5rem .7rem;
    width:100%;
    transition:all .15s ease;
}
[data-testid="stSidebar"] .stButton button p{
    color:var(--ivory) !important;
    text-align:left;
}
[data-testid="stSidebar"] .stButton button:hover{
    background:rgba(184,150,79,0.15);
    border-color:var(--gold);
}
[data-testid="stSidebar"] .stButton button:hover p{
    color:var(--gold-light) !important;
}
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda-baru) + :is([data-testid="stElementContainer"], [data-testid="element-container"]) button{
    background:var(--gold) !important;
    border:none !important;
}
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda-baru) + :is([data-testid="stElementContainer"], [data-testid="element-container"]) button p{
    color:var(--navy-950) !important;
    font-weight:600;
}
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda-baru) + :is([data-testid="stElementContainer"], [data-testid="element-container"]) button:hover{
    background:var(--gold-light) !important;
}
.history-empty{
    font-size:.78rem;
    color:#7C89A6 !important;
    font-style:italic;
    padding:.3rem .1rem;
}

/* ---------- Header ---------- */
.legal-header{
    text-align:center;
    padding:1.4rem 0 .6rem 0;
}
.legal-header .mark{
    font-size:2.4rem;
}
.legal-header h1{
    font-family:'Playfair Display', serif;
    font-weight:800;
    font-size:2.1rem;
    color:var(--navy-900) !important;
    margin:.2rem 0 .15rem 0;
    padding:0;
}
.legal-header p{
    font-family:'Lora', serif;
    font-style:italic;
    color:#5B5F6A !important;
    font-size:.95rem;
    margin:0;
}
.gold-rule{
    width:120px;
    height:3px;
    margin:.8rem auto 1.4rem auto;
    background:linear-gradient(90deg, transparent, var(--gold), transparent);
}
.empty-state{
    text-align:center;
    padding:2.2rem 1rem;
    color:#8B8F98;
}
.empty-state .ikon{
    font-size:1.8rem;
}
.empty-state .teks{
    font-family:'Lora', serif;
    font-style:italic;
    margin-top:.4rem;
}

/* ---------- Gelembung chat ---------- */
[data-testid="stChatMessage"]{
    background:transparent !important;
    padding:0 !important;
    margin:.9rem 0;
    gap:0 !important;
}
:is([data-testid^="stChatMessageAvatar"], [data-testid^="chatAvatarIcon"]){
    display:none !important;
}
/* Jawaban (bawaan): kertas dengan garis emas di kiri dan segel § */
[data-testid="stChatMessageContent"]{
    position:relative;
    padding:.85rem 1.1rem;
    line-height:1.55;
    font-size:.96rem;
    color:var(--ink);
    background:var(--paper);
    border:1px solid var(--hairline);
    border-left:4px solid var(--gold);
    border-radius:2px 10px 10px 10px;
}
[data-testid="stChatMessageContent"]::before{
    content:"Jawaban";
    display:block;
    font-family:'Inter', sans-serif;
    font-size:.66rem;
    letter-spacing:.12em;
    text-transform:uppercase;
    opacity:.65;
    margin-bottom:.35rem;
}
[data-testid="stChatMessageContent"]::after{
    content:"§";
    position:absolute;
    top:-12px;
    right:-10px;
    width:30px;
    height:30px;
    border-radius:50%;
    background:var(--gold);
    color:var(--navy-950);
    display:flex;
    align-items:center;
    justify-content:center;
    font-family:'Playfair Display', serif;
    font-weight:800;
    font-size:.95rem;
    box-shadow:0 2px 5px rgba(0,0,0,0.25);
}
/* Pertanyaan pengguna: navy, rata kanan */
[data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])){
    flex-direction:row-reverse;
}
[data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) [data-testid="stChatMessageContent"]{
    flex:0 1 auto;
    width:auto;
    max-width:78%;
    background:var(--navy-900);
    border:none;
    border-radius:10px 10px 2px 10px;
    color:var(--ivory);
}
[data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) [data-testid="stChatMessageContent"]::before{
    content:"Pertanyaan";
}
[data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) [data-testid="stChatMessageContent"]::after{
    display:none;
}
[data-testid="stChatMessage"]:has(:is([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"])) [data-testid="stChatMessageContent"] :is(p, li, [data-testid="stMarkdownContainer"]){
    color:var(--ivory) !important;
}

/* ---------- Kotak pesan (abstain, klarifikasi, berhenti, galat) ---------- */
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda){
    display:none;
}
[data-testid="stAlert"] [data-baseweb="notification"]{
    background:var(--paper) !important;
    border:1px solid var(--hairline) !important;
    border-left:4px solid var(--gold) !important;
    border-radius:2px 10px 10px 10px !important;
    color:var(--ink) !important;
}
[data-testid="stAlert"] p{
    color:inherit !important;
    font-size:.92rem;
}
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda-klarifikasi) + :is([data-testid="stElementContainer"], [data-testid="element-container"]) [data-baseweb="notification"]{
    border-left-color:var(--navy-800) !important;
}
:is([data-testid="stElementContainer"], [data-testid="element-container"]):has(.tanda-berhenti, .tanda-galat) + :is([data-testid="stElementContainer"], [data-testid="element-container"]) [data-baseweb="notification"]{
    background:#FBEFE9 !important;
    border-color:#E3B9A4 !important;
    border-left-color:var(--burgundy) !important;
    color:var(--burgundy) !important;
}

/* ---------- Label bagian (Dasar hukum, Waktu per tahap, dst.) ---------- */
.detail-label{
    font-family:'Inter', sans-serif;
    font-size:.72rem;
    letter-spacing:.1em;
    text-transform:uppercase;
    color:var(--burgundy);
    font-weight:600;
    margin:.6rem 0 .25rem 0;
}

/* ---------- Expander (Dasar hukum, Detail Proses) dan kotak status ---------- */
:is([data-testid="stExpander"], [data-testid="stStatus"]) details{
    border:1px solid var(--hairline) !important;
    border-radius:6px !important;
    background:var(--ivory) !important;
}
:is([data-testid="stExpander"], [data-testid="stStatus"]) summary{
    font-family:'Inter', sans-serif;
    font-size:.83rem;
    color:var(--navy-900) !important;
    font-weight:600;
}
:is([data-testid="stExpander"], [data-testid="stStatus"]) summary p{
    color:var(--navy-900) !important;
}

/* ---------- Tabel ---------- */
[data-testid="stTable"] table{
    font-family:'Inter', sans-serif;
    font-size:.82rem;
}
[data-testid="stTable"] th{
    color:var(--navy-900);
    background:var(--ivory);
}

/* ---------- Caption dan tombol ---------- */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p{
    color:#5B5F6A !important;
    font-family:'Inter', sans-serif;
}
.stButton button{
    background:transparent;
    border:1px solid var(--gold);
    border-radius:6px;
    font-family:'Inter', sans-serif;
    font-size:.82rem;
    transition:all .15s ease;
}
.stButton button p{
    color:var(--navy-900) !important;
}
.stButton button:hover{
    background:rgba(184,150,79,0.15);
    border-color:var(--gold);
}

/* ---------- Kolom input chat ---------- */
[data-testid="stChatInput"]{
    border:1px solid var(--gold) !important;
    border-radius:10px !important;
    background:var(--paper) !important;
}
</style>
"""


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

st.set_page_config(page_title="Chatbot KUHP", page_icon="⚖️", layout="centered", initial_sidebar_state="expanded")
st.markdown(TEMA_CSS, unsafe_allow_html=True)

konsultasi = konsultasi_aktif()

with st.sidebar:
    st.markdown(
        """
<div class="sidebar-emblem">
    <span class="mark">⚖️</span>
    <div class="title">Chatbot KUHP</div>
    <div class="subtitle">Asisten Riset Hukum Pidana</div>
</div>
<hr class="sidebar-divider">
""",
        unsafe_allow_html=True,
    )

    tanda("baru")
    if st.button("＋ Konsultasi Baru", use_container_width=True, key="konsultasi_baru"):
        if konsultasi["riwayat"]:  # konsultasi yang masih kosong tidak perlu digandakan
            buat_konsultasi()
        st.rerun()

    st.markdown(
        '<hr class="sidebar-divider"><div class="sidebar-section-label">Riwayat Konsultasi</div>',
        unsafe_allow_html=True,
    )
    # Terbaru lebih dulu
    for id_k in reversed(list(st.session_state.semua_konsultasi.keys())):
        ikon = "📖 " if id_k == st.session_state.id_konsultasi_aktif else "📄 "
        if st.button(
            f"{ikon}{st.session_state.semua_konsultasi[id_k]['judul']}",
            use_container_width=True,
            key=f"riwayat_{id_k}",
        ):
            st.session_state.id_konsultasi_aktif = id_k
            st.rerun()

st.markdown(
    """
<div class="legal-header">
    <span class="mark">⚖️</span>
    <h1>Chatbot KUHP</h1>
    <p>Informasi hukum pidana berdasarkan teks KUHP (UU No. 1 Tahun 2023). Bukan nasihat hukum.</p>
</div>
<div class="gold-rule"></div>
""",
    unsafe_allow_html=True,
)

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

if not riwayat:
    st.markdown(
        '<div class="empty-state"><div class="ikon">📜</div>'
        '<div class="teks">Contoh: apa hukuman untuk orang yang mencuri motor?  ·  apa isi pasal 476?</div></div>',
        unsafe_allow_html=True,
    )

for i, pesan in enumerate(riwayat):
    with st.chat_message(pesan["peran"]):
        if pesan["peran"] == "user":
            st.markdown(pesan["teks"])
        else:
            tampilkan_balasan(pesan, i, terakhir=(i == len(riwayat) - 1))

teks = st.chat_input("Tulis pertanyaan tentang KUHP")
if teks:
    awal = konsultasi["klarifikasi_untuk"]
    diproses = f"{awal} {teks}" if awal else teks
    if konsultasi["judul"] == JUDUL_BARU:  # judul riwayat diambil dari pertanyaan pertama
        konsultasi["judul"] = (teks[:38] + "…") if len(teks) > 38 else teks
    riwayat.append({"peran": "user", "teks": teks})
    with st.chat_message("user"):
        st.markdown(teks)
    with st.chat_message("assistant"):
        balasan = proses(diproses, teks, res)
    riwayat.append(balasan)
    hasil = balasan.get("hasil")
    konsultasi["klarifikasi_untuk"] = diproses if hasil and hasil.status == "klarifikasi" else None
    st.rerun()