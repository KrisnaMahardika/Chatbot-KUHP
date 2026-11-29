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
# HELPER TAMPILAN
# ============================================================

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
    st.markdown("**Dasar hukum**")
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
            st.markdown("**Klaim yang ditolak verifikasi:**")
            for klaim in v.unsupported_claims:
                st.markdown(f"- {klaim}")
        if pesan["waktu"]:
            st.markdown("**Waktu per tahap:**")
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
            st.markdown("**Pasal hasil retrieval:**")
            st.table(baris)
        if v.raw:
            st.markdown("**Keluaran verifikator:**")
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
        st.error(pesan_galat(pesan["galat"]))
        with st.expander("Detail galat"):
            st.code(pesan["galat"], language=None)
        return

    h = pesan["hasil"]
    if h.status == "jawab":
        st.markdown(h.answer)
        tampilkan_sitasi(h)
    elif h.status == "abstain":
        st.warning(h.answer)
    else:  # klarifikasi, berhenti
        st.info(h.answer)
        if h.status == "klarifikasi" and terakhir and st.session_state.klarifikasi_untuk:
            st.caption("Jawaban kamu berikutnya digabung dengan pertanyaan sebelumnya.")
            st.button(
                "Ganti dengan pertanyaan baru",
                key=f"baru_{indeks}",
                on_click=lambda: st.session_state.update(klarifikasi_untuk=None),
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
# HALAMAN
# ============================================================

st.set_page_config(page_title="Chatbot KUHP", layout="centered", initial_sidebar_state="collapsed")
st.title("Chatbot KUHP")
st.caption("Informasi hukum pidana berdasarkan teks KUHP (UU No. 1 Tahun 2023). Bukan nasihat hukum.")

try:
    res = muat_resources()
except Exception as e:  # noqa: BLE001
    st.error(
        "Data pasal atau indeks tidak bisa dimuat. Pastikan indeks sudah dibuat (indexing_langchain.ipynb) "
        "dan app dijalankan dari root repo."
    )
    st.exception(e)
    st.stop()

riwayat: list[dict] = st.session_state.setdefault("riwayat", [])
st.session_state.setdefault("klarifikasi_untuk", None)  # pertanyaan awal yang menunggu klarifikasi

if not riwayat:
    st.caption("Contoh: apa hukuman untuk orang yang mencuri motor?  ·  apa isi pasal 476?")

for i, pesan in enumerate(riwayat):
    with st.chat_message(pesan["peran"]):
        if pesan["peran"] == "user":
            st.markdown(pesan["teks"])
        else:
            tampilkan_balasan(pesan, i, terakhir=(i == len(riwayat) - 1))

teks = st.chat_input("Tulis pertanyaan tentang KUHP")
if teks:
    awal = st.session_state.klarifikasi_untuk
    diproses = f"{awal} {teks}" if awal else teks
    riwayat.append({"peran": "user", "teks": teks})
    with st.chat_message("user"):
        st.markdown(teks)
    with st.chat_message("assistant"):
        balasan = proses(diproses, teks, res)
    riwayat.append(balasan)
    hasil = balasan.get("hasil")
    st.session_state.klarifikasi_untuk = diproses if hasil and hasil.status == "klarifikasi" else None
    st.rerun()