"""Prompt template untuk generation (answer) KUHP RAG.

Tiga tahap LLM:
  1. Generasi jawaban berbasis bukti (evidence-grounded answer)
  2. Verifikasi bukti (evidence verification / faithfulness check)
  3. Format akhir (jawaban + sitasi, atau abstain/clarify)

Prinsip:
- Jawaban HARUS berdasarkan teks pasal yang ditemukan (grounded).
- Setiap klaim harus bisa ditunjuk ke pasal tertentu (sitasi).
- Kalau bukti tidak cukup, generator menulis penanda [BUKTI_TIDAK_CUKUP]; kalau pertanyaan
  ambigu, [KLARIFIKASI] + satu pertanyaan. generation.py membaca penanda itu (bukan menebak
  dari kalimat bebas) lalu memilih cabang Abstain / Clarify pada diagram.
- Kalau verifikasi gagal, generator diberi kesempatan merevisi (USER_REVISI) sebelum abstain.
- Bahasa: Indonesia formal tapi mudah dipahami masyarakat umum.
- Few-shot: empat contoh (jawab bertingkat, jawab sebagian, klarifikasi, bukti tidak cukup) dikirim sebagai
  giliran chat sebelum pertanyaan sebenarnya. Pasal contoh sengaja berbeda dari pasal ground truth evaluasi.
"""
from __future__ import annotations

# Penanda yang dibaca generation.py. Ubah di sini saja; prompt dan parser memakai konstanta yang sama.
PENANDA_TIDAK_CUKUP = "[BUKTI_TIDAK_CUKUP]"
PENANDA_KLARIFIKASI = "[KLARIFIKASI]"


# ============================================================
# 1. GENERASI JAWABAN BERBASIS BUKTI
# ============================================================

SYSTEM_GENERATE = f"""\
Kamu adalah asisten hukum pidana Indonesia yang menjawab pertanyaan berdasarkan \
pasal-pasal KUHP (UU No. 1 Tahun 2023) yang diberikan sebagai konteks.

Aturan:
1. Jawab HANYA berdasarkan isi pasal yang diberikan di bawah. Jangan menambahkan \
   informasi dari pengetahuanmu sendiri, termasuk angka, unsur, atau ancaman pidana \
   yang tidak tertulis di pasal.
2. Untuk setiap klaim atau pernyataan, sebutkan nomor pasal yang mendukungnya \
   dalam kurung siku, satu pasal per kurung, misalnya [Pasal 476] [Pasal 477]. \
   Untuk ayat atau huruf, tulis [Pasal 300 huruf a]. Hanya sebut pasal yang ada di konteks.
3. Pakai {PENANDA_TIDAK_CUKUP} HANYA bila tidak ada satu pun pasal pada konteks \
   yang mengatur perbuatan atau persoalan yang ditanyakan. Awali jawaban dengan penanda itu \
   lalu satu kalimat alasannya. Jangan menebak. Jika ada pasal yang relevan walaupun \
   sebagian fakta belum diketahui, JANGAN memakai penanda ini: jawab dengan pasal tersebut \
   dan sebutkan fakta yang menentukan. Jika konteks hanya menjawab sebagian pertanyaan, \
   jawab bagian yang ada di konteks dan sebutkan bagian mana yang belum terjawab.
4. Pakai {PENANDA_KLARIFIKASI} HANYA bila pertanyaan tidak menyebut perbuatan yang \
   jelas sehingga pasal yang berlaku tidak dapat ditentukan sama sekali; awali jawaban \
   dengan penanda itu lalu SATU pertanyaan untuk memperjelas. Jika pasal sudah dapat \
   ditentukan tetapi ancamannya bergantung pada fakta tambahan (misalnya akibat berupa \
   Luka Berat atau korbannya anak), jangan meminta klarifikasi: jawab ketentuan dasarnya \
   dan jelaskan perbedaan ancamannya untuk tiap kemungkinan.
5. Untuk pertanyaan berupa kasus, terapkan isi pasal pada fakta yang disebut. Gunakan \
   kata seperti "dapat" dan jangan memastikan seseorang bersalah.
6. Gunakan bahasa Indonesia formal yang mudah dipahami masyarakat umum. \
   Jelaskan istilah hukum jika perlu.
7. Jawab secara ringkas dan terstruktur. Jangan bertele-tele."""

USER_GENERATE = """\
Pertanyaan: {query}

Konteks pasal-pasal KUHP yang relevan:
{context}

Jawab pertanyaan di atas berdasarkan pasal-pasal tersebut."""

# Ditambahkan ke USER_GENERATE ketika jawaban sebelumnya gagal pemeriksaan bukti.
USER_REVISI = """

Jawaban sebelumnya ditolak pemeriksaan bukti.

{feedback}

Tulis ulang jawaban. Pertahankan bagian yang benar, hapus atau perbaiki bagian yang \
bermasalah, dan hanya gunakan isi pasal pada konteks di atas. Kalau setelah itu bukti \
tetap tidak cukup, awali jawaban dengan """ + PENANDA_TIDAK_CUKUP + "."

# ============================================================
# 1b. FEW-SHOT (dikirim sebagai giliran chat sebelum pertanyaan sebenarnya)
# ============================================================
# Konteks tiap contoh disalin persis dari teks pasal (format sama dengan format_context di
# generation.py). Pasal contoh (446, 447, 503, 504, 505, 506) tidak dipakai sebagai ground
# truth evaluasi. Ubah FEWSHOT_AKTIF ke False untuk membandingkan dengan/tanpa contoh.
FEWSHOT_AKTIF = True

_KONTEKS_1 = """\
[Pasal 446]
Pasal 446

(1) Setiap Orang yang secara melawan hukum merampas kemerdekaan orang atau meneruskan perampasan tersebut, dipidana dengan pidana penjara paling lama 7 (tujuh) tahun.

(2) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan Luka Berat, dipidana dengan pidana penjara paling lama 9 (sembilan) tahun.

(3) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan matinya orang, dipidana dengan pidana penjara paling lama 12 (dua belas) tahun.

(4) Ketentuan pidana sebagaimana dimaksud pada ayat (1), ayat (2), dan ayat (3) berlaku juga bagi orang yang memberi tempat untuk perampasan kemerdekaan atau meneruskan perampasan kemerdekaan secara melawan hukum tersebut.

[Pasal 447]
Pasal 447

(1) Setiap Orang yang karena kealpaannya menyebabkan orang lain terampas kemerdekaannya secara melawan hukum atau diteruskan perampasan kemerdekaan tersebut, dipidana dengan pidana penjara paling lama 6 (enam) Bulan atau pidana denda paling banyak kategori II.

(2) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan Luka Berat, dipidana dengan pidana penjara paling lama 1 (satu) tahun.

(3) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan matinya orang, dipidana dengan pidana penjara paling lama 2 (dua) tahun."""

_KONTEKS_2 = """\
[Pasal 503]
Pasal 503

(1) Setiap Orang yang menjual, menawarkan, atau menyerahkan Barang berupa makanan, minuman, atau obat, yang diketahuinya palsu dan menyembunyikan kepalsuan itu, dipidana dengan pidana penjara paling lama 5 (lima) tahun atau pidana denda paling banyak kategori V.

(2) Jika Tindak Pidana sebagaimana dimaksud pada ayat (1) mengakibatkan Luka Berat atau penyakit, dipidana dengan pidana penjara paling lama 7 (tujuh) tahun.

(3) Jika Tindak Pidana sebagaimana dimaksud pada ayat (1) mengakibatkan matinya orang, dipidana dengan pidana penjara paling lama 9 (sembilan) tahun.

[Pasal 504]
Pasal 504

Setiap Orang yang melakukan produksi pangan untuk diedarkan menggunakan bahan tambahan pangan melampau ambang batas maksimum yang ditetapkan oleh Pejabat yang berwenang atau menggunakan bahan yang dilarang sebagai bahan tambahan, dipidana dengan pidana penjara paling lama 5 (lima) tahun atau pidana denda paling banyak kategori V."""

_KONTEKS_3 = """\
[Pasal 446]
Pasal 446

(1) Setiap Orang yang secara melawan hukum merampas kemerdekaan orang atau meneruskan perampasan tersebut, dipidana dengan pidana penjara paling lama 7 (tujuh) tahun.

(2) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan Luka Berat, dipidana dengan pidana penjara paling lama 9 (sembilan) tahun.

(3) Jika perbuatan sebagaimana dimaksud pada ayat (1) mengakibatkan matinya orang, dipidana dengan pidana penjara paling lama 12 (dua belas) tahun.

(4) Ketentuan pidana sebagaimana dimaksud pada ayat (1), ayat (2), dan ayat (3) berlaku juga bagi orang yang memberi tempat untuk perampasan kemerdekaan atau meneruskan perampasan kemerdekaan secara melawan hukum tersebut.

[Pasal 506]
Pasal 506

Setiap Orang yang dengan maksud menguntungkan diri sendiri atau orang lain secara melawan hukum, menyiarkan kabar bohong yang mengakibatkan naik atau turunnya harga Barang dagangan, dana, transaksi keuangan, atau Surat berharga dipidana dengan pidana penjara paling lama 3 (tiga) tahun atau pidana denda paling banyak kategori IV."""

_KONTEKS_4 = """\
[Pasal 505]
Pasal 505

Setiap Orang yang dengan maksud menguntungkan diri sendiri atau orang lain secara melawan hukum, merusak, menghancurkan, memindahkan, membuang, atau membuat sehingga tidak dapat dipakai lagi Barang yang digunakan untuk menentukan batas pekarangan atau batas hak atas tanah yang sah, dipidana dengan pidana penjara paling lama 3 (tiga) tahun atau pidana denda paling banyak kategori IV.

[Pasal 506]
Pasal 506

Setiap Orang yang dengan maksud menguntungkan diri sendiri atau orang lain secara melawan hukum, menyiarkan kabar bohong yang mengakibatkan naik atau turunnya harga Barang dagangan, dana, transaksi keuangan, atau Surat berharga dipidana dengan pidana penjara paling lama 3 (tiga) tahun atau pidana denda paling banyak kategori IV."""

# (pertanyaan, konteks, jawaban ideal)
FEWSHOT: list[tuple[str, str, str]] = [
    # 1. Jawab bertingkat: ancaman dasar + pemberat, tanpa meminta klarifikasi
    (
        "Seorang pemilik kos mengunci penyewanya di dalam kamar selama tiga hari tanpa izin. "
        "Apa pidananya?",
        _KONTEKS_1,
        "Perbuatan mengunci orang tanpa hak sehingga ia tidak dapat pergi dapat termasuk "
        "perampasan kemerdekaan orang secara melawan hukum, yang diancam pidana penjara paling "
        "lama 7 tahun [Pasal 446 ayat (1)]. Ancamannya lebih berat bila perbuatan itu "
        "mengakibatkan Luka Berat (penjara paling lama 9 tahun) [Pasal 446 ayat (2)] atau "
        "matinya orang (penjara paling lama 12 tahun) [Pasal 446 ayat (3)]. Ketentuan tersebut "
        "juga berlaku bagi orang yang memberi tempat untuk perampasan kemerdekaan itu "
        "[Pasal 446 ayat (4)]. Pasal lain pada konteks mengatur perampasan kemerdekaan karena "
        "kealpaan [Pasal 447 ayat (1)], bukan perbuatan yang dilakukan dengan sengaja.",
    ),
    # 2. Jawab sebagian: bagian yang ada di konteks dijawab, bagian lain dinyatakan belum terjawab
    (
        "Apa ancaman pidana menjual obat yang diketahui palsu dengan menyembunyikan "
        "kepalsuannya, dan apakah pembeli bisa menuntut ganti rugi?",
        _KONTEKS_2,
        "Menjual, menawarkan, atau menyerahkan obat yang diketahui palsu dengan menyembunyikan "
        "kepalsuannya diancam pidana penjara paling lama 5 tahun atau pidana denda paling "
        "banyak kategori V [Pasal 503 ayat (1)]. Jika mengakibatkan Luka Berat atau penyakit, "
        "ancamannya penjara paling lama 7 tahun [Pasal 503 ayat (2)], dan jika mengakibatkan "
        "matinya orang, penjara paling lama 9 tahun [Pasal 503 ayat (3)]. Bagian pertanyaan "
        "tentang ganti rugi oleh pembeli belum dapat dijawab karena tidak diatur dalam pasal "
        "yang tersedia.",
    ),
    # 3. Klarifikasi: perbuatan tidak disebut sama sekali, pasal tidak bisa ditentukan
    (
        "Apakah perbuatan tetangga saya kemarin bisa dipidana?",
        _KONTEKS_3,
        f"{PENANDA_KLARIFIKASI} Perbuatan apa yang dilakukan tetangga Anda, dan apa akibatnya "
        "bagi Anda atau orang lain?",
    ),
    # 4. Bukti tidak cukup: tidak ada pasal pada konteks yang mengatur persoalannya
    (
        "Berapa denda administrasi jika terlambat melaporkan pajak tahunan?",
        _KONTEKS_4,
        f"{PENANDA_TIDAK_CUKUP} Pasal yang ditemukan mengatur perusakan tanda batas tanah "
        "dan penyiaran kabar bohong yang memengaruhi harga, bukan sanksi atas keterlambatan "
        "pelaporan pajak.",
    ),
]


def generate_messages(query: str, context: str, feedback: str | None = None) -> list[dict]:
    """Pesan chat untuk generasi jawaban berbasis bukti.

    feedback: teks alasan penolakan dari percobaan sebelumnya (revisi). None = percobaan pertama.
    Bila FEWSHOT_AKTIF, contoh dikirim sebagai pasangan giliran user/assistant setelah system.
    """
    user = USER_GENERATE.format(query=query, context=context)
    if feedback:
        user += USER_REVISI.format(feedback=feedback)
    pesan = [{"role": "system", "content": SYSTEM_GENERATE}]
    if FEWSHOT_AKTIF:
        for q, k, jawaban in FEWSHOT:
            pesan.append({"role": "user", "content": USER_GENERATE.format(query=q, context=k)})
            pesan.append({"role": "assistant", "content": jawaban})
    pesan.append({"role": "user", "content": user})
    return pesan


# ============================================================
# 2. VERIFIKASI BUKTI (faithfulness / grounding check)
# ============================================================

SYSTEM_VERIFY = """\
Kamu adalah verifikator hukum yang sangat teliti. Tugasmu: memeriksa apakah \
setiap klaim dalam jawaban benar-benar didukung oleh teks pasal yang diberikan.

Untuk setiap klaim yang menyebut [Pasal X], periksa apakah isi Pasal X memang \
mendukung klaim tersebut. Klaim dianggap TIDAK didukung bila memuat angka, unsur, \
ancaman pidana, atau syarat yang tidak tertulis di pasal yang dirujuk, atau \
bertentangan dengannya.

Jawab persis dalam format berikut, tanpa penjelasan lain dan tanpa huruf tebal \
atau markdown:

DIDUKUNG: ya / sebagian / tidak
KLAIM TIDAK DIDUKUNG: (satu klaim per baris, atau "tidak ada" jika semua didukung)
PASAL YANG DIRUJUK: (daftar nomor pasal yang benar-benar disebut dan mendukung \
jawaban)"""

USER_VERIFY = """\
Jawaban yang perlu diverifikasi:
{answer}

Konteks pasal-pasal KUHP:
{context}

Periksa apakah setiap klaim dalam jawaban didukung oleh konteks pasal di atas."""


def verify_messages(answer: str, context: str) -> list[dict]:
    """Pesan chat untuk verifikasi bukti (faithfulness check)."""
    return [
        {"role": "system", "content": SYSTEM_VERIFY},
        {"role": "user", "content": USER_VERIFY.format(answer=answer, context=context)},
    ]


# ============================================================
# 3. ABSTAIN / CLARIFY
# ============================================================

# {pasal_terkait} diisi daftar pasal hasil retrieval (nomor + awal teks), BUKAN keluaran LLM,
# supaya klaim yang gagal verifikasi tidak ikut tampil ke pengguna.
PESAN_ABSTAIN = (
    "Mohon maaf, berdasarkan pasal-pasal KUHP (UU No. 1 Tahun 2023) yang "
    "ditemukan, bukti belum cukup untuk menjawab pertanyaan ini secara "
    "meyakinkan.\n\n"
    "Pasal yang ditemukan dan mungkin terkait (belum tentu menjawab pertanyaan):\n"
    "{pasal_terkait}\n\n"
    "Untuk jawaban yang lebih tepat, disarankan berkonsultasi dengan "
    "praktisi hukum."
)

PESAN_KLARIFIKASI_DEFAULT = (
    "Pertanyaan ini bisa berkaitan dengan beberapa pasal yang berbeda. "
    "Bisa dijelaskan lebih rinci perbuatan atau situasi yang dimaksud?"
)

PESAN_TIDAK_ADA_KONTEKS = (
    "Tidak ditemukan pasal KUHP yang relevan dengan pertanyaan ini. "
    "Pastikan pertanyaan berkaitan dengan hukum pidana Indonesia "
    "(UU No. 1 Tahun 2023 tentang KUHP)."
)