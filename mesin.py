"""Mesin jawab Pixora buatan sendiri: tanpa API, tanpa pustaka tambahan.
Koreksi salah ketik, singkatan, imbuhan, peringkat BM25, dan konteks percakapan."""
import difflib, math, re
from pathlib import Path

SUMBER = Path(__file__).with_name("pengetahuan.md")
SINGKATAN = {
    "gmn": "cara", "gimana": "cara", "gmna": "cara", "bagaimana": "cara", "how": "cara",
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "tdk": "tidak",
    "donlot": "unduh", "donload": "unduh", "download": "unduh", "apl": "aplikasi", "app": "aplikasi",
    "bg": "latar", "background": "latar", "remove": "hapus", "delete": "hapus", "photo": "foto", "pic": "foto",
    "vid": "video", "vidio": "video", "wa": "whatsapp", "save": "simpan", "safe": "aman", "banned": "blokir",
    "install": "pasang", "instal": "pasang", "link": "tautkan", "connect": "tautkan", "failed": "gagal", "fail": "gagal",
}
UMUM = set("""yang di ke dari dan atau itu ini nya saya aku kamu mau ingin bisa dong sih ya kak min apa apakah cara untuk dengan
buat pakai kalau kalo jika ada tidak sudah belum lagi juga saja aja nih deh kok kenapa mengapa terus lalu
the a an to is are can i my how do does what why it this of in on for with please you me""".split())
LANJUTAN = set("terus lalu kalau kalo itu tadi masih juga then also it that".split())
INGGRIS = set("how what why can does is are the my i you please where when which safe remove download install".split())
ADMIN = {"id": "Kamu bisa tanya admin lewat Instagram @slan_pixora atau WhatsApp 085182135965.",
         "en": "You can ask the admin on Instagram @slan_pixora or WhatsApp 085182135965."}
TIDAK_TAHU = {"id": "Maaf, aku belum tahu jawabannya. ", "en": "Sorry, I don't know the answer to that yet. "}

def kata(teks):
    return [SINGKATAN.get(k, k) for k in re.findall(r"[a-z0-9]+", teks.lower())]

def muat():
    topik = []
    for bagian in re.split(r"^## ", SUMBER.read_text(encoding="utf-8"), flags=re.M)[1:]:
        judul, *baris = bagian.strip().split("\n")
        t = {"judul": judul, "kunci": [], "id": [], "en": ""}
        for b in baris:
            if b.lower().startswith("kata kunci:"):
                t["kunci"] = kata(b.split(":", 1)[1])
            elif b.startswith("English:"):
                t["en"] = b.split(":", 1)[1].strip()
            else:
                t["id"].append(b)
        t["id"] = "\n".join(t["id"]).strip()
        t["penting"] = set(t["kunci"] + kata(judul)) - UMUM
        t["dok"] = (t["kunci"] + kata(judul)) * 3 + kata(t["id"])
        topik.append(t)
    return topik

def benarkan(k, kosakata):
    """Buang imbuhan atau perbaiki salah ketik, hanya bila hasilnya kata yang dikenal."""
    if k in kosakata or k in UMUM or len(k) < 4:
        return k
    for awalan in ("meng", "meny", "mem", "men", "me", "ber", "di", "ter", ""):
        for akhiran in ("kan", "nya", "an", "in", ""):
            if k.startswith(awalan) and k.endswith(akhiran):
                akar = k[len(awalan):len(k) - len(akhiran)]
                if len(akar) >= 3 and akar in kosakata:
                    return akar
    mirip = difflib.get_close_matches(k, kosakata, 1, 0.8) if len(k) >= 5 else []
    return mirip[0] if mirip else k

def peringkat(pertanyaan, topik):
    kosakata = {k for t in topik for k in t["penting"]}
    cari = {benarkan(k, kosakata) for k in kata(pertanyaan)} - UMUM
    rata = sum(len(t["dok"]) for t in topik) / len(topik)
    hasil = []
    for t in topik:
        if not cari & t["penting"]:          # wajib kena judul atau kata kunci
            continue
        skor = 0.0
        for k in cari:
            f = t["dok"].count(k)
            if f:
                n = sum(k in x["dok"] for x in topik)
                skor += math.log(1 + (len(topik) - n + .5) / (n + .5)) * f * 2.2 / (f + 1.2 * (.25 + .75 * len(t["dok"]) / rata))
        hasil.append((skor, t))
    return sorted(hasil, key=lambda x: -x[0])

def jawab(percakapan):
    """percakapan: [{"peran": "user"|"asisten", "teks": str}], yang terakhir pesan baru."""
    topik = muat()
    pesan = percakapan[-1]["teks"]
    semua = re.findall(r"[a-z]+", pesan.lower())
    bahasa = "en" if len(INGGRIS & set(semua)) >= 2 or semua[:1] in (["hello"], ["how"]) else "id"

    # Dua pertanyaan dalam satu pesan
    pilihan = []
    for potong in re.split(r"\?|\bdan juga\b|\bsama satu lagi\b|\band also\b", pesan):
        r = peringkat(potong, topik)
        if r and r[0][1] not in pilihan:
            pilihan.append(r[0][1])
    hasil = peringkat(pesan, topik)
    if not pilihan and hasil:
        pilihan = [hasil[0][1]]

    # Pertanyaan lanjutan: gabungkan dengan pesan pengguna sebelumnya
    if not pilihan and (LANJUTAN & set(semua)):
        lama = [p["teks"] for p in percakapan[:-1] if p["peran"] == "user"]
        if lama:
            r = peringkat(lama[-1] + " " + pesan, topik)
            pilihan = [r[0][1]] if r else []

    if not pilihan:
        return TIDAK_TAHU[bahasa] + ADMIN[bahasa]
    return "\n\n".join(t["en"] if bahasa == "en" and t["en"] else t["id"] for t in pilihan[:2])
