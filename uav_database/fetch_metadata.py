"""
=============================================================
  UAV Metadata Toplayici  -  Google Colab & Yerel Kullanim
=============================================================
Kurulum (Colab'da ilk hucreye yapistir):
    !pip install wikipedia-api

Calistirma:
    python fetch_metadata.py
=============================================================
"""

import os
import sys
import json

# Windows konsolunda UTF-8 / emoji sorunununu cozer
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import wikipediaapi

# ──────────────────────────────────────────────────────────────
# AYARLAR
# ──────────────────────────────────────────────────────────────

# Colab kullanıyorsan: "/content/uav_database"
# Yerel kullanımda bu dosya zaten uav_database içindeyse:
UAV_DATABASE_PATH = os.path.dirname(os.path.abspath(__file__))
OUTPUT_JSON_PATH  = os.path.join(UAV_DATABASE_PATH, "metadata.json")

# ──────────────────────────────────────────────────────────────
# MANUEL OVERRIDE — Wikipedia'da farklı isimle geçen İHA'lar
#
# Format: "Klasör Adı" -> ("Türkçe arama terimi", "İngilizce arama terimi")
# None bırakırsan o dilde arama yapılmaz.
# ──────────────────────────────────────────────────────────────
SEARCH_OVERRIDES: dict[str, tuple[str | None, str | None]] = {
    "Aksungur"            : ("Aksungur",                    "TAI Aksungur"),
    "Anka-3"              : ("ANKA-3",                      "TAI Anka-3"),
    "Anka-S"              : ("TAI Anka",                    "TAI Anka"),
    "Bayraktar Akıncı"    : ("Bayraktar Akıncı",            "Bayraktar Akinci"),
    "Bayraktar Kızılelma" : ("Bayraktar Kızılelma",         "Bayraktar Kizilelma"),
    "Bayraktar TB2"       : ("Bayraktar TB2",               "Bayraktar TB2"),
    "Bayraktar TB3"       : ("Bayraktar TB3",               "Bayraktar TB3"),
    "CAIG Wing Loong II"  : ("CAIG Wing Loong II",          "CAIG Wing Loong II"),
    "CASC Rainbow"        : ("CASC CH serisi İHA",          "CASC Rainbow"),
    "Elbit Hermes 900"    : ("Elbit Hermes 900",            "Elbit Hermes 900"),
    "HESA Shahed 136"     : ("Shahed 136",                  "HESA Shahed 136"),
    "Heron"               : ("IAI Heron",                   "IAI Heron"),
    "IAI Harop"           : ("IAI Harop",                   "IAI Harop"),
    "Kargu"               : ("STM Kargu",                   "STM Kargu"),
    "MQ-1 Predator"       : ("General Atomics MQ-1 Predator","General Atomics MQ-1 Predator"),
    "MQ-9 Reaper"         : ("General Atomics MQ-9 Reaper", "General Atomics MQ-9 Reaper"),
    "Mohajer-6"           : ("HESA Mohajer",                 "HESA Mohajer"),
    "Orion"               : ("Orion İHA",                   "Orion (UAV)"),
    "RQ-4 Global Hawk"    : ("Northrop Grumman RQ-4 Global Hawk", "Northrop Grumman RQ-4 Global Hawk"),
    "S-70 Okhotnik"       : ("Sukhoi S-70 Okhotnik",        "Sukhoi S-70 Okhotnik"),
    "Shahed 129"          : ("Shahed-129",                  "HESA Shahed 129"),
    "Vestel Karayel"      : ("Vestel Karayel",              "Vestel Karayel"),
    "X-47B"               : ("Northrop Grumman X-47B",      "Northrop Grumman X-47B"),
}

# ──────────────────────────────────────────────────────────────
# WİKİPEDİA İSTEMCİLERİ
# ──────────────────────────────────────────────────────────────
_UA = "UAV-Metadata-Collector/2.0 (colab-script; educational)"

wiki_tr = wikipediaapi.Wikipedia(
    language="tr",
    extract_format=wikipediaapi.ExtractFormat.WIKI,
    user_agent=_UA,
)
wiki_en = wikipediaapi.Wikipedia(
    language="en",
    extract_format=wikipediaapi.ExtractFormat.WIKI,
    user_agent=_UA,
)

# ──────────────────────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ──────────────────────────────────────────────────────────────

def get_uav_folders(base_path: str) -> list[str]:
    """uav_database altındaki tüm alt klasörleri döndürür."""
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Klasör bulunamadı: {base_path}")
    folders = sorted(
        name for name in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, name))
    )
    print(f"[OK] {len(folders)} adet IHA klasoru tespit edildi.\n")
    return folders


def count_images(folder_path: str) -> int:
    """
    Bir klasördeki fotoğraf dosyalarını sayar.

    'image_count' değeri, o İHA'ya ait eğitim/test veri setindeki
    toplam görüntü sayısını gösterir. Bu sayı modelin ne kadar
    veriyle beslendiğini anlamak için kullanılır.
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".gif"}
    return sum(
        1 for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in image_extensions
    )


def fetch_summary(wiki_client: wikipediaapi.Wikipedia, term: str | None) -> tuple[str | None, str | None]:
    """
    Verilen terimle Wikipedia'da arama yapar.
    Döndürür: (özet_metni, kaynak_url) veya (None, None)
    """
    if not term:
        return None, None
    page = wiki_client.page(term)
    if page.exists() and page.summary.strip():
        return page.summary[:1200].strip(), page.fullurl
    return None, None


def fetch_uav_metadata(uav_name: str) -> dict:
    """
    Bir İHA için Wikipedia'dan Türkçe + İngilizce özet çeker.
    Önce override tablosuna bakar, yoksa klasör adını kullanır.
    """
    override = SEARCH_OVERRIDES.get(uav_name)
    if override:
        term_tr, term_en = override
    else:
        # Fallback: klasör adını doğrudan kullan
        term_tr = uav_name
        term_en = uav_name

    result = {
        "folder_name"  : uav_name,
        "search_term_tr": term_tr,
        "search_term_en": term_en,
        "summary_tr"   : None,
        "summary_en"   : None,
        "source_url"   : None,
        "language_used": None,
        "status"       : "not_found",
    }

    # 1. Türkçe Wikipedia dene
    summary_tr, url_tr = fetch_summary(wiki_tr, term_tr)
    if summary_tr:
        result["summary_tr"]    = summary_tr
        result["source_url"]    = url_tr
        result["language_used"] = "tr"
        result["status"]        = "found"
        print(f"  [TR]  TR bulundu      -> {uav_name}")

    # 2. Ingilizce Wikipedia dene (TR'den bagimsiz; her ikisini de cekeriz)
    summary_en, url_en = fetch_summary(wiki_en, term_en)
    if summary_en:
        result["summary_en"] = summary_en
        if not result["source_url"]:          # TR yoksa EN URL'yi kaydet
            result["source_url"]    = url_en
            result["language_used"] = "en"
            result["status"]        = "found"
        print(f"  [EN]  EN bulundu      -> {uav_name}")

    # 3. Her iki dilde de bulunamadi
    if result["status"] == "not_found":
        result["summary_tr"] = "Bilgi bulunamadi"
        result["summary_en"] = "Information not found"
        print(f"  [!!]  Bulunamadi      -> {uav_name}")

    return result


# ──────────────────────────────────────────────────────────────
# ANA FONKSİYON
# ──────────────────────────────────────────────────────────────

def build_and_save_metadata(base_path: str) -> dict:
    print("=" * 60)
    print("  [UAV]  UAV Metadata Toplayici v2.0")
    print("=" * 60 + "\n")

    folders  = get_uav_folders(base_path)
    metadata = {}

    for uav_name in folders:
        print(f"[?]  Isleniyor: {uav_name}")
        uav_info = fetch_uav_metadata(uav_name)

        folder_path = os.path.join(base_path, uav_name)
        img_count   = count_images(folder_path)

        metadata[uav_name] = {
            **uav_info,
            # image_count → bu İHA klasöründeki toplam fotoğraf sayısı.
            # Makine öğrenmesi modellerinde her sınıfın kaç örnekle
            # temsil edildiğini gösterir (sınıf dengesi analizi için).
            "image_count": img_count,
            "folder_path": folder_path,
        }
        print(f"  [IMG] Fotograf sayisi: {img_count}\n")

    # JSON'a yaz
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    # Özet tablo
    print("=" * 60)
    print(f"[OK] metadata.json olusturuldu -> {OUTPUT_JSON_PATH}")
    print("=" * 60)
    print(f"\n{'IHA Adi':<28} {'Durum':<10} {'Dil':<6} {'Fotograf':>8}")
    print("-" * 60)
    for uav, info in metadata.items():
        icon   = "[OK]" if info["status"] == "found" else "[!!]"
        lang   = info.get("language_used") or "-"
        count  = info["image_count"]
        print(f"{icon} {uav:<26} {info['status']:<10} {lang:<6} {count:>8}")

    return metadata


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    build_and_save_metadata(UAV_DATABASE_PATH)
