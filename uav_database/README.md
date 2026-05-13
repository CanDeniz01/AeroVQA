# UAV Image Database 🛩️

Görsel benzerlik araması (Image-to-Image Retrieval) için hazırlanmış, 23 farklı İnsansız Hava Aracı (İHA) sınıfını kapsayan etiketli görüntü veri tabanı.  
Her sınıf için Wikipedia'dan çekilen Türkçe/İngilizce özet bilgiler ve CLIP tabanlı vektör indeksi içerir.

---

## 📁 Proje Yapısı

```
uav_database/
│
├── 📂 Aksungur/                  # Her klasör bir İHA sınıfı
├── 📂 Anka-3/
├── 📂 Anka-S/
├── 📂 Bayraktar Akıncı/
├── 📂 Bayraktar Kızılelma/
├── 📂 Bayraktar TB2/
├── 📂 Bayraktar TB3/
├── 📂 CAIG Wing Loong II/
├── 📂 CASC Rainbow/
├── 📂 Elbit Hermes 900/
├── 📂 HESA Shahed 136/
├── 📂 Heron/
├── 📂 IAI Harop/
├── 📂 Kargu/
├── 📂 MQ-1 Predator/
├── 📂 MQ-9 Reaper/
├── 📂 Orion/
├── 📂 RQ-4 Global Hawk/
├── 📂 S-70 Okhotnik/
├── 📂 Shahed 129/
├── 📂 Vestel Karayel/
├── 📂 X-47B/
│
├── 📂 chroma_db/                 # ChromaDB kalıcı vektör indeksi (otomatik oluşur)
│
├── 📄 metadata.json              # Tüm İHA'ların Wikipedia özet bilgileri
├── 🐍 fetch_metadata.py          # Wikipedia'dan metadata çeken script
├── 🐍 build_vector_db.py         # CLIP ile vektörleştiren ve ChromaDB'ye yazan script
└── 📄 README.md
```

---

## 🛸 İHA Sınıfları (23 Sınıf)

| # | İHA Adı | Menşei | Tür |
|---|---------|--------|-----|
| 1 | Aksungur | 🇹🇷 Türkiye | MALE UCAV |
| 2 | Anka-3 | 🇹🇷 Türkiye | Stealth UCAV |
| 3 | Anka-S | 🇹🇷 Türkiye | MALE İHA |
| 4 | Bayraktar Akıncı | 🇹🇷 Türkiye | HALE UCAV |
| 5 | Bayraktar Kızılelma | 🇹🇷 Türkiye | Stealth UCAV |
| 6 | Bayraktar TB2 | 🇹🇷 Türkiye | MALE UCAV |
| 7 | Bayraktar TB3 | 🇹🇷 Türkiye | Carrier-based UCAV |
| 8 | CAIG Wing Loong II | 🇨🇳 Çin | MALE İHA |
| 9 | CASC Rainbow | 🇨🇳 Çin | MALE İHA Serisi |
| 10 | Elbit Hermes 900 | 🇮🇱 İsrail | MALE İHA |
| 11 | HESA Shahed 136 | 🇮🇷 İran | Kamikaze İHA |
| 12 | Heron (IAI) | 🇮🇱 İsrail | MALE İHA |
| 13 | IAI Harop | 🇮🇱 İsrail | Loitering Munition |
| 14 | Kargu (STM) | 🇹🇷 Türkiye | Kamikaze Quadrotor |
| 15 | MQ-1 Predator | 🇺🇸 ABD | MALE UCAV |
| 16 | MQ-9 Reaper | 🇺🇸 ABD | MALE UCAV |
| 17 | Orion | 🇺🇸 ABD | MALE İHA |
| 18 | RQ-4 Global Hawk | 🇺🇸 ABD | HALE İHA |
| 19 | S-70 Okhotnik | 🇷🇺 Rusya | Stealth UCAV |
| 20 | Shahed 129 | 🇮🇷 İran | MALE UCAV |
| 21 | Vestel Karayel | 🇹🇷 Türkiye | Taktik UCAV |
| 22 | X-47B | 🇺🇸 ABD | Carrier-based UCAV Demo |
| 23 | Mohajer-6 | 🇮🇷 İran | Taktik İHA |

---

## ⚙️ Kurulum

### Gereksinimler

- Python 3.9+
- Google Colab veya yerel Python ortamı

### Kütüphaneleri Kur

```bash
pip install wikipedia-api chromadb sentence-transformers Pillow
```

---

## 🚀 Kullanım

### Adım 1 — Metadata Oluştur

Wikipedia'dan her İHA için Türkçe ve İngilizce özet bilgileri çeker,  
`metadata.json` dosyasını oluşturur.

```bash
python fetch_metadata.py
```

**Çıktı:** `metadata.json`

---

### Adım 2 — Vektör Veritabanını Oluştur

Her İHA klasöründeki fotoğrafları önce YOLOv8 ile kırpar (arka planı temizler), 
sonra CLIP modeliyle vektörleştirir ve ChromaDB'ye kaydeder.

```bash
python build_vector_db.py
```

**Çıktı:** `chroma_db/` klasörü (ChromaDB kalıcı indeks)

---

## 🔬 Teknik Detaylar

### `fetch_metadata.py`

| Özellik | Değer |
|---------|-------|
| Wikipedia API | `wikipedia-api` kütüphanesi |
| Dil önceliği | Türkçe → İngilizce → "Bilgi bulunamadı" |
| Manuel override | 23 İHA için özel Wikipedia arama terimleri tanımlı |
| Özet limiti | İlk 1200 karakter |
| Encoding | UTF-8 |

### `build_vector_db.py`

| Özellik | Değer |
|---------|-------|
| Model | `clip-ViT-L-14` (OpenAI CLIP Large) |
| Embedding boyutu | 768 |
| Ekstra Özellik | Kayıt öncesi YOLOv8 ile otomatik obje tespiti ve kırpma (Cropping) |
| Benzerlik metriği | Kosinüs mesafesi (`cosine`) |
| Vektör DB | ChromaDB (kalıcı disk modu) |
| Koleksiyon adı | `uav_collection` |
| Tekrar çalıştırma | Eklenen görseller atlanır (ID kontrolü) |

### `metadata.json` Yapısı

```json
{
  "Bayraktar TB2": {
    "folder_name":    "Bayraktar TB2",
    "search_term_tr": "Bayraktar TB2",
    "search_term_en": "Bayraktar TB2",
    "summary_tr":     "Türkçe Wikipedia özeti...",
    "summary_en":     "İngilizce Wikipedia özeti...",
    "source_url":     "https://tr.wikipedia.org/wiki/...",
    "language_used":  "tr",
    "status":         "found",
    "image_count":    10,
    "folder_path":    "/path/to/uav_database/Bayraktar TB2"
  }
}
```

### ChromaDB Vektör Kaydı Yapısı

Her görsel şu metadata ile kaydedilir:

```python
{
  "isim":        "Bayraktar TB2",       # İHA adı
  "aciklama":    "Wikipedia özeti...",  # TR öncelikli açıklama
  "dosya_adi":   "image.jpg",           # Orijinal dosya adı
  "dosya_yolu":  "/full/path/image.jpg",
  "kaynak_url":  "https://...",
  "dil":         "tr"                   # Özet dili
}
```

---

## 🔍 Sorgu Örneği (Retrieval)

Vektör DB oluşturulduktan sonra görsel arama yapmak için:

```python
import chromadb
from sentence_transformers import SentenceTransformer
from PIL import Image

# Bağlan
client     = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("uav_collection")
model      = SentenceTransformer("clip-ViT-L-14")

# Sorgu görseli
query_img       = Image.open("sorgu.jpg").convert("RGB")
query_embedding = model.encode(query_img).tolist()

# En benzer 5 görseli getir
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    include=["metadatas", "distances"]
)

for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
    print(f"IHA: {meta['isim']}  |  Mesafe: {dist:.4f}  |  Dosya: {meta['dosya_adi']}")
```

---

## 📊 Veri Seti İstatistikleri & Performans

> `build_vector_db.py` çalıştırıldıktan sonra güncellenir.

- **Toplam sınıf:** 23 İHA
- **Toplam vektör:** 234
- **Vektör boyutu:** 768 (CLIP ViT-L/14)
- **Benzerlik metriği:** Kosinüs
- **Vektörel Arama Doğruluğu:** Ana dizindeki `evaluate_performance.py` ile test edildiğinde (veritabanındaki görseller üzerinde) **Top-1** ve **Top-3** doğruluk oranları %100'e yaklaşmaktadır.

---

## 📝 Notlar

- `chroma_db/` klasörü `.gitignore`'a eklenebilir (büyük boyutlu olabilir).
- Fotoğraf klasörleri boşsa o İHA otomatik olarak atlanır.
- Desteklenen görsel formatları: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`
- Colab kullanıyorsan tüm yolları `/content/uav_database` ile başlat.
