# 🛸 İHA / SİHA Görsel Analiz Sistemi

> **YOLOv8 · CLIP · ChromaDB · Groq LLM · Gradio** entegrasyonuyla çalışan tam otomatik İHA tanıma ve sorgulama platformu.

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Sistem Mimarisi](#-sistem-mimarisi)
- [Klasör Yapısı](#-klasör-yapısı)
- [Kurulum](#-kurulum)
- [Konfigürasyon](#-konfigürasyon)
- [Kullanım](#-kullanım)
- [Arayüz Bileşenleri](#-arayüz-bileşenleri)
- [Hata Yönetimi](#-hata-yönetimi)
- [Notlar & Sınırlamalar](#-notlar--sınırlamalar)

---

## 📌 Proje Hakkında

Bu sistem, kullanıcının yüklediği bir **İHA görseli veya videosu** üzerinden otomatik olarak:

1. **İHA'yı tespit eder** (YOLOv8 ile)
2. **Kimliğini belirler** (CLIP + ChromaDB ile vektör benzerliği)
3. **Soruyu yanıtlar** (Groq LLM ile Türkçe profesyonel analiz)

Google Colab ortamında **tek bir `.py` dosyasıyla** çalışacak şekilde tasarlanmıştır.

---

## 🏗 Sistem Mimarisi

```
Kullanıcı Girdisi (Görsel / Video)
           │
           ▼
    ┌─────────────┐
    │   YOLOv8    │  ──► İHA tespiti + Bounding Box kırpma
    └─────────────┘
           │ Kırpılmış görsel
           ▼
    ┌─────────────┐
    │  CLIP       │  ──► clip-ViT-L-14  →  768 boyutlu vektör
    │ (ViT-L-14)  │
    └─────────────┘
           │ Embedding vektörü
           ▼
    ┌─────────────┐
    │  ChromaDB   │  ──► Cosine similarity ile en yakın 1 eşleşme
    │(uav_collect)│        → metadata: isim + açıklama
    └─────────────┘
           │ Bağlam (context)
           ▼
    ┌─────────────┐
    │  Groq LLM   │  ──► llama3-8b-8192  →  Türkçe analiz raporu
    │(LangChain)  │
    └─────────────┘
           │
           ▼
    Gradio Arayüzü
    ┌──────────────────────────────────────┐
    │  Tespit Görseli  │  Sistem Eşleşmesi │
    │                  │  Analiz Raporu    │
    └──────────────────────────────────────┘
```

---

## 📁 Klasör Yapısı

```
uav_database/
├── chroma_db/               # Kalıcı ChromaDB vektör veritabanı
│   ├── chroma.sqlite3
│   └── ...
├── best.pt                  # Eğitilmiş YOLOv8 modeli
└── (isteğe bağlı görseller)

uav_analysis_app.py          # Ana uygulama dosyası
requirements.txt             # Python bağımlılıkları
README.md                    # Bu dosya
```

> **Esnek Çalışma Ortamı:**  
> Sistem kodları nerede çalıştığınızı otomatik algılar. Google Colab kullanıyorsanız doğrudan `.zip` yükleme ekranı çıkar. Lokal çalışıyorsanız otomatik olarak mevcut klasörü kullanır. Google Drive'a bağlamaya gerek kalmamıştır.

---

## ⚙️ Kurulum

### Google Colab (Önerilen)

```python
# 1. Bağımlılıkları kur
!pip install -r requirements.txt -q

# 2. Uygulamayı başlat (Çalıştığında sizden .zip dosyası isteyecektir)
!python uav_analysis_app.py
```

### Yerel Ortam

```bash
# Sanal ortam oluştur (önerilir)
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS

# Bağımlılıkları kur
pip install -r requirements.txt

# Çalıştır
python uav_analysis_app.py
```

---

## 🔑 Konfigürasyon

`uav_analysis_app.py` dosyasının **ADIM 2** bölümündeki değişkenleri düzenleyin:

| Değişken | Açıklama | Örnek Değer |
|---|---|---|
| `BASE_DIR` | `uav_database` klasörünün tam yolu | Sistem Tarafından Otomatik Bulunur |
| `CHROMA_DIR` | ChromaDB dizini (`BASE_DIR` altında otomatik) | `{BASE_DIR}/chroma_db` |
| `YOLO_MODEL_PATH` | Eğitilmiş `.pt` modeli | `{BASE_DIR}/best.pt` |
| `COLLECTION_NAME` | ChromaDB koleksiyon adı | `uav_collection` |
| `GROQ_API_KEY` | Groq API anahtarı | `gsk_...` |
| `GROQ_MODEL` | Kullanılacak LLM | `llama3-8b-8192` |
| `YOLO_CONFIDENCE_THRESHOLD` | YOLOv8 güven eşiği | `0.30` |

### Groq API Anahtarı Nasıl Alınır?

1. [https://console.groq.com](https://console.groq.com) adresine gidin
2. Ücretsiz hesap oluşturun
3. **API Keys** → **Create API Key**
4. Anahtarı kopyalayıp `GROQ_API_KEY` değişkenine yapıştırın

> **Colab Secrets ile Güvenli Kullanım (Önerilen):**
> ```python
> from google.colab import userdata
> GROQ_API_KEY = userdata.get("GROQ_API_KEY")
> ```

---

## 🚀 Kullanım

1. Uygulama başladığında Colab çıktısında bir **public URL** (`.gradio.live`) görünür.
2. Bu URL'yi tarayıcıda açın.
3. Arayüzde:
   - Bir İHA **görseli** (jpg/png) veya **videosu** (mp4/avi) yükleyin
   - Sorunuzu yazın (Türkçe veya İngilizce)
   - **"🔍 Analiz Et"** butonuna tıklayın
4. Sonuçlar birkaç saniye içinde görünür.

### Örnek Sorular

```
Bu aracın menzili nedir ve hangi ülkeye aittir?
Aracın maksimum yüksekliği ve hızı nedir?
Bu İHA'nın kullanım amacı ve silah kapasitesi nedir?
Aracın motor tipi ve azami uçuş süresi nedir?
```

---

## 📊 Performans Ölçümü ve Doğruluk (Yeni)

Sistem, çalışma hızını ve model doğruluğunu şeffaf bir şekilde sunar:

### 1. Arayüzde Canlı Hız Ölçümü
Gradio arayüzü üzerinden yaptığınız her sorgu sonucunda aşağıdaki süre metrikleri saniyenin binde biri hassasiyetinde gösterilir:
- **Ortalama Tespit ve Kırpma Süresi**
- **CLIP Vektörleştirme ve Arama Süresi**
- **Uçtan Uca Toplam Yanıt Süresi (LLM dahil)**

### 2. Toplu Değerlendirme Aracı (`evaluate_performance.py`)
Modelinizin ve veri tabanınızın genel doğruluk/başarı oranını ölçmek için proje dizinindeki **`evaluate_performance.py`** betiğini kullanabilirsiniz:
```bash
python evaluate_performance.py
```
**Bu araç şunları raporlar:**
- **YOLOv8 mAP@0.50:** Modelinizin tespit başarısı (data.yaml gerektirir).
- **Vektörel Arama Top-1 ve Top-3 Doğruluğu:** Veritabanındaki görsel bulma yeteneği.
- **Sistem Gecikme Ortalamaları:** Tespitten LLM yanıtına kadar geçen ortalama süreler.

---

## 🖥 Arayüz Bileşenleri

| Bileşen | Açıklama |
|---|---|
| **Görsel Yükle** | jpg/png formatında İHA fotoğrafı |
| **Video Yükle** | mp4/avi formatında İHA videosu (opsiyonel) |
| **Sorunuz** | Araç hakkında sorulmak istenen soru |
| **Tespit Görseli** | YOLOv8'in çizdiği bounding box'lı görsel |
| **Sistem Eşleşmesi** | ChromaDB'den dönen en benzer araç adı + benzerlik skoru |
| **Analiz Raporu** | LLM'in ürettiği Türkçe profesyonel yanıt |
| **Performans Metrikleri** | Sorgunun her adımında geçen sürelerin milisaniye bazında raporu |
| **Durum** | Pipeline'ın hangi aşamada olduğunu gösteren mesaj |
| **Sistem Kontrolü** | Tüm bileşenlerin hazır olup olmadığını test eder |

---

## 🛡 Hata Yönetimi

| Senaryo | Sistem Davranışı |
|---|---|
| İHA tespit edilemedi | `"⚠️ Görselde İHA/SİHA tespit edilemedi"` uyarısı |
| Görsel/video yüklenmedi | `"⚠️ Lütfen bir görsel veya video yükleyin"` uyarısı |
| Soru girilmedi | `"⚠️ Lütfen bir soru girin"` uyarısı |
| ChromaDB bağlantı hatası | Hata mesajı ile pipeline durur |
| Groq API hatası | Hata mesajı ile rapor bölümüne yansır |
| Video karesinde tespit yok | `"❌ Videoda hiçbir karede İHA/SİHA tespit edilemedi"` |

---

## 📝 Notlar & Sınırlamalar

- **Hem görsel hem video yüklenirse:** Görsel öncelikli işlenir.
- **Video örnekleme:** Maksimum 60 kare örneklenerek en yüksek confidence'lı kare seçilir; çok uzun videolarda işlem süresi uzayabilir.
- **ChromaDB metadata alanları:** `name`, `isim`, `model`, `description`, `aciklama`, `ozet` alan adları otomatik denenir; koleksiyonunuzu farklı alan adlarıyla indekslemişseniz `query_chromadb()` fonksiyonunu güncelleyin.
- **Modeller Singleton:** YOLO, CLIP, ChromaDB ve LLM yalnızca **ilk sorguda** yüklenir; sonraki sorgular önbellek üzerinden çalışır.
- **GPU:** Colab'da GPU runtime seçilirse YOLOv8 ve CLIP otomatik olarak GPU'da çalışır.

---

## 🔗 Kullanılan Teknolojiler

| Teknoloji | Versiyon | Amaç |
|---|---|---|
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | ≥ 8.0 | Nesne tespiti |
| [Sentence Transformers](https://www.sbert.net/) | ≥ 2.6 | CLIP embedding |
| [ChromaDB](https://www.trychroma.com/) | ≥ 0.4 | Vektör veritabanı |
| [LangChain](https://www.langchain.com/) | ≥ 0.1 | LLM zinciri |
| [Groq](https://groq.com/) | — | Hızlı LLM inference |
| [Gradio](https://www.gradio.app/) | ≥ 4.20 | Web arayüzü |
| [OpenCV](https://opencv.org/) | ≥ 4.8 | Görsel işleme |

---

*Bu proje Google Colab ortamında geliştirilmiş olup eğitim ve araştırma amaçlıdır.*
