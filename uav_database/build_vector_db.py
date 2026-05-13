"""
=============================================================
  UAV Vektör Veri Tabanı Oluşturucu
  ChromaDB + CLIP (clip-ViT-B-32)
=============================================================
Kurulum (Colab'da ilk hücreye yapıştır):
    !pip install chromadb sentence-transformers Pillow

Çalıştırma:
    python build_vector_db.py
=============================================================
"""

import os
import sys
import json

# -----------------------------------------------------------------
# AYARLAR
# -----------------------------------------------------------------

# Bu script uav_database klasörünün içindeyse otomatik çalışır.
# Colab kullanıyorsan: BASE_DIR = "/content/uav_database"
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
METADATA_PATH    = os.path.join(BASE_DIR, "metadata.json")

# ChromaDB disk kalıcı mı, yoksa sadece bellekte mi?
# True  → Her çalıştırmada sıfırdan oluşturur (test için pratik)
# False → BASE_DIR/chroma_db klasörüne kalıcı kaydeder (önerilen)
IN_MEMORY        = False
CHROMA_DB_PATH   = os.path.join(BASE_DIR, "chroma_db")

COLLECTION_NAME  = "uav_collection"
CLIP_MODEL_NAME  = "clip-ViT-L-14"
CLIP_SIZE        = 224   # letterbox hedef boyutu (query ile aynı olmalı)

# True yaparsanız mevcut koleksiyonu tamamen silip sıfırdan başlar.
# Index/query uyuşmazlığını gidermek için bir kez True yapın.
FORCE_REBUILD    = True

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

# Colab / Windows konsol encoding düzeltmesi
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# -----------------------------------------------------------------
# IMPORT — kurulum kontrolü
# -----------------------------------------------------------------
try:
    import chromadb
except ImportError:
    sys.exit("[HATA] chromadb yuklu degil. Calistir: pip install chromadb")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("[HATA] sentence-transformers yuklu degil. Calistir: pip install sentence-transformers")

try:
    from PIL import Image
    import numpy as np
    import cv2
except ImportError:
    sys.exit("[HATA] Pillow/numpy/opencv yuklu degil. Calistir: pip install Pillow numpy opencv-python")

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("[HATA] ultralytics yuklu degil. Calistir: pip install ultralytics")

YOLO_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
if not os.path.exists(YOLO_MODEL_PATH):
    YOLO_MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), "best.pt")

YOLO_CONFIDENCE_THRESHOLD = 0.30
_yolo_model = None

def load_yolo() -> YOLO:
    global _yolo_model
    if _yolo_model is None:
        print(f"\n[YOLOv8] Model yukleniyor: {YOLO_MODEL_PATH}")
        _yolo_model = YOLO(YOLO_MODEL_PATH)
    return _yolo_model

def detect_and_crop(image: np.ndarray):
    model = load_yolo()
    results = model(image, conf=YOLO_CONFIDENCE_THRESHOLD, verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None
    boxes = results[0].boxes
    confs = boxes.conf.cpu().numpy()
    best_idx = int(np.argmax(confs))
    best_box = boxes.xyxy[best_idx].cpu().numpy().astype(int)

    x1, y1, x2, y2 = best_box
    h, w = image.shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    margin_x = int(box_w * 0.20)
    margin_y = int(box_h * 0.20)

    x1 = max(0, x1 - margin_x)
    y1 = max(0, y1 - margin_y)
    x2 = min(w, x2 + margin_x)
    y2 = min(h, y2 + margin_y)

    return image[y1:y2, x1:x2]


# -----------------------------------------------------------------
# ÖN İŞLEME — query zamanıyla BİREBİR AYNI fonksiyonlar
# -----------------------------------------------------------------

def letterbox_image(img_bgr: np.ndarray, size: int = CLIP_SIZE) -> np.ndarray:
    """
    En-boy oranını bozmadan siyah padding ile tam kareye (size x size) tamamlar.
    Bu fonksiyon hem indeksleme hem sorgulama sırasında AYNI şekilde kullanılır.
    """
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x_off = (size - nw) // 2
    y_off = (size - nh) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas


def prepare_for_clip(img_path: str) -> Image.Image:
    """
    Görseli diskten okur, YOLO ile kırpar, letterbox uygular, RGB PIL'e çevirir.
    CLIP'e verilecek nihai görsel budur.
    """
    # img_bgr = cv2.imread(img_path) # OpenCV Windows'ta Türkçe karakterli yolları okuyamaz
    img_array = np.fromfile(img_path, dtype=np.uint8)
    img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Gorsel okunamadi: {img_path}")
        
    # YOLO ile kırpma adımı (Uygulama ile tam aynı olması için)
    cropped_bgr = detect_and_crop(img_bgr)
    if cropped_bgr is None:
        cropped_bgr = img_bgr
        
    squared_bgr = letterbox_image(cropped_bgr, CLIP_SIZE)
    # BGR → RGB → PIL  (OpenCV varsayılan olarak BGR okur; CLIP RGB bekler)
    return Image.fromarray(cv2.cvtColor(squared_bgr, cv2.COLOR_BGR2RGB))


# -----------------------------------------------------------------
# 1. CHROMADB CLIENT & COLLECTION
# -----------------------------------------------------------------

def init_chromadb() -> chromadb.Collection:
    """ChromaDB istemcisi ve koleksiyonunu oluşturur/bağlar."""
    if IN_MEMORY:
        client = chromadb.Client()
        print("[DB]  ChromaDB -> bellekte (in-memory) baslatildi.")
    else:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        print(f"[DB]  ChromaDB -> kalici disk: {CHROMA_DB_PATH}")

    if FORCE_REBUILD:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"[DB]  Eski koleksiyon silindi: '{COLLECTION_NAME}' (FORCE_REBUILD=True)")
        except Exception:
            pass  # Zaten yoksa sorun değil

    # Koleksiyonu getir ya da yeniden oluştur.
    # get_or_create_collection: varsa bağlan, yoksa oluştur.
    # Embedding fonksiyonu chromadb'nin varsayılanı DEĞİL;
    # biz vektörleri manuel hesaplayıp add() ile push edeceğiz.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # benzerlik: kosinüs mesafesi
    )
    print(f"[DB]  Koleksiyon: '{COLLECTION_NAME}' | "
          f"Mevcut kayit: {collection.count()}\n")
    return collection


# -----------------------------------------------------------------
# 2. CLIP MODELİ
# -----------------------------------------------------------------

def load_clip_model() -> SentenceTransformer:
    print(f"[MODEL] '{CLIP_MODEL_NAME}' yukleniyor (ilk seferde indirilebilir)...")
    model = SentenceTransformer(CLIP_MODEL_NAME)
    print("[MODEL] Model hazir.\n")
    return model


# -----------------------------------------------------------------
# 3. YARDIMCI: metadata.json'dan aciklama seç
# -----------------------------------------------------------------

def pick_description(uav_info: dict) -> str:
    """
    summary_tr doluysa onu, değilse summary_en'i döndürür.
    Her ikisi de boşsa ya da 'bulunamadi' içeriyorsa genel mesaj döner.
    """
    NOT_FOUND_MARKERS = {"bilgi bulunamadi", "information not found", "none", ""}

    tr = (uav_info.get("summary_tr") or "").strip()
    en = (uav_info.get("summary_en") or "").strip()

    if tr.lower() not in NOT_FOUND_MARKERS:
        return tr
    if en.lower() not in NOT_FOUND_MARKERS:
        return en
    return "Aciklama mevcut degil."


# -----------------------------------------------------------------
# 4. ANA FONKSİYON: vektörleme + ChromaDB'ye yazma
# -----------------------------------------------------------------

def build_vector_db() -> None:
    print("=" * 60)
    print("  UAV Vektor Veri Tabani Olusturucu (v2 - Letterbox)")
    print("=" * 60 + "\n")

    # metadata.json oku
    if not os.path.exists(METADATA_PATH):
        sys.exit(f"[HATA] metadata.json bulunamadi: {METADATA_PATH}")

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata: dict = json.load(f)

    print(f"[JSON] {len(metadata)} IHA tanimli.\n")

    # ChromaDB & CLIP başlat
    collection = init_chromadb()
    model      = load_clip_model()

    # Zaten eklenmiş ID'leri al (FORCE_REBUILD=False durumu için)
    existing_ids: set[str] = set(collection.get()["ids"]) if collection.count() > 0 else set()
    print(f"[DB]  Onceden mevcut vektor sayisi: {len(existing_ids)}\n")

    total_added   = 0
    total_skipped = 0
    total_errors  = 0

    for uav_name, uav_info in metadata.items():
        # folder_path = uav_info.get("folder_path", "")
        # Metadata'daki eski / bozuk yolları yoksay, klasör adını BASE_DIR ile birleştir
        folder_name = uav_info.get("folder_name", uav_name)
        folder_path = os.path.join(BASE_DIR, folder_name)

        # folder_path boş ya da mevcut değilse
        if not folder_path or not os.path.isdir(folder_path):
            print(f"[!!]  Klasor bulunamadi, atlaniyor: '{uav_name}' (Aranan Yol: {folder_path})")
            continue

        # O klasördeki görselleri listele
        image_files = sorted(
            f for f in os.listdir(folder_path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        )

        if not image_files:
            print(f"[--]  Fotograf yok, atlaniyor: '{uav_name}'")
            continue

        print(f"[>>]  {uav_name}  ({len(image_files)} fotograf)")

        aciklama = pick_description(uav_info)
        kaynak   = uav_info.get("source_url") or "bilinmiyor"

        for img_filename in image_files:
            img_path = os.path.join(folder_path, img_filename)

            # Benzersiz ID: "IHA_adi__dosya_adi"
            # Boşluk ve özel karakter problemine karşı normalize et
            safe_uav  = uav_name.replace(" ", "_").replace("/", "-")
            safe_file = img_filename.replace(" ", "_")
            doc_id    = f"{safe_uav}__{safe_file}"

            # Zaten eklendiyse atla
            if doc_id in existing_ids:
                total_skipped += 1
                continue

            try:
                # Letterbox + RGB dönüşümü uygulanmış görsel
                pil_img = prepare_for_clip(img_path)

                # Normalize edilmiş CLIP vektörü
                embedding_np = model.encode(pil_img, convert_to_numpy=True)
                norm = np.linalg.norm(embedding_np)
                if norm > 0:
                    embedding_np = embedding_np / norm
                embedding: list[float] = embedding_np.tolist()

                # ChromaDB'ye ekle
                collection.add(
                    ids        = [doc_id],
                    embeddings = [embedding],
                    metadatas  = [{
                        "isim"       : uav_name,
                        "aciklama"   : aciklama[:500],   # ChromaDB 512-char önerir
                        "dosya_adi"  : img_filename,
                        "dosya_yolu" : img_path,
                        "kaynak_url" : kaynak,
                        "dil"        : uav_info.get("language_used") or "bilinmiyor",
                    }],
                    documents  = [doc_id],  # arama/filtreleme için yedek metin alanı
                )

                existing_ids.add(doc_id)
                total_added += 1
                print(f"    [OK] {img_filename}")

            except Exception as e:
                total_errors += 1
                print(f"    [!!] HATA  {img_filename}: {e}")

        print()

    # -----------------------------------------------------------------
    # ÖZET
    # -----------------------------------------------------------------
    print("=" * 60)
    print(f"  TAMAMLANDI")
    print("=" * 60)
    print(f"  Yeni eklenen vektor  : {total_added}")
    print(f"  Onceden mevcut (atl) : {total_skipped}")
    print(f"  Hata                 : {total_errors}")
    print(f"  Koleksiyondaki TOPLAM: {collection.count()}")
    print("=" * 60)


# -----------------------------------------------------------------
# CALISTIR
# -----------------------------------------------------------------
if __name__ == "__main__":
    build_vector_db()
