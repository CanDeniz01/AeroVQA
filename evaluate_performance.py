import os
import time
import numpy as np
import cv2
from pathlib import Path
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
import chromadb
from PIL import Image

# =========================================================================
# AYARLAR VE YOLLAR
# =========================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
CHROMA_DB_PATH = os.path.join(BASE_DIR, "uav_database", "chroma_db")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "uav_database") # İdeal olarak ayrı bir 'test' klasörü olmalıdır
YOLO_DATA_YAML = os.path.join(BASE_DIR, "data.yaml") # YOLO mAP testi için gereken YAML dosyası

COLLECTION_NAME = "uav_collection"
CLIP_MODEL_NAME = "clip-ViT-L-14"
CLIP_SIZE = 224

# =========================================================================
# MODEL YÜKLEME FONKSİYONLARI
# =========================================================================
def load_yolo():
    return YOLO(YOLO_MODEL_PATH)

def load_clip():
    return SentenceTransformer(CLIP_MODEL_NAME)

def load_chromadb():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_collection(name=COLLECTION_NAME)

# =========================================================================
# YARDIMCI FONKSİYONLAR (PIPELINE)
# =========================================================================
def detect_and_crop(model, image: np.ndarray):
    results = model(image, conf=0.30, verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None
    
    boxes = results[0].boxes
    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().astype(int)
    
    h, w = image.shape[:2]
    margin_x, margin_y = int((x2 - x1) * 0.20), int((y2 - y1) * 0.20)
    
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(w, x2 + margin_x), min(h, y2 + margin_y)
    
    return image[y1:y2, x1:x2]

def letterbox_image(img_bgr, size=CLIP_SIZE):
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x_off, y_off = (size - nw) // 2, (size - nh) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas

# =========================================================================
# 1. YOLOV8 MAP@0.50 HESAPLAMASI
# =========================================================================
def evaluate_yolo_map():
    print("\n" + "="*50)
    print("1. YOLOv8 Nesne Tespiti Başarı Metrikleri (mAP@0.50)")
    print("="*50)
    
    if not os.path.exists(YOLO_DATA_YAML):
        print(f"⚠️ YOLO validasyon veriseti '{YOLO_DATA_YAML}' bulunamadı.")
        print("mAP hesaplamak için 'data.yaml' gereklidir (train ve val yollarını içermelidir).")
        return
    
    print("[YOLO] Validasyon seti üzerinde değerlendirme yapılıyor...")
    model = load_yolo()
    
    # split='val' veya split='test' ile test setini değerlendirebilirsiniz
    results = model.val(data=YOLO_DATA_YAML, split='val') 
    map50 = results.box.map50
    print(f"✅ YOLOv8 mAP@0.50 Değeri: %{map50 * 100:.2f}")

# =========================================================================
# 2. VEKTÖREL ARAMA (TOP-1 / TOP-3) & HIZ METRİKLERİ
# =========================================================================
def evaluate_vector_search_and_latency():
    print("\n" + "="*50)
    print("2. Vektörel Arama Doğruluğu & Sistem Hız Metrikleri")
    print("="*50)
    
    yolo_model = load_yolo()
    clip_model = load_clip()
    collection = load_chromadb()
    
    if collection.count() == 0:
        print("⚠️ ChromaDB veritabanı boş! Lütfen önce veritabanını oluşturun.")
        return

    # Değerlendirilecek resimler (Test veri setiniz varsa klasör yolunu güncelleyin)
    # Burada örnek olması için uav_database içindeki resimleri kullanıyoruz.
    # Gerçek dünya senaryosunda bu veriler ChromaDB'de OLMAYAN test resimleri olmalıdır.
    classes = [d for d in os.listdir(TEST_IMAGES_DIR) if os.path.isdir(os.path.join(TEST_IMAGES_DIR, d)) and d != "chroma_db"]
    
    total_samples = 0
    top1_correct = 0
    top3_correct = 0
    
    time_detection = []
    time_vectorization = []
    time_search = []
    
    print(f"[Test] {len(classes)} farklı sınıf üzerinden değerlendirme başlıyor...\n")
    
    for class_name in classes:
        class_dir = os.path.join(TEST_IMAGES_DIR, class_name)
        images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        for img_name in images: # Hızlı test için dilerseniz images[:5] yapabilirsiniz
            img_path = os.path.join(class_dir, img_name)
            
            # --- 1. Adım: Nesne Tespiti ve Kırpma ---
            t0 = time.time()
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
            
            cropped = detect_and_crop(yolo_model, img_bgr)
            det_time = time.time() - t0
            time_detection.append(det_time)
            
            if cropped is None:
                continue # Tespit edilemediyse aramaya girme
            
            # --- 2. Adım: CLIP Vektörleştirme ---
            t1 = time.time()
            squared = letterbox_image(cropped)
            pil_img = Image.fromarray(cv2.cvtColor(squared, cv2.COLOR_BGR2RGB))
            
            embedding_np = clip_model.encode(pil_img, convert_to_numpy=True)
            norm = np.linalg.norm(embedding_np)
            if norm > 0: embedding_np /= norm
            embedding = embedding_np.tolist()
            vec_time = time.time() - t1
            time_vectorization.append(vec_time)
            
            # --- 3. Adım: ChromaDB Arama ---
            t2 = time.time()
            # Top-3 sonuç almak için n_results=3 yapıyoruz
            results = collection.query(
                query_embeddings=[embedding],
                n_results=3,
                include=["metadatas"]
            )
            search_time = time.time() - t2
            time_search.append(search_time)
            
            # --- Değerlendirme (Doğruluk Kontrolü) ---
            total_samples += 1
            if results and results["metadatas"] and len(results["metadatas"][0]) > 0:
                retrieved_names = [meta.get("isim", "") for meta in results["metadatas"][0]]
                
                # Sınıf adı (class_name) ile ChromaDB'den dönen 'isim' eşleşiyor mu?
                # NOT: Gerçek veride class_name ile meta['isim'] yapıları tam eşleşmelidir.
                
                # Top-1 Kontrolü
                if class_name in retrieved_names[0]:
                    top1_correct += 1
                
                # Top-3 Kontrolü
                if any(class_name in name for name in retrieved_names):
                    top3_correct += 1

    if total_samples == 0:
        print("⚠️ Değerlendirme için görsel bulunamadı veya tespit yapılamadı.")
        return

    # --- Sonuçların Yazdırılması ---
    top1_acc = (top1_correct / total_samples) * 100
    top3_acc = (top3_correct / total_samples) * 100
    
    avg_det = np.mean(time_detection)
    avg_vec = np.mean(time_vectorization)
    avg_search = np.mean(time_search)
    avg_vec_search_total = avg_vec + avg_search
    
    # LLM Süresi uygulamada anlık olarak ölçülmektedir, burada tahmini bir ekleme yapıyoruz
    # veya Gradio arayüzünde ölçülebilir.
    estimated_llm_time = 1.50 # Saniye (Groq llama-3.3 genelde 1-2 sn sürer)
    e2e_time = avg_det + avg_vec_search_total + estimated_llm_time
    
    print(f"📊 Toplam Değerlendirilen Görsel Sayısı: {total_samples}")
    print(f"✅ Vektörel Arama Top-1 Doğruluğu: %{top1_acc:.2f} ({top1_correct}/{total_samples})")
    print(f"✅ Vektörel Arama Top-3 Doğruluğu: %{top3_acc:.2f} ({top3_correct}/{total_samples})")
    print("-" * 50)
    print(f"⏱️ Ortalama Tespit ve Kırpma Süresi: {avg_det:.4f} saniye")
    print(f"⏱️ CLIP Vektörleştirme Süresi: {avg_vec:.4f} saniye")
    print(f"⏱️ ChromaDB Arama Süresi: {avg_search:.4f} saniye")
    print(f"⏱️ Toplam Vektörleştirme + Arama: {avg_vec_search_total:.4f} saniye")
    print(f"🚀 Uçtan Uca Ortalama Sistem Süresi (LLM tahmini dahil): {e2e_time:.4f} saniye")
    print("="*50)

if __name__ == "__main__":
    print("İHA Analiz Sistemi - Performans ve Doğruluk Değerlendirmesi")
    evaluate_yolo_map()
    evaluate_vector_search_and_latency()
