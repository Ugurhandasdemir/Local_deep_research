import weaviate
from weaviate.classes.config import Configure, DataType, Property
from sentence_transformers import SentenceTransformer
import json
import os
import time

# Yol sabit değil; repo nereye klonlanırsa orada çalışsın (LDR_KOK ile geçersiz kılınır)
REPO_KOK = os.environ.get("LDR_KOK", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Weaviate'e bağlan
client = weaviate.connect_to_local()

print("✓ Weaviate'e bağlanıldı")

# Eski collection'ı sil (varsa)
try:
    client.collections.delete("Documents")
    print("✓ Eski collection silindi")
except Exception as e:
    print(f"  ! Weaviate eski collection silinemedi: {e}", flush=True)

# Collection oluştur
client.collections.create(
    name="Documents",
    properties=[
        Property(name="metin", data_type=DataType.TEXT),
        Property(name="chunk_id", data_type=DataType.INT),
        Property(name="doc_id", data_type=DataType.INT),
        Property(name="filename", data_type=DataType.TEXT),
        Property(name="filepath", data_type=DataType.TEXT),
    ],
    vectorizer_config=Configure.Vectorizer.none(),  # Manuel embedding kullanacağız
)

print("✓ Collection oluşturuldu")

# JSON dosyasını oku
json_dosya_yolu = os.path.join(REPO_KOK, "metin_dosyasi.json")

if not os.path.exists(json_dosya_yolu):
    print(f"HATA: {json_dosya_yolu} dosyası bulunamadı!")
    client.close()
    exit()

with open(json_dosya_yolu, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Dökümanları çıkar
documents = data.get("documents", [])
print(f"✓ Toplam {len(documents)} adet döküman bulundu")


def metni_parcala(metin, chunk_size=500, overlap=100):
    """Metni çakışmalı parçalara böl"""
    parcalar = []
    kelimeler = metin.split()
    
    for i in range(0, len(kelimeler), chunk_size - overlap):
        parca = ' '.join(kelimeler[i:i + chunk_size])
        if len(parca.strip()) > 50:
            parcalar.append(parca.strip())
    
    return parcalar


# Embedding modeli
model = SentenceTransformer("all-MiniLM-L6-v2")

# Tüm parçaları topla
tum_veriler = []

for doc in documents:
    doc_id = doc.get("id", 0)
    filename = doc.get("filename", "")
    filepath = doc.get("filepath", "")
    full_text = doc.get("full_text", "")
    
    if not full_text or len(full_text.strip()) < 50:
        print(f"⚠ Atlanan döküman (boş veya çok kısa): {filename}")
        continue
    
    # Metni parçala
    parcalar = metni_parcala(full_text, chunk_size=300, overlap=50)
    
    for chunk_idx, parca in enumerate(parcalar):
        tum_veriler.append({
            "metin": parca,
            "chunk_id": chunk_idx,
            "doc_id": doc_id,
            "filename": filename,
            "filepath": filepath
        })

print(f"✓ Toplam {len(tum_veriler)} adet metin parçası oluşturuldu\n")

# Weaviate'e batch halinde ekle
collection = client.collections.get("Documents")
batch_size = 100
total_added = 0

print("📝 Veri ekleniyor...")
start_time = time.time()

for i in range(0, len(tum_veriler), batch_size):
    batch_veriler = tum_veriler[i:i+batch_size]
    
    # Batch için embedding'leri oluştur
    batch_metinler = [v["metin"] for v in batch_veriler]
    embeddings = model.encode(batch_metinler)
    
    # Weaviate'e ekle
    with collection.batch.dynamic() as batch:
        for j, veri in enumerate(batch_veriler):
            batch.add_object(
                properties={
                    "metin": veri["metin"],
                    "chunk_id": veri["chunk_id"],
                    "doc_id": veri["doc_id"],
                    "filename": veri["filename"],
                    "filepath": veri["filepath"]
                },
                vector=embeddings[j].tolist()
            )
    
    total_added += len(batch_veriler)
    print(f"✓ {total_added}/{len(tum_veriler)} parça eklendi...")

insert_time = time.time() - start_time

print(f"\n{'='*60}")
print(f"✓ {len(tum_veriler)} adet veri başarıyla Weaviate'e kaydedildi!")
print(f"✓ Toplam ekleme zamanı: {insert_time:.2f}s")
print(f"{'='*60}")

# Collection bilgisi
agg = collection.aggregate.over_all(total_count=True)
print("\n📊 Collection Bilgisi:")
print("   Collection adı: Documents")
print(f"   Toplam kayıt: {agg.total_count}")

client.close()
print("✓ Weaviate bağlantısı kapatıldı")