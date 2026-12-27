---
title: Techno Agent AI
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.9.1"
app_file: app.py
pinned: false
---



# Techno Agent AI — RAG Tabanlı Teknoloji Ürün Öneri Asistanı

Techno Agent AI, kullanıcıların teknik özellik veya kullanım senaryosu bazlı bilgisayar/teknoloji ürünü arayışlarına **katalog kaynaklı (grounding)** ve **halüsinasyon korumalı** yanıtlar üreten FastAPI tabanlı bir Retrieval-Augmented Generation (RAG) sistemidir.

## Temel Özellikler

* **Hibrit Arama & Vektör Tabanı:** Yerel `SentenceTransformer` (`paraphrase-multilingual-MiniLM-L12-v2`) embedding modeli ve Supabase (`pgvector`) ile anlamsal arama; `TfidfVectorizer` + `LogisticRegression` kalite skorlama desteği.
* **Kademeli LLM Mimarisi:** Sorgu karmaşıklığına göre Google Gemini modelleri (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-pro-latest`) arasında esnek geçiş.
* **Kaynak Gösterimi ve Halüsinasyon Kontrolü:** Önerilen her ürün katalog ID'si (`[Kaynak: P160 - ...]`) ile desteklenir; katalogda olmayan ürünler için uydurma bilgi yerine güvenli red yanıtı verilir.
* **Etik & Güvenlik Filtresi:** Kapsam dışı ve saldırı (`adversarial`) amaçlı sorgulara karşı ön kontrol mekanizması.
* **Otomatik Değerlendirme ve Maliyet Analizi:** 33 vakalık otomatik test seti (`eval_results.json`) ve Pandas tabanlı OOP maliyet simülasyonu (`maliyet_hesapla.py`).

## Teknoloji Yığını

* **Backend:** Python, FastAPI, Pydantic
* **Yapay Zeka & NLP:** Google Gemini API, SentenceTransformers, Scikit-learn (`TfidfVectorizer`, `LogisticRegression`)
* **Veritabanı:** Supabase (`pgvector`)
* **Veri Analizi:** Pandas

## Kurulum ve Çalıştırma

1. Depoyu klonlayın ve sanal ortam oluşturun:
   ```bash
   git clone <REPO_LINKI>
   cd Tecno_Agent
   python -m venv venv
   source venv/bin/activate ``` # Windows: venv\Scripts\activate


2. **Bağımlılıkları Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ortam Değişkenlerini (`.env`) Ayarlayın:**
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   SUPABASE_URL=your_supabase_url
   SUPABASE_KEY=your_supabase_key
   ```

4. **API Sunucusunu Başlatın** 
   ```bash
   uvicorn main:app --reload
   ```

5. **Maliyet analizini yeniden çalıştırmak/üretmek için**
   ```bash
   python maliyet_hesapla.py
   ```
## Değerlendirme (Evaluation) Özeti

Sistem; positive, negative, use_case ve adversarial kategorilerini kapsayan 33 test vakası üzerinde değerlendirilmiştir.

- **Ham Başarı Oranı:** 29 / 33 (%87.9)
- **Fiili Başarı Oranı:** 30 / 33 (%90.9) — T21 vakasının katalogda mevcut bir ürün için yanlışlıkla negative etiketlendiği tespit edilmiştir.
- **Halüsinasyon Oranı:** %0 (Kalan 3 hata uydurma ürün önerisi değil, aşırı muhafazakâr red / False Negative kaynaklıdır.)


## Hata Analizi (4 FAIL Vakası)

| Test (ID) | Kategori | Kök Neden | Önerilen İyileştirme |
| :--- | :---: | :--- | :--- |
| T03 | positive | Birim/terminoloji uyuşmazlığı (1 TB SSD ↔ 1024GB SSD, VRAM ↔ ekran kartı) nedeniyle yanlış red. | Sorgu normalizasyonu katmanı eklenmesi. |
| T17 | use_case | Anlamsal boşluk (Docker, IDE, tarayıcı sekmesi ifadelerinin donanım özellikleriyle doğrudan örtüşmemesi). | RAG öncesi hafif Query Expansion adımı. |
| T18 | use_case | Anlamsal boşluk (3D modelleme, Unreal Engine iş yüklerinin katalogdaki ham teknik özelliklerle eşleşmemesi). | Query Rewriting ile donanım terimlerine çevrim. | 
| T21 | negative | Test Seti Etiket Hatası (False Fail): İstenen RTX 3050 + 16 GB RAM ürün (P160 - Dell G15) katalogda mevcut olup sistem tarafından kaynak gösterilerek doğru önerilmiştir. | Test veri setindeki T21 etiketinin positive olarak güncellenmesi. |

## Maliyet Analizi (10.000 İstek / Ay)

maliyet_hesapla.py ile gerçek değerlendirme çıktıları üzerinden (sistem/bağlam = 670 token, karakter / 3.5 oranı) hesaplanan aylık maliyetler:

| Model Kademesi | Aylık Maliyet | İstek Başı Ortalama | %30 Cache Sonrası | Karar |
| :--- | :---: | :---: | :---: | :--- |
| gemini-3.5-flash-lite | **$1.73** | **$0.00017** | **$1.21** | **Varsayılan** (flash'tan ~17x, pro'dan ~34x ucuz) |
| gemini-3.5-flash | **$29.75** | **$0.00298** | **$20.83** | **Orta kademe yedek** |
| gemini-pro-latest | **$59.50** | **$0.00595** | **$41.65** | **Bu görev için gereksiz maliyetli** |


### Optimizasyon Kaldıraçları:

1. **Yerel Embedding:** SentenceTransformer yerel çalıştığı için embedding maliyeti $0.

2. **Önbellekleme (Cache):** Sık sorulan sorgularda %30 önbellek isabeti ile aylık maliyet $1.21 seviyesine iner. 

3. **Yerel Ön Filtre:** Tüm modellerde en yüksek maliyetli kategori adversarial (red açıklamalarının uzunluğu nedeniyle) çıkmıştır. Saldırı sorgularını yerel filtreyle kesmek ve max_tokens sınırı koymak doğrudan maliyet tasarrufu sağlar.


## Ekran Görüntüleri 

### 1. Doğrudan Teknik Özellik Sorgusu (Kaynak Gösterimi)
![Techno Agent AI Örnek Yanıt 1-](docs/ekran_goruntusu_1.png)

### 2. Kullanım Senaryosu ve Esnek Kriterli Tavsiye
![Techno Agent AI Örnek Yanıt 2-](docs/ekran_goruntusu_2.png)
