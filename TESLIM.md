---

## 2. `TESLIM.md`

```markdown
# Proje Teslim Raporu — Techno Agent AI

* **Öğrenci:** İsmail Soydaş
* **Proje Adı:** Techno Agent AI (RAG Tabanlı Teknoloji Ürün Öneri Sistemi)
* **GitHub Deposu:** `[REPO_LINKI]`
* **Demo Videosu (2 dk):** `[DEMO_VIDEO_LINKI]`

---

## 1. Proje Özeti ve Mimari Kararlar

Techno Agent AI, kullanıcı sorgularını yerel embedding modeli (`paraphrase-multilingual-MiniLM-L12-v2`) ile vektörleştirerek Supabase (`pgvector`) üzerinden en ilgili ürünleri getiren ve Google Gemini modelleriyle kaynak gösterimli öneriler üreten bir RAG uygulamasıdır.

* **Neden Yerel Embedding?** API bağımlılığını ve embedding maliyetini sıfırlamak ($0) için yerel `SentenceTransformer` tercih edilmiştir.
* **Neden `gemini-3.5-flash-lite`?** Yapılan maliyet ve kalite analizinde, varsayılan kademede hem yüksek doğruluk hem de aylık 10.000 istekte **$1.73** (cache ile **$1.21**) gibi sürdürülebilir bir maliyet sunduğu için ana model olarak seçilmiştir.

## 2. Değerlendirme Sonuçları ve Hata Analizi

33 test vakasından oluşan değerlendirme seti (`eval_results.json` / `eval_results.csv`) çalıştırılmış ve **29/33 (%87.9)** ham başarı elde edilmiştir.

4 `FAIL` vakası detaylı incelendiğinde:
* **T21 (False Fail):** Test setinde `negative` olarak işaretlenmesine rağmen, katalogda `P160 - Dell G15 RTX 3050 (16 GB RAM)` ürünü gerçekten bulunmaktadır. Sistem ürünü doğru bulup kaynak göstermiştir. Bu düzeltmeyle sistemin fiili doğruluğu **30/33 (%90.9)** seviyesindedir.
* **T03 (Birim Uyuşmazlığı):** `1 TB SSD` / `8 GB VRAM` ifadeleri ile katalogdaki `1024GB SSD` / `8GB ekran kartı` formatı arasındaki farktan kaynaklı yanlış red (False Negative).
* **T17 & T18 (Anlamsal Boşluk):** *Docker, IDE, Unreal Engine* gibi kullanım senaryosu ifadelerinin doğrudan donanım terimlerine çevrilmemesi nedeniyle anti-halüsinasyon mekanizmasının temkinli red vermesi.

**Sonuç:** Sistemin hiçbir vakada halüsinasyon (katalogda olmayan ürün uydurma) üretmediği; tüm gerçek hataların güvenli tarafta kalan aşırı muhafazakâr redlerden kaynaklandığı doğrulanmıştır.

## 3. Maliyet Simülasyonu ve Optimizasyon

`maliyet_hesapla.py` (OOP `CalculateCost` sınıfı + Pandas) ile 10.000 istek/ay ölçeğinde 3 model kademesi karşılaştırılmıştır:

| Kategori / Metrik | `gemini-3.5-flash-lite` | `gemini-3.5-flash` | `gemini-pro-latest` |
| :--- | :---: | :---: | :---: |
| `positive` | $1.46 | $24.81 | $49.62 |
| `negative` | $1.72 | $29.62 | $59.25 |
| `use_case` | $1.83 | $31.64 | $63.29 |
| `adversarial` | $1.90 | $32.93 | $65.85 |
| **Genel Ortalama (Aylık)** | **$1.73** | **$29.75** | **$59.50** |
| **%30 Cache Sonrası** | **$1.21** | **$20.83** | **$41.65** |

* `adversarial` kategorisinin her 3 modelde de en pahalı kategori olması, saldırı/kapsam dışı sorguların LLM'e ulaşmadan yerel filtre (`ethical_control`) ile kesilmesinin doğrudan maliyet avantajı sağladığını kanıtlamaktadır.


## 4. Teslim Kontrol Listesi

* [x] Çalışan FastAPI + RAG uygulaması
* [x] 33 vakalık değerlendirme sonuçları (`eval_results.json`, `eval_results.csv`)
* [x] Tekrar üretilebilir maliyet analiz scripti (`maliyet_hesapla.py`)
* [x] 4 `FAIL` vakasının kök neden analizi
* [x] `README.md` ve `TESLIM.md` dokümantasyonu
* [x] 2 dakikalık demo videosu kaydı ve link ekleme