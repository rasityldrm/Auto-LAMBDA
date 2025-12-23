# 🏭 Auto-LAMBDA: Akıllı Görsel Analiz ve Otomasyon Aracı

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![Gradio](https://img.shields.io/badge/Gradio-UI-orange) ![OpenAI](https://img.shields.io/badge/OpenAI-GPT4-green) ![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)

**Auto-LAMBDA**, akademik bir çalışma olan *Wang et al. (EMNLP 2024)* makalesindeki **LAMBDA (Low-Resource Data Augmentation)** mimarisini temel alan, gelişmiş bir görsel analiz ve veri zenginleştirme otomasyonudur.

Bu araç, standart görsel altyazılamanın (captioning) ötesine geçerek, resimleri parçalara ayırır, detayları yakalar ve Büyük Dil Modelleri (LLM) kullanarak **tutarlı, detaylı ve halüsinasyondan arındırılmış** betimlemeler üretir.

---

## ⚙️ Nasıl Çalışır? (Mimari)

Sistem, **"Gözlemci (Observer)"** ve **"Editör (Editor)"** olmak üzere iki farklı yapay zeka katmanının iş birliği ile çalışır:

### 1. Adım: İnce Taneli Görsel Parçalama (Fine-Grained Vision)
Sistem, yüklenen görseli **5 farklı bölgeye** ayırır:
* **Makro Seviye:** Resmin tamamı (Global Context).
* **Mikro Seviye:** Resmi 4 eşit kareye böler (Sol Üst, Sağ Üst, Sol Alt, Sağ Alt).

### 2. Adım: Gözlem ve Tespit (BLIP Model)
Her bir parça, **Salesforce BLIP** (Bootstrapping Language-Image Pre-training) modeli tarafından bağımsız olarak analiz edilir. Bu sayede, resmin köşesinde kalmış küçük bir "vazo" veya "kitaplık" detayı bile yakalanır.

### 3. Adım: Akıllı Birleştirme ve Filtreleme (Smart Merge w/ GPT-4o)
BLIP modelinden gelen ham veriler (örneğin: *"sol üstte bir kanepe", "tam görünümde bir oda"*), OpenAI GPT-4o modeline gönderilir. Özel olarak tasarlanmış **"Smart Prompt"** sayesinde sistem şunları yapar:
* **Tekrarları Siler:** ("Salonda bir salon var" gibi hataları engeller).
* **Yansıma Kontrolü:** Aynadaki yansımaları gerçek obje sanma hatalarını (örn: salonda mutfak görmek) bağlam analiziyle süzer.
* **Cümle Zenginleştirme:** Parçalardan gelen detayları (renkler, objeler) ana cümleye dilbilgisi kurallarına uygun şekilde entegre eder.

---

## 🚀 Özellikler

* **🕵️ Detaylı Analiz:** Tek bir bakışta görülemeyen küçük objeleri yakalar.
* **🧠 Mantık Süzgeci:** Görüntü işleme modellerinin sık yaptığı hataları LLM mantığıyla düzeltir.
* **🖥️ Dashboard Arayüzü:** Gradio tabanlı modern arayüz ile görsel parçaları, logları ve sonucu aynı ekranda gösterir.
* **⚡ PyTorch Tabanlı:** TensorFlow çakışmalarından arındırılmış, optimize edilmiş altyapı.
* **📝 Log Sistemi:** Arka planda modelin ne düşündüğünü "Terminal" ekranında canlı izleme imkanı.

---

## 🛠️ Kurulum

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyin.

### 1. Gereksinimler
* Python 3.10 veya üzeri
* Bir OpenAI API Anahtarı (Kredi yüklü olmalıdır)
* (Önerilen) NVIDIA GPU (CUDA) - *Zorunlu değildir, CPU ile de çalışır ancak yavaştır.*

### 2. Kütüphanelerin Yüklenmesi
Proje dizininde terminali açın ve gerekli paketleri yükleyin:

```bash
pip install -r requirements.txt