import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import gradio as gr
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from openai import OpenAI 
import time


print("Sistem Başlatılıyor...")
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", use_fast=False)
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

def otomasyon_baslat(image, api_key):
    if not api_key:
        yield None, " HATA: API Key eksik.", "", ""
        return
    if image is None:
        yield None, " HATA: Resim yükleyin.", "", ""
        return

    log_stream = " AKILLI ANALİZ BAŞLATILIYOR...\n"
    yield None, log_stream, "", "" 
    

    raw_image = image.convert('RGB')
    width, height = raw_image.size
    w_mid, h_mid = width // 2, height // 2
    
    patches_data = [] 
    crop_map = {
        "Tam Görünüm (Global)": raw_image,
        "Sol Üst": raw_image.crop((0, 0, w_mid, h_mid)),
        "Sağ Üst": raw_image.crop((w_mid, 0, width, h_mid)),
        "Sol Alt": raw_image.crop((0, h_mid, w_mid, height)),
        "Sağ Alt": raw_image.crop((w_mid, h_mid, width, height))
    }
    
    observations = []
    

    for name, patch in crop_map.items():
        inputs = processor(patch, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(out[0], skip_special_tokens=True)
        
        log_stream += f"   -> {name}: {caption}\n"
        observations.append(f"- {name}: {caption}")
        patches_data.append((patch, f"{name}\n{caption}"))
        yield patches_data, log_stream, "", ""


    log_stream += "ADIM 3: Veriler ayıklanıyor ve birleştiriliyor...\n"
    yield patches_data, log_stream, "Düşünülüyor...", ""

    try:
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
        Aşağıda bir resmin parçalarından gelen ham veriler var. Bu verilerde tekrarlar ve hatalı yorumlar olabilir.
        
        GİRDİLER:
        {chr(10).join(observations)}
        
        GÖREVİN (Çok Dikkatli Ol):
        1. "Tam Görünüm" ana bağlamdır. Diğerleri detaydır.
        2. TEKRARLARI SİL: Eğer ana cümlede "oturma odası" varsa, parçalardan gelen "oturma odası" bilgisini tekrar ekleme.
        3. DETAYLARI BİRLEŞTİR: Parçalarda geçen *yeni* nesneleri (vazo, yastık, ayna, tablo vb.) ana sahneye mantıklıca yerleştir.
        4. HATALARI SÜZ: Resim parçalandığı için model bazen yansımaları (ayna) veya kesik görüntüleri yanlış yorumlayabilir (örneğin salonda mutfak görmesi). Eğer bağlamla çok uyumsuz bir oda ismi (banyo/mutfak) geçiyorsa ve emin değilsen bunu yazma.
        5. SONUÇ: Tek, akıcı, Türkçe ve dilbilgisi açısından kusursuz bir cümle olsun.
        
        Örnek İyi Çıktı:
        "Modern bir oturma odasında L şeklinde gri bir kanepe, orta sehpa, duvarda büyük bir ayna ve ahşap sandalyeli bir yemek masası bulunmaktadır."
        """
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Sen titiz bir editörsün. Hatalı ve tekrarlı verileri temizleyip tek cümle kurarsın."},
                {"role": "user", "content": prompt}
            ],
            stream=True 
        )
        
        final_text = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                final_text += chunk.choices[0].delta.content
                yield patches_data, log_stream, final_text, prompt
                
    except Exception as e:
        yield patches_data, log_stream, str(e), ""


with gr.Blocks(title="Auto-LAMBDA (Smart)") as demo:
    gr.Markdown("# Auto-LAMBDA: Akıllı Birleştirme Modu")
    
    with gr.Row():
        with gr.Column(scale=1):
            input_img = gr.Image(type="pil", height=300, label="Resim Yükle")
            input_api = gr.Textbox(label="OpenAI API Key", type="password")
            start_btn = gr.Button("Analiz Et", variant="primary")
            log_output = gr.Code(label="Log", lines=10)
        
        with gr.Column(scale=2):
            gallery_output = gr.Gallery(label="Görsel Parçalar", columns=3, height=300)
            final_output = gr.Textbox(label="Sonuç Cümlesi", lines=4)
            debug_prompt_output = gr.Textbox(visible=False) 

    start_btn.click(
        otomasyon_baslat, 
        inputs=[input_img, input_api], 
        outputs=[gallery_output, log_output, final_output, debug_prompt_output] 
    )

if __name__ == "__main__":
    demo.launch()