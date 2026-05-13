import json

with open('uav_analysis_app.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        
        if 'def analyze_uav' in source and 'import time' not in source:
            # We will use simple string replacement to inject timing code
            source = source.replace('def analyze_uav(image_input, video_input: str, user_question: str):',
                                    'import time\ndef analyze_uav(image_input, video_input: str, user_question: str):\n    start_total_time = time.time()\n')
            
            source = source.replace('return None, "", "", "⚠️ Lütfen bir görsel veya video yükleyin."',
                                    'return None, "", "", "⚠️ Lütfen bir görsel veya video yükleyin.", ""')
            
            source = source.replace('return None, "", "", "⚠️ Lütfen bir soru girin."',
                                    'return None, "", "", "⚠️ Lütfen bir soru girin.", ""')
            
            source = source.replace('return None, "", "", "❌ Videoda hiçbir karede İHA/SİHA tespit edilemedi."',
                                    'return None, "", "", "❌ Videoda hiçbir karede İHA/SİHA tespit edilemedi.", ""')
            
            source = source.replace('cropped_np, annotated_np = detect_and_crop(image_np)',
                                    't0 = time.time()\n        cropped_np, annotated_np = detect_and_crop(image_np)\n        det_time = time.time() - t0')
            
            source = source.replace('return annotated_pil, "", "", "⚠️ Görselde İHA/SİHA tespit edilemedi. Lütfen daha net bir görsel deneyin."',
                                    'return annotated_pil, "", "", "⚠️ Görselde İHA/SİHA tespit edilemedi. Lütfen daha net bir görsel deneyin.", ""')
            
            source = source.replace('embedding = embed_with_clip(cropped_np)',
                                    't1 = time.time()\n        embedding = embed_with_clip(cropped_np)\n        vec_time = time.time() - t1')
            
            source = source.replace('match     = query_chromadb(embedding)',
                                    't2 = time.time()\n        match     = query_chromadb(embedding)\n        search_time = time.time() - t2')
            
            source = source.replace('llm_answer = query_llm(uav_name, uav_desc, user_question.strip())',
                                    't3 = time.time()\n        llm_answer = query_llm(uav_name, uav_desc, user_question.strip())\n        llm_time = time.time() - t3')
            
            source = source.replace('return annotated_pil, system_match_text, report_text, status_text',
                                    'total_time = time.time() - start_total_time\n        timing_metrics = f"⏱️ Tespit ve Kırpma Süresi: {det_time:.3f} sn\\n⏱️ CLIP Vektörleştirme ve Arama Süresi: {(vec_time + search_time):.3f} sn\\n🚀 Uçtan Uca Toplam Yanıt Süresi: {total_time:.3f} sn"\n        return annotated_pil, system_match_text, report_text, status_text, timing_metrics')
            
            source = source.replace('return None, "", "", f"❌ Hata oluştu: {str(e)}"',
                                    'return None, "", "", f"❌ Hata oluştu: {str(e)}", ""')
            
            # Update the cell's source, split back into list
            cell['source'] = [line + '\n' for line in source.split('\n')]
            # Fix the last element which might have an extra newline
            if cell['source']:
                cell['source'][-1] = cell['source'][-1].rstrip('\n')

        # Update Gradio Interface to show the metrics
        if 'def build_gradio_interface' in source and 'timing_output' not in source:
            source = source.replace('status_output = gr.Textbox(label="Durum", lines=1, interactive=False, elem_id="system-status")',
                                    'status_output = gr.Textbox(label="Durum", lines=1, interactive=False, elem_id="system-status")\n                timing_output = gr.Textbox(label="⏱️ Performans Metrikleri", lines=3, interactive=False)')
            
            source = source.replace('outputs=[annotated_output, match_output, report_output, status_output],',
                                    'outputs=[annotated_output, match_output, report_output, status_output, timing_output],')
            
            cell['source'] = [line + '\n' for line in source.split('\n')]
            if cell['source']:
                cell['source'][-1] = cell['source'][-1].rstrip('\n')

with open('uav_analysis_app.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
