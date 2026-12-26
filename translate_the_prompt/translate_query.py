from langdetect import DetectorFactory, detect_langs
from deep_translator import GoogleTranslator, MyMemoryTranslator #MyMemoryTranslator genel çevrilmiş bir veri tabanından dönüş yapar


class Translate_Prompt:
    # langdetect'in kısa kodlarını MyMemory'nin beklediği formata çeviren harita
    LANG_MAP = {
        'tr': 'tr-TR',
        'de': 'de-DE',
        'fr': 'fr-FR',
        'es': 'es-ES',
        'ru': 'ru-RU',
        'ar': 'ar-SA',
    }

    def __init__(self, prompt=None):
        DetectorFactory.seed = 0

    def translate_query(self, prompt: str):
        try:
            predictions = detect_langs(prompt)
            top_lang = predictions[0].lang
            top_pred = predictions[0].prob

            if top_pred < 0.80:
                top_lang = 'tr'
        except Exception:
            top_lang = 'tr'

        if top_lang != 'en':
            try:
                source_lang = self.LANG_MAP.get(top_lang, 'tr-TR')
                translated_prompt = MyMemoryTranslator(
                source=source_lang,
                    target='en-GB'
                    ).translate(prompt)
            except Exception as mm_err:
                print(f"MyMemoryTranslator hatası (orijinal metinle devam ediliyor): {mm_err}")
                translated_prompt = prompt
            
        else:
            return top_lang, prompt

        return top_lang, translated_prompt