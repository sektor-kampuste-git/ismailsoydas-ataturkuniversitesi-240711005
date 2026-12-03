from langdetect import DetectorFactory, detect_langs
from deep_translator import GoogleTranslator

class Translate_Prompt:
    def __init__(self,prompt):
        self.prompt = prompt
        DetectorFactory.seed = 0
    
    def translate_query(self,prompt):
        predictions = detect_langs(prompt)
        top_lang = predictions[0].lang
        top_pred = predictions[0].prob

        try:
            if top_pred < 0.80:
                top_lang = 'tr'

        except Exception:
            top_lang = 'tr'

        if top_lang != 'en':
            translated_prompt = GoogleTranslator(source='auto',target='en').translate(prompt)

        else:
            translated_prompt = prompt

        return top_lang,translated_prompt
    