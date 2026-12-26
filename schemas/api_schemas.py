from google import genai
from google.genai import types
from openai import OpenAI , APIError,RateLimitError
import os

from pydantic_some_data import GeminiConfig,GeminiPayload,UserResponseSchema,EthicalSchema
from typing import Optional

class API_GEMINI(object):
    def __init__(self,gc:GeminiConfig):
        try:
            print("DEBUG ->", gc.base_url.get_secret_value(), "|", gc.model_name)
            self.client = OpenAI(api_key=gc.api_key.get_secret_value().strip(),
                             base_url=gc.base_url.get_secret_value().strip())

        except APIError as err:
            print("GOOGLE 404 DETAY:", getattr(err, "body", None) or err.response.text)
            raise RuntimeError(f"Gemini API hatası: {err}")
        
        self.temperature = gc.temperature

    def _build_prompt(self,payload:GeminiPayload | None):
        base = (
            f"Kullanıcı Sorgusu: {payload.user_query}\n"
            f"Referans Prompt Değeri: {payload.best_prompt}"
        )
        if payload.products_context:
            base += f"\n\nUygun Ürünler:\n{payload.products_context}"
            
        return base
        
    def generate_response(self,payload:Optional[GeminiPayload]=None
                          ,ethic_schm:Optional[EthicalSchema] = None):

        prompt = None
        if ethic_schm and ethic_schm.status == 'blocked' and ethic_schm.response:
            return ethic_schm.response

        if not payload:
            raise ValueError("Safe veya warning akışında payload boş olamaz.")

        gc = payload.gemini_config

        prompt = self._build_prompt(payload=payload)
        instructions = gc.instructions

        if ethic_schm and ethic_schm.status == 'warning':
            warning_inst = ethic_schm.system_instruction
            instructions = f"{warning_inst}\n\n{instructions}"

        try:
            response = self.client.chat.completions.create(
                model=gc.model_name,
                temperature= self.temperature,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ]
            )
            answer_text = response.choices[0].message.content
            
            if not answer_text:
                raise ValueError("LLM API boş yanıt döndürdü.") 

        except RateLimitError:
            print("Kota doldu, yedek sağlayıcıya geçiliyor...")
            fallback_client = OpenAI(
            api_key=os.getenv("FALLBACK_API_KEY"),
            base_url=os.getenv("FALLBACK_BASE_URL"),
            )

            response = fallback_client.chat.completions.create(
                model=os.getenv("FALLBACK_MODEL"),
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
            )
            answer_text = response.choices[0].message.content
            if not answer_text:
                raise ValueError("Fallback LLM API boş yanıt döndürdü.")         
               
        except APIError as err:
            raise RuntimeError(f"Gemini API hatası: {err}")

        except ValueError as err:
            raise RuntimeError(f"Yanıt doğrulama hatası: {err}")

        except Exception as err:
            raise RuntimeError(f"Beklenmeyen üretim hatası: {err}")

        return UserResponseSchema(
            status=ethic_schm.status if ethic_schm else "safe",
            answer=answer_text
            )