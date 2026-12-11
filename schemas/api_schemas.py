from google import genai
from google.genai import types
from google.genai.errors import APIError

from pydantic_some_data import GeminiConfig,GeminiPayload,UserResponseSchema,EthicalSchema
from typing import Optional

class API_GEMINI(object):
    def __init__(self,gc:GeminiConfig):
        self.client = genai.Client(api_key=gc.api_key.get_secret_value())
        self.temperature = gc.temperature

    def _build_prompt(self,payload:GeminiPayload | None):
        return (

            f"Kullanıcı Sorgusu: {payload.user_query}\n"
            f"Referans Prompt Değeri: {payload.best_prompt}"
            )
        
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
            instructions = instructions.format(warning_inst)

        try:
            response = self.client.models.generate_content(
                model=gc.model_name,
                contents= prompt,
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    temperature=self.temperature
                )
            )
            if response.text is None:
                raise ValueError("Gemini API boş yanıt döndürdü.") 

        except APIError as err:
            raise RuntimeError(f"Gemini API hatası: {err}")

        except ValueError as err:
            raise RuntimeError(f"Yanıt doğrulama hatası: {err}")

        except Exception as err:
            raise RuntimeError(f"Beklenmeyen üretim hatası: {err}")

        return UserResponseSchema(
            status=ethic_schm.status if ethic_schm else "safe",
            answer=response.text
            )