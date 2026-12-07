import os 
from sentence_transformers import SentenceTransformer
from pydantic import SecretStr,BaseModel,Field
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import numpy as np

from pydantic_some_data import ModelConfig,GeminiConfig,GeminiPayload,ThresholdConfig,SupabaseConfig,UserResponseSchema
from translate_the_prompt.translate_query import Translate_Prompt
from ethical_system.ethical_control import EthicalControl
from retrival.product_retriever import ProductRetriever
from schemas.api_schemas import API_GEMINI

load_dotenv()

app =FastAPI(title="Techno Agent AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

SYSTEM_INSTRUCTIONS = [
    "Sen teknik ürün ve donanım önerileri sunan uzman bir yapay zeka asistanısın.",
    "Eğer Kontrol Değeri False ise kullanıcıya bu konuyla ilgilenemeyeceğini nazikçe belirt ve ürün önerme.",
    "Eğer Kontrol Değeri True ise Referans Prompt Değerini temel alarak kullanıcı sorgusuna net, teknik ve tutarlı bir öneri sun.",
    "Kullanıcıya kendi dilinde cevap gönderilecek : User language {}"
]

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Kullanıcı ürün sorgusu")
    search_size: str = Field(default="orta", pattern="^(kucuk|orta|buyuk)$")

@app.post("/recommend",response_model=UserResponseSchema)

async def main(rec:QueryRequest):
    query_vector = model.encode(rec.query,
                                normalize_embeddings=True).astype(np.float32)

    sc = SupabaseConfig(
        supabase_url=SecretStr(os.getenv('SUPABASE_URL','')),
        supabase_key=SecretStr(os.getenv('SUPABASE_KEY',''))
    )

    tc = ThresholdConfig(
        main_threshold_value=SecretStr(os.getenv('MAIN_THRESHOLD_VALUE')),
        threshold_value=SecretStr(os.getenv('THRESHOLD_VALUE_NEG')),
        threshold_block=SecretStr(os.getenv('THRESHOLD_BLOCK')),
        sliding_window = 30,
        chunk_size = 100
    )

    top_lang = Translate_Prompt(rec.query)

    mc = ModelConfig(rec.query,
                     search_size=rec.search_size,
                     query_vector=query_vector,
                     top_lang=top_lang)
    
    SYSTEM_INSTRUNCTIONS = SYSTEM_INSTRUCTIONS[3].format(top_lang)

    gc = GeminiConfig(model_name="gemini-2.5-flash",
                      instructions="\n".join(SYSTEM_INSTRUCTIONS),
                      api_key=SecretStr(os.getenv('GOOGLE_API_KEY','')),
                      temperature=0.3,
                      control=False)

    obj = EthicalControl(sbc=sc,model=model)
    result = obj.check_query(mc=mc,thc=tc)