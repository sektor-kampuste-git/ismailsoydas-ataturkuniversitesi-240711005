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

load_dotenv(".env")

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
    "Kullanıcıya kendi dilinde cevap gönderilecek : User language {}"
]

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Kullanıcı ürün sorgusu")
    search_size: str = Field(default="orta", pattern="^(kucuk|orta|buyuk)$")

@app.get("/")
def health_check():
    return {"status": "active", "service": "Techno Agent AI"}

@app.post("/recommend",response_model=UserResponseSchema)
def main(rec:QueryRequest):
    query_vector = model.encode(rec.query,
                                normalize_embeddings=True).astype(np.float32)

    sc = SupabaseConfig(
        supabase_url=SecretStr(os.getenv('SUPABASE_URL','')),
        supabase_key=SecretStr(os.getenv('SUPABASE_KEY','')),
        table_name='Electronic_Tools_Table'
    )

    tc = ThresholdConfig(
        main_threshold_value=SecretStr(os.getenv('MAIN_THRESHOLD_VALUE')),
        threshold_value=SecretStr(os.getenv('THRESHOLD_VALUE_NEG')),
        threshold_block=SecretStr(os.getenv('THRESHOLD_BLOCK')),
        ethical_threshold=SecretStr(os.getenv('THRESHOLD_VALUE_NEG')),
        sliding_window = 30,
        chunk_size = 1000
    )

    lang_object = Translate_Prompt(None)
    top_lang,translated_prompt = lang_object.translate_query(rec.query)

    mc = ModelConfig(query=translated_prompt,
                     search_size=rec.search_size,
                     query_vector=query_vector,
                     top_lang=top_lang)

    sys_instructions = "\n".join(SYSTEM_INSTRUCTIONS).format(top_lang)
    base_instructions = GeminiConfig.model_fields["instructions"].default

    gc = GeminiConfig(
        model_name=os.getenv("LLM_MODEL", "gemini-2.5-flash-lite"),
        instructions=base_instructions.format(sys_instructions, top_lang),
        api_key=SecretStr(os.getenv('LLM_API_KEY') or os.getenv('GOOGLE_API_KEY')),
        temperature=0.3,
        base_url=SecretStr(os.getenv('LLM_BASE_URL','GOOGLE_API_URL')))
    
    obj = EthicalControl(sbc=sc,model=model)
    result = obj.check_query(mc=mc,thc=tc)
    gemini = API_GEMINI(gc=gc)

    if result.status == 'blocked':
        return gemini.generate_response(payload=None,ethic_schm=result)

    retriever = ProductRetriever(sc=sc, mc=mc, tc=tc, search_size=rec.search_size)
    payload = retriever.compare_the_vectors(gc=gc)

    import time
    # main() içine ekle:
    t0 = time.perf_counter()
    top_lang, translated_prompt = lang_object.translate_query(rec.query)
    t1 = time.perf_counter()

    result = obj.check_query(mc=mc, thc=tc)
    t2 = time.perf_counter()

    payload = retriever.compare_the_vectors(gc=gc)
    t3 = time.perf_counter()

    resp = gemini.generate_response(payload=payload, ethic_schm=result)
    t4 = time.perf_counter()

    print(f"Çeviri: {t1-t0:.2f}s | Etik: {t2-t1:.2f}s | Retriever: {t3-t2:.2f}s | Gemini: {t4-t3:.2f}s")

    return gemini.generate_response(payload=payload, ethic_schm=result)

    