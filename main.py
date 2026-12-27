import os
from typing import Optional
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, SecretStr
from sentence_transformers import SentenceTransformer

from pydantic_some_data import (
    GeminiConfig,
    GeminiPayload,
    ModelConfig,
    SupabaseConfig,
    ThresholdConfig,
    UserResponseSchema,
)
from translate_the_prompt.translate_query import Translate_Prompt
from ethical_system.ethical_control import EthicalControl
from retrival.product_retriever import ProductRetriever
from retrival.local_retriever import LocalProductRetriever
from schemas.api_schemas import API_GEMINI

load_dotenv(".env")

app = FastAPI(title="Techno Agent AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Tek seferlik (Global) yüklemeler ---
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
lang_object = Translate_Prompt(None)
local_retriever = LocalProductRetriever(model=model, json_path="products.json")

SYSTEM_INSTRUCTIONS = [
    "Sen teknik ürün ve donanım önerileri sunan uzman bir yapay zeka asistanısın.",
    "Kullanıcıya kendi dilinde cevap gönderilecek : User language {}",
    "Sadece sana verilen ürün listesindeki ürünleri öner ve her önerinin sonunda mutlaka [Kaynak: <id> - <ad>] şeklinde kaynak göster.",
]

supabase_url = os.getenv("SUPABASE_URL", "").strip()
supabase_key = os.getenv("SUPABASE_KEY", "").strip()

if supabase_url and supabase_key:
    sc = SupabaseConfig(
        supabase_url=SecretStr(supabase_url),
        supabase_key=SecretStr(supabase_key),
        table_name="Electronic_Tools_Table",
    )
    tc = ThresholdConfig(
        main_threshold_value=SecretStr(os.getenv("MAIN_THRESHOLD_VALUE")),
        threshold_value=SecretStr(os.getenv("THRESHOLD_VALUE_NEG")),
        threshold_block=SecretStr(os.getenv("THRESHOLD_BLOCK")),
        ethical_threshold=SecretStr(os.getenv("THRESHOLD_VALUE_NEG")),
        sliding_window=30,
        chunk_size=1000,
    )
    ethical_control = EthicalControl(sbc=sc, model=model)
else:
    sc = None
    tc = None
    ethical_control = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Kullanıcı ürün sorgusu")
    search_size: str = Field(default="orta", pattern="^(kucuk|orta|buyuk)$")
    model: Optional[str] = "gemini-3.5-flash-lite"


@app.get("/")
def health_check():
    return {"status": "active", "service": "Techno Agent AI"}


@app.post("/recommend", response_model=UserResponseSchema)
def main(rec: QueryRequest):
    top_lang, translated_prompt = lang_object.translate_query(rec.query)

    sys_instructions = "\n".join(SYSTEM_INSTRUCTIONS).format(top_lang)
    base_instructions = GeminiConfig.model_fields["instructions"].default

    gc = GeminiConfig(
        model_name=rec.model or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
        instructions=base_instructions.format(sys_instructions, top_lang),
        api_key=SecretStr(os.getenv("LLM_API_KEY") or os.getenv("GOOGLE_API_KEY", "")),
        temperature=0.3,
        base_url=SecretStr(os.getenv("LLM_BASE_URL") or os.getenv("GOOGLE_API_URL", "")),
    )

    gemini = API_GEMINI(gc=gc)

    top_products, query_vector = local_retriever.search(rec.query, top_k=3)
    urun_baglami = "\n".join(
        f"- [{p['id']}] {p['ad']} | {p['fiyat']} TL | {p['ozellikler']}"
        for p in top_products
    )

    if sc and tc and ethical_control:
        mc = ModelConfig(
            query=translated_prompt,
            search_size=rec.search_size,
            query_vector=query_vector.astype(np.float32),
            model=rec.model,
            top_lang=top_lang,
        )

        result = ethical_control.check_query(mc=mc, thc=tc)

        if result.status == "blocked":
            return gemini.generate_response(payload=None, ethic_schm=result)

        retriever = ProductRetriever(sc=sc, mc=mc, tc=tc, search_size=rec.search_size)
        payload = retriever.compare_the_vectors(gc=gc)
        payload.products_context = urun_baglami
        return gemini.generate_response(payload=payload, ethic_schm=result)

    payload = GeminiPayload(
        user_query=rec.query,
        best_prompt="",
        gemini_config=gc,
        products_context=urun_baglami,
    )
    return gemini.generate_response(payload=payload, ethic_schm=None)