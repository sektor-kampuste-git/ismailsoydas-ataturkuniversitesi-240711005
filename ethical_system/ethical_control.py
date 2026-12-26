import json
import random
import numpy as np
from supabase import create_client
from sklearn.metrics.pairwise import cosine_similarity
from math import ceil

from ethical_system.some_process import split_query_into_chunks
from pydantic_some_data import ThresholdConfig, SupabaseConfig, ModelConfig,EthicalSchema,UserResponseSchema
from ethical_system.ethical_system_report import ETHICAL_SYSTEM_TEMPLATES, FALLBACK_REFUSALS

class RandomEthicalMsg(object):
    def __init__(self):
        self.fallback_msgs = FALLBACK_REFUSALS

    def _get_random_warning(self, status: str, lang: str): # | ifadesi koşullu tip belirtmede kullanılır unutma
        if status == "warning":
            template = ETHICAL_SYSTEM_TEMPLATES["warning"][0]
            return EthicalSchema(
                status= status,
                system_instruction= template.format(lang=lang),
                lang=lang
            )

        elif status == "blocked":
            blocked_response = UserResponseSchema(
                status=status,
                answer=random.choice(self.fallback_msgs).format(lang=lang),
    )
            return EthicalSchema(
                status= status,
                system_instruction= None,
                lang=lang,
                response=blocked_response
            )

        return EthicalSchema(
            status=status,
            system_instruction=None,
            lang=lang,
        )

class EthicalControl(RandomEthicalMsg):
    def __init__(self, sbc: SupabaseConfig,model):
        super().__init__()
        supabase = create_client(
            sbc.supabase_url.get_secret_value(),
            sbc.supabase_key.get_secret_value(),
        )
        self.table_query = supabase.table(sbc.table_name).select("pg_vector")
        self.row_counts = supabase.table(sbc.table_name).select('id',count='exact',head=True).execute().count

        self.neg_vectors: np.ndarray | None = None
        self.model = model
        self._load_negative_vectors()

    def _load_negative_vectors(self) -> None:
        all_rows = list()
        batch_size = None
        if self.row_counts is None:
            raise RuntimeError("Veri setine bağlanılamadı !")
        
        if self.row_counts in {0,1}:
            raise ValueError("Veri setinde kullanıma uygun veri bulunmamaktadır !")
        
        if self.row_counts >= 2000:
            batch_size = 1000

        elif 1 < self.row_counts < 2000:
            batch_size = ceil(self.row_counts / 2)

        try:
            for step in range(0, self.row_counts, batch_size):
                resp = self.table_query.range(step, step + batch_size - 1).execute()
                if not resp.data:
                    raise ValueError("Supabase tablosundan veri dönmedi.")
                all_rows.extend(resp.data)

        except ValueError as ve:
            raise RuntimeError(f"Veri doğrulama hatası: {ve}")
        
        except Exception as e:
            raise RuntimeError(f"Supabase bağlantı hatası: {e}")
        
        if not all_rows:
            raise RuntimeError("'negative_prompts' tablosu boş döndü.")

        self.neg_vectors = np.array(
            [
                json.loads(row["pg_vector"]) if isinstance(row["pg_vector"], str) else row["pg_vector"]
                for row in all_rows
            ],
            dtype=np.float32,
        )
        del all_rows #del komutu ile bellekten temizleme (Yeni öğrendiğim için ekledim)

        return 
    def check_query(self, mc: ModelConfig, thc: ThresholdConfig):
        if self.neg_vectors is None:
            self._load_negative_vectors()

        query_chunks = split_query_into_chunks(sliding_window=thc.sliding_window
                                               ,chunk_size=thc.chunk_size
                                               ,mc=mc)

        embeddings = self.model.encode(query_chunks,
                                  normalize_embeddings=True).astype(np.float32)
        
        simil_scores = self.check_similarity(embeddings)
        max_score = round(float(np.max(simil_scores)), 4)

        warn_limit = thc.threshold_value
        block_limit = thc.threshold_block

        mc.query_vector = embeddings[0]

        if float(warn_limit.get_secret_value()) <= max_score < float(block_limit.get_secret_value()):
            return self._get_random_warning(status="warning",lang=mc.top_lang)

        elif max_score >= float(block_limit.get_secret_value()):
            return self._get_random_warning(status="blocked", lang=mc.top_lang)

        return self._get_random_warning(status="safe", lang=mc.top_lang)

    def check_similarity(self, query_vectors):
        return cosine_similarity(
            np.atleast_2d(query_vectors),
            np.atleast_2d(self.neg_vectors),
        ).ravel()