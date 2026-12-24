import json
import numpy as np
from supabase import create_client

from ethical_system.some_process import check_similarity
from pydantic_some_data import SupabaseConfig,ModelConfig,ThresholdConfig,GeminiConfig,GeminiPayload

class ProductRetriever(object):
    def __init__(self, sc:SupabaseConfig, mc:ModelConfig,tc : ThresholdConfig , search_size: str):
        self.supabase = create_client(sc.supabase_url.get_secret_value(),sc.supabase_key.get_secret_value())

        self.search_size = self.search_size_as_int(search_size=search_size)

        self.batch_size = 1000
        self.funct = (
            lambda table_name: self.supabase.rpc(
                "get_random_records",
                {"target_table": table_name, "sample_limit": self.batch_size}
            )
        )

        self.user_query = mc.query
        self.query_vector = mc.query_vector
        self.table_name = sc.table_name

        self.records = list()
        self.vectors : np.ndarray | None = None

        self.threshold = tc.main_threshold_value

    def search_size_as_int(self,search_size) -> int:
        sizes = {"kucuk": 2000, "orta": 8000, "buyuk": 15000}
        if search_size not in sizes:
            raise ValueError(f"Geçersiz search_size değeri: {search_size}")
        
        return sizes[search_size]
    
    def compare_the_vectors(self,gc:GeminiConfig):

        query_inf = None
        top_scores = float("-inf") #- sonsuzu ifade eder

        for batch in self.fetch_records():
            records = [row for row in batch if row.get("pg_vector") is not None]

            if not records:
                continue

            vectors = np.array(
                [
                    json.loads(row["pg_vector"]) if isinstance(row["pg_vector"], str) else row["pg_vector"] for row in records
                ],
                dtype=np.float32
                )
            
            similarity_scores = check_similarity(self.query_vector,vectors)
            best_indx = int(np.argmax(similarity_scores) )
            current_score = round(float(similarity_scores[best_indx]),4)

            if current_score > top_scores:
                top_scores = current_score
                query_inf = records[best_indx]["query"]
                
            del similarity_scores, vectors

        if top_scores < float(self.threshold.get_secret_value()):
            gc.control = False
            query_inf = None

        else:
            gc.control = True

        return GeminiPayload(
            user_query=self.user_query,
            best_prompt=query_inf,
            similarity_score=top_scores,
            gemini_config= gc
        )

    def fetch_records(self):
        iterations = self.search_size // self.batch_size
        has_data = False

        try:
            for i in range(1, iterations + 1):
                resp = self.funct(table_name=self.table_name).execute()

                if resp.data :
                    has_data = True
                    yield resp.data

            if not has_data:
                raise ValueError("Supabase tablosundan veri dönmedi.")
            
        except ValueError as err:
            raise RuntimeError(f"Veri doğrulama hatası: {err}")
        
        except Exception as err:
            raise RuntimeError(f"Supabase bağlantı hatası: {err}")
