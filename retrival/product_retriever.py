import json
import numpy as np
from supabase import create_client

from ethical_system.some_process import check_similarity
from pydantic_some_data import SupabaseConfig,ModelConfig,ThresholdConfig,GeminiConfig,GeminiPayload

class ProductRetriever(object):
    def __init__(self, sc:SupabaseConfig, mc:ModelConfig,tc : ThresholdConfig , search_size: str):
        self.supabase = create_client(sc.supabase_url.get_secret_value(),sc.supabase_key.get_secret_value())

        self.search_size = self.search_size_as_int(search_size=search_size)

        self.funct = (
            lambda table_name: self.supabase.rpc(
                "get_random_records",
                {"target_table": table_name, "sample_limit": self.search_size}
            ).range(0, self.search_size - 1)
        )

        self.user_query = mc.query
        self.query_vector = mc.query_vector
        self.table_name = sc.table_name

        self.records = list()
        self.vectors : np.ndarray | None = None

        self.threshold = tc.main_threshold_value

    def search_size_as_int(self,search_size) -> int:
        if search_size == 'kucuk':
            return 2000
        
        if search_size == 'orta':
            return 8000

        if search_size == 'buyuk':
            return 15000

    def compare_the_vectors(self,gc:GeminiConfig):

        query_inf = None
        fetching_queries= self.fetch_records()
        similarity_scores = check_similarity(self.query_vector,self.vectors)
        best_indx = np.argmax(similarity_scores) 
        top_scores = similarity_scores[best_indx]

        if top_scores < self.threshold.get_secret_value():
            gc.control = False
            query_inf = None

        else:
            gc.control = True
            query_inf = fetching_queries[best_indx]['query']

        del similarity_scores , self.vectors

        return GeminiPayload(
            user_query=self.user_query,
            best_prompt=query_inf,
            similarity_score=top_scores,
            gemini_config= gc
        )

    def fetch_records(self) -> list[dict]:

        try:
            queries = self.funct(table_name=self.table_name).execute()
            if not queries.data:
                raise ValueError("Supabase tablosundan veri dönmedi.")
            
        except ValueError as err:
            raise RuntimeError(f"Veri doğrulama hatası: {err}")
        
        except Exception as err:
            raise RuntimeError(f"Supabase bağlantı hatası: {err}")

        self.records = [row for row in queries.data if row.get("pg_vector") is not None]
        del queries

        if self.records:
            self.vectors = np.array(
                [
                    json.loads(row["pg_vector"]) if isinstance(row["pg_vector"], str) else row["pg_vector"]
                    for row in self.records
                ],
                dtype=np.float32
            )

        return self.records
