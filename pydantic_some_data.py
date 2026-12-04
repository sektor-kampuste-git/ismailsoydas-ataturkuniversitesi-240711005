from pydantic import BaseModel,SecretStr,Field

class SupabaseConfig(BaseModel):
    supabase_url : SecretStr = Field(..., min_length=1)
    supabase_key : SecretStr = Field(..., min_length=1)
    table_name : str = Field(...,min_length=1)
    
class ModelConfig(BaseModel):
    query : str = Field(..., min_length=2,max_length=500)
    search_size : str = Field(..., min_length=1)
    query_vector : list[float] = Field(...,min_length=1)
    top_lang : str = Field(...,min_length=1)

class ThresholdConfig(BaseModel):
    threshold_value : SecretStr = Field(..., min_length=1)
    threshold_block : SecretStr = Field(..., min_length=1)
    sliding_window : int = Field(...,ge=1) # -> 1 den daha büyük olmalı
    chunk_size : int = Field(...,ge=1)
    

