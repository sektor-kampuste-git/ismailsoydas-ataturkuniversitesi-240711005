from pydantic import BaseModel,SecretStr,Field

class SupabaseConfig(BaseModel):
    supabase_url : SecretStr = Field(..., min_length=1)
    supabase_key : SecretStr = Field(..., min_length=1)

class ModelConfig(BaseModel):
    query : str
    search_size : str

class ThresholdConfig(BaseModel):
    threshold_value : SecretStr = Field(..., min_length=1)
    threshold_block : SecretStr = Field(..., min_length=1)

