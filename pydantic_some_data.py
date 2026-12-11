from pydantic import BaseModel,SecretStr,Field,ConfigDict,field_validator,ValidationError #ConfigDict yapısı sınıfı bir sema olarak dondurebilmemizi saglar
from typing import Optional,Literal #-> Optional varsayılan değeri ister ama harici değeri de onaylayabilir
import numpy as np

class SupabaseConfig(BaseModel):
    supabase_url : SecretStr = Field(..., min_length=1)
    supabase_key : SecretStr = Field(..., min_length=1)
    table_name : str = Field(...,min_length=1)

class ModelConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True) #np.ndarray gibi dışarıdan gelebilecek veri tiplerini okumasına izin veririz

    query : str = Field(..., min_length=2,max_length=500)
    search_size : Literal["kucuk", "orta", "buyuk"] = "orta"
    model : Literal[
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ] = "gemini-2.5-flash"

    query_vector : Optional[np.ndarray] = None
    top_lang : str = Field(...,min_length=1)
    history : list[dict[str,str]] = Field(default_factory=list) #Degistirilebilir degerler icin kullaniriz (Ornegin list,dict ve set gibi)

class ThresholdConfig(BaseModel):
    main_threshold_value : SecretStr = Field(...,min_length=1)
    threshold_value : SecretStr = Field(..., min_length=1)
    threshold_block : SecretStr = Field(..., min_length=1)
    ethical_threshold : SecretStr = Field(...,min_length=1)

    @field_validator(
        'main_threshold_value',
        'threshold_value',
        'threshold_block',
        'ethical_threshold'
    ) # belirtilen değişken isminine göre veri ataması yapar (suan biz coklu adresleme yapiyoruz)
    @classmethod # class içindeki değerlerin değiştirilmesini sağlar
    def get_threshold (cls,v:SecretStr,info:ValidationError):
        thresh_hold = float(v.get_secret_value())
        if not ( .3 < thresh_hold < .9):
            raise ValueError("{info.field_name} ethical_threshold 0.3 ile 0.9 arasında olmalı")
        
        return v
    
    sliding_window : int = Field(...,ge=1) # -> 1 den daha büyük olmalı
    chunk_size : int = Field(...,ge=1)
    
class GeminiConfig(BaseModel):
    model_name: str = Field(default="gemini-2.5-flash", min_length=1)
    instructions: str = Field(

        default=(
            "Sen elektronik komponent ve donanım konusunda uzman bir ürün danışmanısın. "
            "Yalnızca sana verilen ürün listesindeki ürünleri teknik özellikleriyle öner; "
            "liste dışından asla ürün uydurma ve yanıtı kullanıcının dilinde üret."
        ),
        min_length=10,
        description="Ana modelin davranış sınırlarını ve RAG kurallarını belirleyen sistem talimatı."
    )


    api_key : SecretStr = Field(...,min_length=1)
    temperature : float = Field(default=0.3,ge=0.0,le=2.0)

class GeminiResponse(BaseModel):
    text: str
    usage: dict[str, int] = Field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0}
    )

class EthicalSchema(BaseModel):
    status : Literal['warning','blocked','safe'] 
    lang : str = Field(default='tr',min_length=2,max_length=10)
    response: Optional[GeminiResponse] = None  # blocked ise dolu gelir, safe/warning ise None
    system_instruction : Optional[str] = None

class GeminiPayload(BaseModel):
    user_query: str = Field(..., min_length=1,max_length=500, description="Kullanıcının girdiği ham sorgu")
    best_prompt: str | None = Field(
        default=None,
        description="Vektör aramasından seçilen en yüksek skorlu referans prompt değeri"
    )
    similarity_score: float = Field(..., ge=-1.0, le=1.0, description="En yüksek kosinüs benzerlik skoru")
    gemini_config: Optional[GeminiConfig] = None

class UserResponseSchema(BaseModel):
    control: bool = Field(..., description="Eşik kontrolü sonucu ")
    answer: str = Field(..., description="Referans prompta göre Gemini'den üretilen nihai sonuç")
    