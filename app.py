import spaces
import gradio as gr
from main import main as run_recommend, QueryRequest

@spaces.GPU
def _dummy_gpu():
    pass

def ask_techno_agent(query: str, search_size: str,model_name:str):
    if not query or len(query.strip()) < 2:
        return "Lütfen en az 2 karakterlik bir ürün sorgusu yazın."

    try:
        req = QueryRequest(query=query.strip(), search_size=search_size, model=model_name)
        res = run_recommend(req)

        if isinstance(res, str):
            return res
        
        for attr in ("response", "answer", "message", "text", "content", "output"):
            val = getattr(res, attr, None)
            if val:
                return str(val)
            
        if hasattr(res, "model_dump"):
            data = res.model_dump()
            for v in data.values():
                if isinstance(v, str) and len(v) > 10:
                    return v
            return str(data)
        return str(res)
    except Exception as e:
        return f"Bir hata oluştu: {e}"


demo = gr.Interface(
    fn=ask_techno_agent,
    inputs=[
        gr.Textbox(
            label="Ürün Sorgunuz",
            placeholder="Örn: Bana RTX 4050 RAM 16 GB bir okul bilgisayarı önerebilir misin?",
            lines=2,
        ),
        gr.Radio(
            choices=["kucuk", "orta", "buyuk"],
            value="orta",
            label="Arama Kapsamı",
        ),
        gr.Dropdown(
        choices=[
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-pro-latest"
        ],
        value="gemini-3.5-flash-lite",
        label="Model Seçimi"
    ),
    ],
    outputs=gr.Markdown(label="Techno Agent AI Önerisi"),
    title="Techno Agent AI",
    description="Türkçe teknik ürün ve donanım öneri asistanı (RAG + Kaynak Atıflı)",
    examples=[
        ["Bana RTX 4050 RAM 16 GB bir okul bilgisayarı önerebilir misin?", "orta","gemini-3.5-flash-lite"],
        ["Yazılım ve yapay zeka için 32 GB RAM'li laptop önerir misin?", "orta","gemini-3.5-flash-lite"],
    ],
)

if __name__ == "__main__":
    demo.launch()