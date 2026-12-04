import re 

def split_query_into_chunks(sliding_window: int, chunk_size: int,mc) -> list[str]:
    chunks = [mc.query]
    text_sents = [c.strip() for c in re.split(r"[.!?;,\n]+", mc.query) if len(c.strip()) > 3]

    chunks.extend(text_sents)

    for text in text_sents:
        if len(text) > chunk_size:
            for i in range(0,len(text),sliding_window):
                chunk = text[i:i + chunk_size]
                if len(chunk) > 3:
                    chunks.append(chunk)

                if i + chunk_size >= len(text):
                    break

    return chunks

    pass
