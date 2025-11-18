from typing import List, Optional, Dict
from pydantic import BaseModel
from functools import lru_cache
from fastapi import FastAPI, Query, HTTPException 
from fastapi.responses import HTMLResponse, FileResponse

try:
    import nltk
    from nltk.corpus import wordnet as wn
except Exception as e:
    raise RuntimeError("Failed to import NLTK. Make sure NLTK is installed.")



def _ensure_wordnet():
    try:
        wn.ensure_loaded()
    except LookupError:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
            wn.ensure_loaded()

_ensure_wordnet()

app = FastAPI(title="Antonym API", version="1.0.0", description="Return antonyms for a given English word using WordNet.")

class AntonymResponse(BaseModel):
     word: str
     antonyms: List[str]
     count: int
     notes: Optional[str] = None


def _antonyms_for(word: str) -> List[str]:
    antonyms = []
    word_norm = word.strip().replace('_', ' ').lower()    
    if not word_norm:
         return []
    
    freq: Dict[str, int] = {}

    for syn in wn.synsets(word_norm):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                name = ant.name().replace('_', ' ').lower()
                if name == word_norm:
                    continue
                antonyms.append(name)
                freq[name] = freq.get(name, 0) + 1      
    # Order by (descending weight, then name)
    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ordered]



@app.get("/antonym", response_model=AntonymResponse, tags=["antonyms"])
async def get_antonym(word: str = Query(..., min_length=1, description="The input English word.")):
    antonyms = _antonyms_for(word)
    if not antonyms:
        return AntonymResponse(word=word, antonyms=[], count=0, notes="No antonyms found in WordNet for this spelling/part-of-speech.")
    return AntonymResponse(word=word, antonyms=antonyms, count=len(antonyms))




@app.get("/health", tags=["system"])
async def health():
    return {"status": "ok"}

@app.get("/", response_class=HTMLResponse)
async def home():
    return FileResponse("static/index.html")


# Helpful local dev entrypoint: `python fastapi-antonym-app.py`
if __name__ == "__main__": # pragma: no cover
    import uvicorn
    uvicorn.run("fastapi_antonym_app:app", host="127.0.0.1", port=8000, reload=True)