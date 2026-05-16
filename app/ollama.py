import httpx
import json
import os

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "127.0.0.1")
OLLAMA_PORT = os.getenv("OLLAMA_PORT", "11434")
OLLAMA_URL = os.getenv("OLLAMA_URL", f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "180"))
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "4"))
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

SYSTEM_PROMPT = """
You are an expert AI tutor.
Give clear, useful answers in simple student-friendly language.
Keep answers concise unless the student asks for a detailed explanation.
For local Ollama, prefer 3-6 short sentences or a compact bullet list.
"""

async def stream_ollama(prompt: str, system: str = SYSTEM_PROMPT, history: str = ""):
    full_prompt = (
        f"{system}\n\nPrevious conversation:\n{history}\n\nUser: {prompt}"
        if history
        else f"{system}\n\nUser: {prompt}"
    )
    
    payload = {
        "model": MODEL,
        "prompt": full_prompt,
        "stream": True,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": 0.35,
            "top_p": 0.85,
            "num_ctx": NUM_CTX,
            "num_thread": NUM_THREAD,
            "num_predict": NUM_PREDICT
        }
    }
    
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            async with client.stream("POST", OLLAMA_URL, json=payload) as res:
                if res.status_code != 200:
                    error = await res.aread()
                    yield f"[Ollama Error]: {error.decode('utf-8', errors='ignore')}"
                    return
                
                async for line in res.aiter_lines():
                    if not line:
                        continue

                    if line.startswith("data:"):
                        line = line.replace("data:", "").strip()

                    try:
                        data = json.loads(line)

                        if "error" in data:
                            yield f"[Ollama Error]: {data['error']}"
                            return

                        response = data.get("response")
                        if response:
                            yield response

                        if data.get("done"):
                            return

                    except json.JSONDecodeError:
                        continue
                    except Exception as exc:
                        yield f"[Ollama Error]: {exc}"
        except httpx.RequestError as e:
            yield f"[Request Error]: {e}"
