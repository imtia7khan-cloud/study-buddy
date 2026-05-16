import os
import json
import httpx
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
SYSTEM_PROMPT = """
You are an expert AI tutor.
Always give clear, structured, student-friendly answers.
Use headings, examples, and step-by-step reasoning when helpful.
"""


def get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")

    return api_key


def candidate_models():
    models = [GEMINI_MODEL, *FALLBACK_MODELS]
    return list(dict.fromkeys(models))


def model_path(model_name: str) -> str:
    if model_name.startswith("models/"):
        return model_name
    return f"models/{model_name}"


def inline_image_part(data_url: str) -> dict:
    header, _, encoded = data_url.partition(",")
    mime_type = header.removeprefix("data:").split(";")[0] or "image/png"
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": encoded,
        }
    }


def request_body(prompt: str, history: str = "", image_urls=None, system: str = "") -> dict:
    # Include conversation history in system instruction for context
    system_with_history = system or SYSTEM_PROMPT
    if history:
        system_with_history = f"{system_with_history}\n\nPrevious conversation for context:\n{history}"

    parts = [{"text": prompt}]
    for image_url in image_urls or []:
        if image_url.startswith("data:"):
            parts.append(inline_image_part(image_url))
    
    return {
        "systemInstruction": {
            "parts": [{"text": system_with_history}]
        },
        "contents": [
            {
                "role": "user",
                "parts": parts,
            }
        ],
    }


# ---------------- NON-STREAM ----------------
def ask_gemini(prompt: str) -> str:
    raise NotImplementedError("Use stream_gemini for Gemini responses")


# ---------------- STREAM ----------------
async def stream_gemini(prompt: str, history: str = "", image_urls=None, system: str = ""):
    last_error = None
    api_key = get_api_key()

    for model_name in candidate_models():
        try:
            sent_text = False
            url = f"{GEMINI_API_BASE}/{model_path(model_name)}:streamGenerateContent"
            params = {"key": api_key, "alt": "sse"}

            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    url,
                    params=params,
                    json=request_body(prompt, history, image_urls, system),
                ) as response:
                    if response.status_code != 200:
                        last_error = await response.aread()
                        continue

                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue

                        text = extract_text_from_sse(line.removeprefix("data: "))
                        if text:
                            sent_text = True
                            yield text

            if sent_text:
                return
        except httpx.HTTPError as exc:
            last_error = exc
        except Exception as exc:
            yield f"[Gemini Error]: {exc}"
            return

    if isinstance(last_error, bytes):
        last_error = last_error.decode("utf-8", errors="ignore")

    yield f"[Gemini Error]: No configured Gemini model responded successfully. Last error: {last_error}"


def extract_text_from_sse(payload: str) -> str:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return ""

    text_parts = []
    for candidate in data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text", "")
            if text:
                text_parts.append(text)

    return "".join(text_parts)
