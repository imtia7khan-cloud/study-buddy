import asyncio
import os
from pathlib import Path

LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "").strip()
LOCAL_MODEL_LABEL = os.getenv("LOCAL_MODEL_LABEL", "Local GGUF")
LOCAL_NUM_CTX = int(os.getenv("LOCAL_NUM_CTX", "768"))
LOCAL_MAX_TOKENS = int(os.getenv("LOCAL_MAX_TOKENS", "160"))
LOCAL_THREADS = int(os.getenv("LOCAL_THREADS", "4"))

SYSTEM_PROMPT = (
    "You are a helpful study tutor. Answer clearly and briefly. "
    "Use simple language and only expand when asked."
)

_model = None


def is_configured() -> bool:
    return bool(LOCAL_MODEL_PATH) and Path(LOCAL_MODEL_PATH).exists()


def get_model():
    global _model
    if _model is not None:
        return _model
    if not is_configured():
        raise RuntimeError("LOCAL_MODEL_PATH is not configured or the file does not exist")

    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError("Install llama-cpp-python to use the local model provider") from exc

    _model = Llama(
        model_path=LOCAL_MODEL_PATH,
        n_ctx=LOCAL_NUM_CTX,
        n_threads=LOCAL_THREADS,
        verbose=False,
    )
    return _model


def build_prompt(prompt: str, history: str = "", system: str = SYSTEM_PROMPT) -> str:
    history_block = f"\nConversation:\n{history}\n" if history else ""
    return (
        f"{system}\n"
        f"{history_block}\n"
        f"Student: {prompt}\n"
        "Tutor:"
    )


async def stream_local(prompt: str, history: str = "", system: str = SYSTEM_PROMPT):
    model = get_model()
    full_prompt = build_prompt(prompt, history, system)

    queue: asyncio.Queue[str | None] = asyncio.Queue()

    def run():
        try:
            for chunk in model(
                full_prompt,
                max_tokens=LOCAL_MAX_TOKENS,
                temperature=0.25,
                top_p=0.85,
                stop=["Student:", "\nStudent:"],
                stream=True,
            ):
                text = chunk.get("choices", [{}])[0].get("text", "")
                if text:
                    queue.put_nowait(text)
        except Exception as exc:
            queue.put_nowait(f"[Local Model Error]: {exc}")
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(asyncio.to_thread(run))
    while True:
        item = await queue.get()
        if item is None:
            break
        yield item

    await task
