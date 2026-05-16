import os
from dotenv import load_dotenv
import pathlib

# Build absolute path to the .env file (two levels up from this script)
dotenv_path = pathlib.Path(__file__).resolve().parents[1] / '.env'
load_dotenv(dotenv_path)

print("=== ENV VALUES ===")
print("OLLAMA_HOST =", os.getenv("OLLAMA_HOST"))
print("OLLAMA_PORT =", os.getenv("OLLAMA_PORT"))
print("OLLAMA_MODEL =", os.getenv("OLLAMA_MODEL", "(default)"))
