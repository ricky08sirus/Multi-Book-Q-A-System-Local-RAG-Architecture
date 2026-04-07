import requests
from typing import Optional 

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2"

def ask_llm(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,   # low = more factual, grounded answers
    max_tokens: int = 512,
) -> str:
    """
    Send the built prompt to a local Ollama LLM.
    Returns the generated answer as a string.
    """
    response = requests.post(
        OLLAMA_URL,
        json={
            "model":  model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
        timeout=300,  # local LLMs can be slow on first run
    )
 
    if response.status_code != 200:
        raise Exception(f"Ollama LLM failed [{response.status_code}]: {response.text}")
 
    return response.json().get("response", "").strip()

