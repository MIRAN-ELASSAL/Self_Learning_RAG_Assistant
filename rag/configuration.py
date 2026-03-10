import requests
import os
from dotenv import load_dotenv

# Load .env variables
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

def generate_with_openrouter(system_prompt: str, user_prompt: str, retries: int = 5) -> str:
#def generate_with_openrouter(prompt: str) -> str:
    """
    Generate text using OpenRouter qwen/qwen3-coder:free model.
    """

    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found. Check your .env file.")

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "http://localhost",  # REQUIRED by OpenRouter
        "X-Title": "RAG-Code-Generator",     # Recommended
        "Content-Type": "application/json"
    }

    payload = {
        #"model": "qwen/qwen3-coder:free",
        #"model": "openrouter/free",
        "model" : "meta-llama/llama-3-8b-instruct",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 512
    }

    response = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=60
    )

    # If API fails, show real error
    if response.status_code != 200:
        raise Exception(
            f"OpenRouter Error {response.status_code}:\n{response.text}"
        )

    result = response.json()

    if "choices" not in result:
        raise Exception(
            f"Unexpected response format:\n{result}"
        )

    return result["choices"][0]["message"]["content"]

from langchain_community.chat_models import ChatOpenAI
import os


def load_llm():
    """
    Load OpenRouter model using LangChain wrapper.
    """

    return ChatOpenAI(
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        model="openrouter/free",
        temperature=0.2
    )