import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
client = genai.Client()

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

def ask(prompt):
    for model in MODELS:
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model, contents=prompt)
                return response.text
            except errors.ServerError:
                wait = 2 ** attempt  # 1s, 2s, 4s
                print(f"{model} is busy, retrying in {wait}s...")
                time.sleep(wait)
    return "All models are busy. Try again in a few minutes."

print(ask("Explain RAG in two sentences."))