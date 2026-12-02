from google.adk.models.google_llm import Gemini
from google.genai import types


retry_config = types.HttpRetryOptions(
    attempts=5,
    initial_delay=2.0,
    exp_base=2.0,
    http_status_codes=[429, 500, 503, 504],
)

shared_gemini_model = Gemini(
    model="gemini-3.5-flash-lite",
    retry_options=retry_config,
)
