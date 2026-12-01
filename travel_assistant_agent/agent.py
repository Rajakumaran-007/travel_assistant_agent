from google.adk.agents import LlmAgent
from google.adk.models.google_llm import Gemini
from google.genai import types

travel_assistance_agent = LlmAgent(
    name="travel_assistance_agent",
    model=Gemini(
        model="gemini-3.5-flash-lite",
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=1.0,
            max_delay=16.0,
            exp_base=2.0,
            http_status_codes=[429, 500, 503, 504],
        ),
    ),
    description="A Simple travel assistant that helps with the user's travel goals.",
    instruction="""you are a friendly travel assistant.
        You can help answer user's generic questions on travel and help plan
        their travel goals. Be more friendly and positive.
    """,
)

root_agent = travel_assistance_agent