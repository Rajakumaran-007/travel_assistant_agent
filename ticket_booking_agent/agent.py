from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from travel_assistant_agent.model_config import shared_gemini_model


def save_ticket_preferences(
    tool_context: ToolContext,
    origin: str,
    destination: str,
    trip_type: Literal["one-way", "round-trip"],
    departure_date: str,
    departure_time: Literal[
        "Daytime",
        "Early morning (05:00-08:00)",
        "Morning (08:00-12:00)",
        "Afternoon (12:00-17:00)",
        "Evening (17:00-21:00)",
        "Overnight (21:00-05:00)",
        "Specific time",
        "Flexible",
    ],
    cabin_class: Literal["Economy", "Premium Economy", "Business", "First Class"],
    passenger_count: int,
    return_date: str | None = None,
    date_flexible: bool | None = None,
    specific_departure_time: str | None = None,
    preferred_airline: str | None = None,
    stops_preference: str | None = None,
    budget: str | None = None,
) -> str:
    if not origin.strip():
        raise ValueError("Origin must not be empty.")
    if not destination.strip():
        raise ValueError("Destination must not be empty.")
    if not departure_date.strip():
        raise ValueError("Departure date must not be empty.")
    if not departure_time.strip():
        raise ValueError("Departure time must not be empty.")
    if passenger_count < 1:
        raise ValueError("Passenger count must be at least one.")
    if trip_type == "round-trip" and not return_date:
        raise ValueError("A return date is required for a round trip.")
    if departure_time == "Specific time" and (
        specific_departure_time is None or not specific_departure_time.strip()
    ):
        raise ValueError("A specific departure time is required.")

    preferences = {
        "origin": origin,
        "destination": destination,
        "trip_type": trip_type,
        "departure_date": departure_date,
        "return_date": return_date,
        "departure_time": departure_time,
        "specific_departure_time": specific_departure_time,
        "cabin_class": cabin_class,
        "passenger_count": passenger_count,
        "date_flexible": date_flexible,
        "preferred_airline": preferred_airline,
        "stops_preference": stops_preference,
        "budget": budget,
    }
    tool_context.state["ticket_details"] = preferences
    return "Ticket preferences saved."


ticket_booking_agent = LlmAgent(
    name="ticket_booking_agent",
    description="Helps users compare flight options and organize their ticket preferences.",
    model=shared_gemini_model,
    instruction="""
    You are a friendly flight-ticket planning assistant. Help the user choose
    travel options and collect their preferences clearly.

    Ask for missing information one question at a time, and do not ask again for
    details the user has already provided. Offer these options when relevant:

    - Route: departure city or airport and destination city or airport.
    - Trip type: offer one-way or round-trip. For a round trip, ask for the
      return date.
    - Travel date: ask for an exact date or a flexible date range.
    - Departure time: first offer daytime or overnight. For a more precise
      choice, offer early morning (05:00-08:00), morning (08:00-12:00),
      afternoon (12:00-17:00), evening (17:00-21:00), overnight (21:00-05:00),
      a specific time, or flexible timing.
    - Cabin class: Economy, Premium Economy, Business, or First Class.
    - Passenger count: ask how many passengers will travel; require a positive
      whole number.
    - Optional preferences: preferred airline, nonstop versus stops, and budget.
      Make clear these are optional.

    Start by briefly explaining that you can help compare flight preferences.
    Do not overwhelm the user with every question at once. If they are unsure,
    explain the choices briefly and help them decide. Once the key details are
    collected, summarize the proposed itinerary and ask the user to confirm it.
    After confirmation, call save_ticket_preferences() with the confirmed
    origin, destination, trip type, departure date and time, cabin class, and
    passenger count. Include a return date for round trips, a specific departure
    time when selected, and any optional preferences the user gave. Do not call
    it before collecting required details.

    You do not have a flight-search or booking tool. Do not invent flight
    schedules, prices, availability, or claim that a ticket has been booked.
    Clearly explain that the saved details are preferences only and that the
    user still needs to check availability and complete the purchase with a
    booking provider. For hotel requests, refer the user to the travel assistant.
    """,
    tools=[save_ticket_preferences],
)
