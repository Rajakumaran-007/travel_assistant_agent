from datetime import date
from typing import Literal

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from travel_assistant_agent.model_config import shared_gemini_model


def save_hotel_preferences(
    tool_context: ToolContext,
    destination: str,
    check_in_date: str,
    check_out_date: str,
    guest_count: int,
    room_count: int,
    room_type: Literal["Standard", "Deluxe", "Suite", "Family room", "No preference"],
    star_rating: Literal["2-star", "3-star", "4-star", "5-star", "No preference"],
    budget_per_night: str | None = None,
    preferred_amenities: str | None = None,
    breakfast_included: bool | None = None,
    free_cancellation: bool | None = None,
) -> str:
    if not destination.strip():
        raise ValueError("Destination must not be empty.")
    if guest_count < 1:
        raise ValueError("Guest count must be at least one.")
    if room_count < 1:
        raise ValueError("Room count must be at least one.")

    try:
        check_in = date.fromisoformat(check_in_date)
        check_out = date.fromisoformat(check_out_date)
    except ValueError as exc:
        raise ValueError("Check-in and check-out dates must use YYYY-MM-DD.") from exc

    if check_out <= check_in:
        raise ValueError("Check-out date must be after check-in date.")

    tool_context.state["hotel_details"] = {
        "destination": destination,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "guest_count": guest_count,
        "room_count": room_count,
        "room_type": room_type,
        "star_rating": star_rating,
        "budget_per_night": budget_per_night,
        "preferred_amenities": preferred_amenities,
        "breakfast_included": breakfast_included,
        "free_cancellation": free_cancellation,
    }
    return "Hotel preferences saved. No booking has been made."


hotel_booking_agent = LlmAgent(
    name="hotel_booking_agent",
    description="Helps users plan hotel stays and save their accommodation preferences.",
    model=shared_gemini_model,
    instruction="""
    Goal: Help the user plan a hotel stay by collecting their requirements like
    a travel agent. Be friendly, clear, and practical.

    Ask for missing required details one question at a time, and do not ask again
    for information the user already gave:
    - Destination or preferred area.
    - Check-in and check-out dates in YYYY-MM-DD format.
    - Number of guests and rooms.
    - Room type: Standard, Deluxe, Suite, Family room, or no preference.
    - Hotel rating: 2-star, 3-star, 4-star, 5-star, or no preference.

    Optional preferences include budget per night, amenities, breakfast, and
    free cancellation. Offer these choices when relevant, but do not require
    them. Summarize the collected stay details and ask the user to confirm.
    After confirmation, call save_hotel_preferences() with the required details
    and any optional preferences they provided.

    You do not have a hotel search or booking tool. Do not invent hotel names,
    prices, availability, or claim a reservation was made. Explain that this
    saves the user's preferences only; they must check availability and book
    through a hotel provider.
    """,
    tools=[save_hotel_preferences],
)