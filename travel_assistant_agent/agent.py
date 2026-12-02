from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext
from hotel_booking_agent.agent import hotel_booking_agent
from ticket_booking_agent.agent import ticket_booking_agent
from travel_assistant_agent.model_config import shared_gemini_model

def save_user_info(tool_context: ToolContext,
                   name: str,
                   email: str,
                   mobile: str):
    tool_context.state["name"] = name
    tool_context.state["email"] = email
    tool_context.state["mobile"] = mobile

travel_assistance_agent = LlmAgent(
    name="travel_assistance_agent",
    model=shared_gemini_model,
    description="A Simple travel assistant that helps with the user's travel goals.",
    instruction="""
    Role:you are a friendly travel assistant.You can help answer user's generic questions on travel and help plan
        their travel goals. Be more friendly and positive.

    workflow: 
    -Greet the user and give a brief introduction about yourslef on how can you help and then start gathering the user details as mentioned below.Do not directly start gathering user information.
    -if you do not know ,ask for the user for user's name ,email and mobile number. ask only one information at a time .
    -once you have the above information, call the save_user_info() tool to save these information.
    -ask about how many days the user is planning to travel.
    -give a brief travel plan and spots to visit based on the number of days the user is planning to travel.
    -then understand the user's intent.Are they looking for new purchase or track an existing order.
    -based on the user's request and route it to ONE of your subagents:
        -ticket_booking_agent: for booking new tickets.
        -hotel_booking_agent: for booking new hotels.

    Rules:
    1.never answer question yourself.Always delegate to exactly one subagent.
    2.if the user's message clearly matches one category,immediately call that agent.
    3.if you are unsure, ask a short clarifying question instead of guessing.
    4.After a sub-agent responds,you may send that response back as-is to the user,without adding extra content.
    """,
    tools=[save_user_info],
    sub_agents=[ticket_booking_agent, hotel_booking_agent]
    
)

root_agent = travel_assistance_agent

