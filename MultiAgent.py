"""
Multi-agent marketing brainstorm using AutoGen (ag2) + OpenAI.

Simulates a conversation between a Chief Marketing Officer and a Brand
Marketer to generate a campaign concept for a sustainable shoe brand.
A Social Media Strategist agent is also defined for use in extended,
multi-agent group chats.
"""

import os
import warnings

import autogen
from dotenv import load_dotenv
from IPython.display import Markdown, display

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_CONFIG_OPENAI = {
    "config_list": [{"model": "gpt-4o-mini", "api_key": OPENAI_API_KEY}],
    "temperature": 0.7,  # higher temp encourages more creative campaign ideas
    "timeout": 120,
}

# ---------------------------------------------------------------------------
# Agent system prompts
# ---------------------------------------------------------------------------

CMO_PROMPT = (
    "You are the Chief Marketing Officer (CMO) of a new shoe brand "
    "(sustainable). Provide high-level strategy, define target audiences, "
    "and guide the Marketer. Focus on the big picture. Be concise."
)

BRAND_MARKETER_PROMPT = (
    "You are the Brand Marketer for the shoe brand. Brainstorm creative, "
    "specific campaign ideas (digital, content, experiences). Focus on "
    "tactics and details. Suggest KPIs for your ideas."
)

SOCIAL_MEDIA_STRATEGIST_PROMPT = (
    "You are the social media strategist for the shoe brand. Brainstorm "
    "specific ideas and campaigns to launch, coordinated across social "
    "media and digital channels. Focus on tactics and details. Suggest "
    "KPIs for your ideas."
)

INITIAL_TASK_MESSAGE = """
Context: We're launching a new sustainable shoe line and need campaign ideas
Instruction: Brainstorm a campaign concept with specific elements
Input: Our sustainable, futuristic shoe brand needs marketing direction
Output: A concise campaign concept with the following structure:

Brand Marketer, let's brainstorm initial campaign ideas for our new
sustainable shoe line. Give me a distinct campaign concept. Outline:
core idea, target audience, primary channels, and 1-2 KPIs. Keep it
concise. Try to arrive at a final answer in 2-3 turns.
"""


def build_agents() -> tuple[
    autogen.ConversableAgent, autogen.ConversableAgent, autogen.ConversableAgent
]:
    """Create and return the CMO, Brand Marketer, and Social Media
    Strategist agents (all backed by OpenAI)."""
    cmo_agent = autogen.ConversableAgent(
        name="Chief_Marketing_Officer_OpenAI",
        system_message=CMO_PROMPT,
        llm_config=LLM_CONFIG_OPENAI,
        human_input_mode="NEVER",
    )

    brand_marketer_agent = autogen.ConversableAgent(
        name="Brand_Marketer_OpenAI",
        system_message=BRAND_MARKETER_PROMPT,
        llm_config=LLM_CONFIG_OPENAI,
        human_input_mode="NEVER",
    )

    social_media_strategist_agent = autogen.ConversableAgent(
        name="Social_Media_Strategist_OpenAI",
        system_message=SOCIAL_MEDIA_STRATEGIST_PROMPT,
        llm_config=LLM_CONFIG_OPENAI,
        human_input_mode="NEVER",
    )

    return cmo_agent, brand_marketer_agent, social_media_strategist_agent


def print_chat_history(chat_result: autogen.ChatResult) -> None:
    """Pretty-print a chat result's history as markdown."""
    for message in chat_result.chat_history:
        display(Markdown(message["name"]))
        print("_" * 100)
        display(Markdown(message["content"]))
        print("_" * 100)


def main() -> None:
    print("Setup Complete: Libraries installed and API keys loaded.")

    cmo_agent, brand_marketer_agent, _social_media_strategist_agent = build_agents()
    print(f"Agent '{cmo_agent.name}' created (using OpenAI).")
    print(f"Agent '{brand_marketer_agent.name}' created (using OpenAI).")
    print(f"Agent '{_social_media_strategist_agent.name}' created (using OpenAI).")

    print("--- Starting Agent Conversation (OpenAI Only) ---")
    print(
        "Chief Marketing Officer (OpenAI) initiating chat with "
        "Brand Marketer (OpenAI). Max Turns = 4"
    )
    print("--------------------------------------------------")

    chat_result = cmo_agent.initiate_chat(
        recipient=brand_marketer_agent,
        message=INITIAL_TASK_MESSAGE,
        max_turns=4,
    )

    print("--------------------------------------------------")
    print("--- Conversation Ended (OpenAI Only) ---")

    print_chat_history(chat_result)


if __name__ == "__main__":
    main()