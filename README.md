# Multi-Agent Marketing Brainstorm

A small AutoGen (ag2) project that simulates a marketing team of AI agents
brainstorming a campaign concept for a sustainable shoe brand.

## What it does

Three role-based agents are defined, each with its own system prompt:

- **Chief Marketing Officer** — sets high-level strategy and target audience
- **Brand Marketer** — brainstorms specific, tactical campaign ideas and KPIs
- **Social Media Strategist** — plans coordinated social/digital tactics

The CMO agent kicks off a conversation with the Brand Marketer agent, and
the two exchange ideas over a few turns to converge on a campaign concept
(core idea, target audience, channels, and KPIs).

## Setup

1. Clone the repo and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API key(s):

   ```bash
   cp .env.example .env
   ```

3. Run the script:

   ```bash
   python MultiAgent.py
   ```

## Sample output

```
Chief_Marketing_Officer_OpenAI
____________________________________________________________________________________________
Brand Marketer, let's brainstorm initial campaign ideas for our new sustainable shoe line...
____________________________________________________________________________________________
Brand_Marketer_OpenAI
____________________________________________________________________________________________
Core idea: "Step Lightly" — a campaign centered on the brand's low-carbon
manufacturing story...
____________________________________________________________________________________________
```

## Tech stack

- [AutoGen / ag2](https://github.com/ag2ai/ag2) — multi-agent orchestration
- OpenAI `gpt-4o-mini` — underlying LLM for each agent
- `python-dotenv` — environment variable management

## Notes

- The Social Media Strategist agent is defined but not yet wired into the
  conversation — it's set up for extending this into a 3-agent group chat.
- Requires an OpenAI API key.
