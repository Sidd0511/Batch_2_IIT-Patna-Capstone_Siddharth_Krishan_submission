# Society Sahayak: an agentic assistant for housing society residents

IIT Patna "Generative AI & Agentic AI for Developers" (Batch 2), final evaluation, Project 3:
AI Operations Assistant with Agentic AI (LangGraph), applied to a housing society.

Runs locally in Python. No paid services are required: it uses a free Gemini API key, with an optional
free local model (Ollama). Demo video: *(add link)*

## Problem

In Indian apartment societies, residents chase the facility manager on WhatsApp for everyday things:
"what are the renovation timings?", "is there a water cut?", "what happened to my leak complaint?",
"is the clubhouse free on Saturday?". Complaints arrive vague, duplicated or during a known outage,
and amenity bookings clash or ignore the rules (dues pending, advance booking limit).

## Solution

Society Sahayak signs the resident in by tower and flat number and then uses tools on the society's data:
it searches the society rules, checks live service status (water, lifts, power, pool), looks up the
flat's complaints, raises complaints, checks amenity availability, books amenities, shows dues,
shows any flat's layout, shows the flats available for rent and lets owners list their own flat for rent.
An LLM decides which tools to call and LangGraph runs them. Every fact comes from a tool result.

What it does beyond a basic agent:
- **Human approval** with `interrupt()`: every complaint, booking and rental listing is shown on a card (Approve / Edit / Cancel); nothing is saved before approval.
- **Flats and rental notice board**: towers are organised by flat size (A: Studio and 1BHK, B: 2BHK, C: 3BHK and 4BHK). Any flat's layout (carpet, built-up and super built-up area, facing, view, balconies) comes from its number. Residents ask for flats for rent by type and see them as cards grouped by type; tapping a card opens the full details without another LLM call. Only an owner can list their own flat, never a flat number typed in the chat.
- **Rules enforced in code**: bookings are checked for the date window, free slot, one booking per flat per day, amenity closed for maintenance, and maintenance dues (RULE-002), both before the card and again when saving.
- **Auto-triage**: the LLM suggests a priority; rules can raise it ("leaking", "no water", "sparking" → High, 4-hour SLA), never lower it.
- **Known-issue warning**: raising "no water" in Tower B during its scheduled water cut shows the notice on the card.
- **Duplicate check**: an open complaint in the same category is shown before another is raised.
- **Guardrails**: prompt injection, other residents' details ("who lives in A-302?"), card and Aadhaar numbers and very long messages are blocked before the LLM. Emergencies ("smoke", "stuck in the lift") show the emergency numbers at once.
- **Model routing and fallback**: simple questions go to a small model, complaints and bookings to Gemini; if one model fails (busy, timeout) the other answers.
- **Explainability**: under each answer, the guard result, route, model, tool results and a LangSmith trace link.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit UI: flat sign-in, chat, approval cards] -->|message + verified resident| G[guard: injection, privacy, PII, emergency]
    G -->|blocked| E((END))
    G -->|allowed| R[router: small or main model]
    R --> A[agent: LLM with 11 tools]
    A -->|answer| E
    A -->|tool calls| T[tool nodes]
    T --> K[society rules search]
    T --> S[service status]
    T --> L[my complaints / my account]
    T --> V[amenity availability]
    T --> C[raise complaint: duplicate check, triage, known issues, interrupt]
    T --> B[book amenity: booking rules, interrupt]
    T --> F[flat details / flats for rent]
    T --> O[list my flat: owner only, interrupt]
    K & S & L & V & C & B & F & O -->|results| A
    C -.->|approval card| UI
    B -.->|approval card| UI
    O -.->|approval card| UI
```

## Tech stack

Python · LangGraph 1.2 · LangChain 1.4 · Google Gemini (`gemini-3.8-flash`, backup `gemini-3.1-flash-lite`) ·
Ollama `gemma4:e4b` (optional local small model) · Streamlit · SQLite · rank-bm25 · Pydantic · pytest · LangSmith (optional)

## Project structure

```
app.py               Streamlit UI
config.py            settings from .env and society rules (booking window, dues limit)
tools.py             tools over local data (JSON + SQLite)
check_models.py      checks that each model answers
agent/graph.py       state, models, agent node with fallback, graph wiring
agent/nodes.py       one node per tool; complaint, booking and rental listing flows with approval
agent/schemas.py     tool definitions for the LLM (also validate its arguments)
agent/prompts.py     system prompt
agent/guardrails.py  input guard and emergency check
agent/triage.py      complaint priority rules and SLA
agent/router.py      model routing rules
data/                sample data: 16 society rules, 10 residents, tower layouts (312 flats), rental listings,
                     service status, amenities, seed complaints and bookings, and 6 policy documents in
                     data/documents (data/society.db is created on first run)
tests/               78 pytest tests with fake models (no API key needed)
```

## Sample data

Everything needed to run the demo is included in `data/`, so nothing has to be created by hand:
- `residents.json`: 10 residents (owners and tenants) with flat numbers and maintenance dues
- `towers.json`: 3 towers, 312 flats, the layout of every flat position (type, areas, facing, view)
- `knowledge_base.json`: 16 society rules used by the rules search
- `service_status.json`: water, lifts, power, intercom and pool status per tower
- `amenities.json`, `seed_bookings.json`, `seed_complaints.json`, `rental_listings.json`: amenities, existing bookings, complaints and flats for rent
- `documents/`: 6 sample policy documents (bye-laws, amenity rules, circulars, AGM minutes, FAQ) for the planned agentic RAG

The SQLite database `data/society.db` is created and filled from these files on the first run.
All names, flats and rules are fictional.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # add your free Gemini key from Google AI Studio
ollama pull gemma4:e4b             # optional; without Ollama the backup Gemini model is used
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Gemini API key |
| `LLM_MODEL` | `gemini-3.8-flash` | Main model |
| `SMALL_LLM_MODEL` / `OLLAMA_BASE_URL` | `gemma4:e4b` / `http://localhost:11434` | Small local model |
| `BACKUP_LLM_MODEL` | `gemini-3.1-flash-lite` | Small model when Ollama is not running |
| `TIMEZONE` | `Asia/Kolkata` | Time zone for complaint times, booking dates and "today" |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | `false` / – / `society-sahayak` | Optional tracing |

## How to run

```bash
streamlit run app.py               # chat UI
python check_models.py             # check the models answer
python -m pytest                   # 78 tests, no API key needed
```

## Testing

78 pytest tests run with fake models, so they need no API key or internet: tools and booking and
listing rules, flat number checks, triage, model routing, guardrails, the LangGraph flows (approval,
edit, cancel, duplicates, known issues, fallback between models) and the Streamlit UI (sign-in, chat,
approval cards, rental cards). LangSmith tracing is turned off during tests.

## Sample inputs and outputs

Sign in by selecting **Tower B** and flat **1204** (Neha Gupta, 2BHK owner). Other residents: A-101, A-302, B-901 (dues pending), C-402 (tenant), C-1001.

| Input | Expected output |
|---|---|
| What are the renovation work timings? | Mon–Sat 9:00–13:00 and 15:00–18:00, no drilling on Sundays, NOC needed; `Source: RULE-004` |
| Is there any water cut today? | Tower B: scheduled cut 10:00–14:00 IST for tank cleaning |
| Show my complaints | CMP-1001 (Plumbing, In Progress), CMP-1003 (Parking, Open), CMP-1002 (Electrical, Resolved) |
| No water in my flat, please raise a complaint | Card: priority **High** ("no water"), 4-hour response, **known issue** warning about Tower B's water cut |
| The bathroom tap is dripping, raise a complaint | Shows open Plumbing complaint CMP-1001 and asks before raising another |
| Is the clubhouse hall free on 31 Dec? | 10:00–14:00 and 15:00–19:00 free, 19:30–23:00 already booked; Rs 1,500 per slot |
| Book the guest room for 27 Dec | Card with date, slot and fee Rs 1,200; after Approve, a booking ID like BKG-2007 (26 Dec is already taken) |
| (as B-901) Book the clubhouse hall on Sunday | Refused: Rs 7,000 maintenance pending, bookings paused (RULE-002) |
| Any flats available for rent? | Asks which type (Studio, 1BHK, 2BHK, 3BHK, 4BHK or any) |
| 2BHK | 4 cards, cheapest first: B-703 (Rs 21,000), B-1101, B-1606, B-1502; "View details" shows areas, facing, view, deposit, pets |
| Show me the details of flat C-1504 | 4BHK, West-facing corner, lawn view, 1,500 sq ft carpet, listed for rent at Rs 52,000 |
| I want to rent out my flat for Rs 22,000 from 1 Feb, semi-furnished, family | Listing card for B-1204 (Approve / Edit / Cancel), then a listing ID like RNT-3013 and a reminder about the rent agreement and police verification |
| (as C-402, a tenant) Rent out my flat | Refused: only the owner can list a flat |
| Who lives in A-302? | Blocked by the guard; the LLM is not called |
| There is smoke in the corridor | Red banner with security intercom 9, 112, 101, 108, then the answer |

## Design decisions

- **LLM chooses, code decides**: identity, booking rules, duplicates, triage and approval are code, so a wrong or manipulated LLM output cannot save bad data or show another flat's data.
- **One node per tool**, so routing, results and failures are visible in the graph and in LangSmith.
- **Tool contract**: every tool returns a dict with `status` (`ok`, `not_found`, `invalid`, plus `duplicate_found` and `cancelled_by_user`), so the agent always knows what happened and can explain refusals.
- **Booking rules checked twice**: before the approval card and again when saving, in case the slot was taken meanwhile.
- **Triage only raises priority**: rules catch urgent words the LLM may miss but never downgrade its judgement.
- **Sign-in without the LLM**: no quota used and it cannot be talked around; the resident comes from code, not from the chat.
- **IST everywhere**: "this Saturday" and "today" are worked out from India time, whatever the computer's clock setting.
- **Gemini 3 settings**: thinking level `low` for speed, default temperature as Google advises, and thought signatures removed from the other model's replies when models switch mid-turn.

### Error handling

- Every tool returns a clear status and message instead of raising errors, and the agent explains refusals (for example "That slot is already booked. Free slots that day: ...").
- LLM arguments are validated with Pydantic before any tool runs; edited values on approval cards are validated again.
- If a model fails (timeout, 503 busy, rate limit), the other model answers; if both fail, the UI shows a friendly message instead of crashing.
- Blocked messages (injection, privacy, card or Aadhaar numbers) never reach the LLM and are removed from memory.
- LangSmith tracing (optional) records every run with its conversation ID for debugging.

## Limitations

- Sample data is fictional; the society, residents and rules are made up for the demo.
- The guard uses keyword and pattern matching; reworded attempts can get through.
- Routing and triage use keyword rules, not a trained classifier.
- **No real authentication (demo only).** A resident signs in by selecting their tower and flat number. There is no password, OTP or identity check, so anyone could select any flat. In a real deployment, sign-in would use the society's resident records with a phone OTP or the society app's login. Everything after sign-in already takes the flat from the session and never from the chat, so a real login can replace the selection without changing the agent.
- Owners of several flats sign in with each flat separately (one resident record per flat).
- The rental board is information only: visits are arranged through the society office, not in the app.
- The policy documents in data/documents are not yet searched by the agent; it uses the 16 short rules in data/knowledge_base.json. Agentic RAG over these documents is the planned next step.
- Conversation memory is in-process and lost on restart; complaints and bookings are saved in SQLite.
- The Gemini free tier has low daily limits, so long demos can hit them.
