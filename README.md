# 🏢 ResiDesk

**An AI assistant for housing society residents:** ask about society rules and issues, raise and track complaints, book amenities and see which flats are available for rent.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-3.8_Flash-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-80_passing-2EA44F)

IIT Patna "Generative AI & Agentic AI for Developers" (Batch 2), Project 3: AI Operations Assistant with Agentic AI.
Runs locally; no paid services needed (free Gemini key, optional local Ollama model).

## 🧩 Problem → 💡 Solution

| Problem | Solution |
|---|---|
| Residents chase the facility manager on WhatsApp for rules, water cuts and complaint updates | Chat assistant that answers from society data, with sources |
| Complaints are vague, duplicated or raised during a known outage | Duplicate check, known-issue warning and auto-triage with SLA |
| Amenity bookings clash or break rules | Booking rules checked in code before anything is saved |
| No single place to see flats for rent | Rental notice board with cards by flat type and full flat details |

## ✨ Features

- 💬 **Agentic tool calling (LangGraph):** 11 tools; the LLM picks tools, code enforces the rules
- ✅ **Human approval:** every complaint, booking and rental listing is shown on a card (Approve / Edit / Cancel) before saving
- 🛡️ **Guardrails:** blocks prompt injection, other residents' details, card and Aadhaar numbers; emergency words show emergency numbers
- 🚦 **Auto-triage:** "leaking", "no water", "sparking" → High priority, 4-hour SLA
- 🏠 **Flats and rentals:** any flat's layout from its number; flats for rent as cards by type; owners list only their own flat
- 🔁 **Model routing and fallback:** simple questions → small model, records → Gemini; if one fails, the other answers
- 🔍 **Explainability:** under each answer, the route, model, tool results and LangSmith trace link

## 🏗️ Architecture

```mermaid
flowchart TD
    U[👤 Resident<br/>Streamlit app] --> G{🛡️ Guard}
    G -->|blocked| B[Safe reply<br/>LLM not called]
    G -->|allowed| R[🚦 Router<br/>small or main model]
    R --> A[🤖 Agent<br/>LangGraph + Gemini]
    A -->|needs information| L[🔎 Lookup tools<br/>rules · service status · complaints · flats & rentals]
    A -->|wants to save| W[✍️ Action tools<br/>complaint · booking · rental listing]
    W --> C{✅ Approval card<br/>Approve / Edit / Cancel}
    L <--> D[(💾 JSON + SQLite)]
    C -->|approved| D
    L -->|results| A
    C -->|result| A
    A -->|answer| U
```

- The **guard** stops injection, privacy and card or Aadhaar requests before the LLM; the **router** picks the model, with fallback if one fails.
- **Lookup tools** only read data. **Action tools** check the rules in code and pause for the resident's approval before saving.

## 🛠️ Tech stack

Python · LangGraph · LangChain · Google Gemini (`gemini-3.8-flash`, backup `gemini-3.1-flash-lite`) · Ollama `gemma4:e4b` (optional) · Streamlit · SQLite · BM25 · Pydantic · pytest · LangSmith (optional)

## 📁 Project structure

```
app.py          Streamlit UI          tools.py        tools over JSON + SQLite
config.py       settings              check_models.py checks the models answer
agent/          graph, nodes, tool schemas, prompt, guardrails, triage, router
data/           sample data (residents, 312 flats, rentals, rules, services, amenities) + policy documents
tests/          80 pytest tests with fake models (no API key needed)
```

## 🚀 Setup and run

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add your free Gemini key
streamlit run app.py                                   # open the app
python -m pytest                                       # run the tests
```

All sample data is in `data/`; the database `data/society.db` is created on first run.

## ⚙️ Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Gemini API key |
| `LLM_MODEL` | `gemini-3.8-flash` | Main model |
| `SMALL_LLM_MODEL` | `gemma4:e4b` | Optional local model (Ollama) |
| `BACKUP_LLM_MODEL` | `gemini-3.1-flash-lite` | Small model when Ollama is off |
| `TIMEZONE` | `Asia/Kolkata` | Dates and times in IST |
| `LANGSMITH_TRACING` | `false` | Optional tracing (needs `LANGSMITH_API_KEY`) |

## 🧪 Sample inputs and outputs

Sign in: **Tower B**, flat **1204** (Neha Gupta, owner).

| You ask | You get |
|---|---|
| Is there any water cut today? | Tower B: scheduled cut 10:00–14:00 |
| No water in my flat, raise a complaint | Approval card: High priority, 4-hour SLA, known-issue warning |
| The bathroom tap is dripping, raise a complaint | Shows open complaint CMP-1001 first (duplicate check) |
| Any flats available for rent? → 2BHK | 4 cards from Rs 21,000; "View details" shows areas, facing, view |
| Rent out my flat for Rs 22,000 from 1 Feb | Listing card (only rent and date needed), then ID like RNT-3013 |
| Book the guest room for 27 Dec | Booking card with the fee, then a booking ID |
| Who lives in A-302? | Blocked by the guard (privacy) |

## 🧠 Design decisions

- **LLM chooses, code decides:** identity, rules, duplicates, triage and approval are in code, so a wrong LLM output cannot save bad data
- **Flat from sign-in, never from chat:** residents only see and change their own records
- **Every tool returns a status** (`ok`, `not_found`, `invalid` ...), so errors are explained, not crashed
- **Rules checked twice:** before the approval card and again when saving

## ⚠️ Limitations

- **No real authentication (demo):** residents select their tower and flat; a real version would use OTP or the society app login
- Guardrails, routing and triage use keyword rules
- Sample data is fictional; memory resets when the app restarts (records stay in SQLite)
- Agentic RAG over the policy documents in `data/documents` is planned next
