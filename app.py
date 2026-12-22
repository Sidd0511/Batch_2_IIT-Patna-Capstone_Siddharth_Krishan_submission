# Streamlit chat UI for ResiDesk, the resident assistant of a housing society.
# Run with: streamlit run app.py
#
# How a session works:
#   1. The assistant greets the resident and shows tower and flat number lists (fixed text, no LLM call).
#   2. The resident selects their tower and flat. The app checks it with get_resident (no LLM call).
#   3. Once verified, the chat box appears and every message goes to the LangGraph agent
#      together with the verified resident.
import json
import os
import types
import uuid
from datetime import date

import streamlit as st
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command
from langsmith import Client

import config
from agent.graph import build_graph, create_backup_llm, create_llm, create_small_llm
from tools import AMENITIES, TOWERS, get_flat_details, get_resident, now_ist, setup_database

st.set_page_config(page_title="ResiDesk", page_icon="🏢", layout="centered")
st.title("🏢 ResiDesk")
st.caption(f"Resident assistant for {config.SOCIETY_NAME}")
setup_database()

# The first message of every conversation
GREETING = """Namaste! I'm **ResiDesk**, your society's assistant. I can help you:

- answer questions about society rules (maintenance, parking, pets, renovation, water timings ...)
- check if water, lifts, power backup or other services have a problem right now
- raise a complaint and track your complaints
- book the clubhouse hall, party lawn, guest room, badminton court or pool deck
- check your maintenance dues and bookings
- see which flats are available for rent, view any flat's layout, or list your own flat for rent

You review and approve every complaint, booking and listing before it is saved.
Please don't share card numbers, Aadhaar numbers or passwords here.

**To begin, select your tower and flat number below.**"""

# Example questions shown as buttons after sign-in
EXAMPLE_QUESTIONS = ["Is there any water cut today?", "Any flats available for rent?",
                     "Is the clubhouse hall free this Saturday?"]

# Shown above an answer when the message sounds like an emergency (RULE-016)
EMERGENCY_TEXT = ("**If someone is in danger, call now:** security gate on intercom **9**, "
                  "emergency **112**, fire **101**, ambulance **108**.")


# Details window for a flat on the rental notice board (opened from a card; no LLM call)
@st.dialog("Flat details")
def show_flat_details(listing):
    st.subheader(f"{listing['flat_no']} · {listing['type']}")
    st.caption(f"Tower {listing['tower']}, floor {listing['floor']} · {listing['facing']} facing · "
               f"{listing['view']} view{' · corner flat' if listing.get('corner') else ''}")
    left, right = st.columns(2)
    left.markdown(f"**Rent:** Rs {listing['rent_per_month']:,} per month")
    deposit = listing.get("security_deposit")
    left.markdown(f"**Deposit:** {'Rs ' + format(deposit, ',') if deposit is not None else 'Not specified'}")
    left.markdown(f"**Available from:** {listing['available_from']}")
    left.markdown(f"**Furnishing:** {listing['furnishing'] or 'Not specified'}")
    left.markdown(f"**Tenants:** {listing['tenant_preference'] or 'Not specified'}")
    pets = listing.get("pets_allowed")
    left.markdown(f"**Pets:** {'Not specified' if pets is None else ('Allowed' if pets else 'Not allowed')}")
    right.markdown(f"**Carpet area:** {listing['carpet_area_sqft']} sq ft")
    right.markdown(f"**Built-up area:** {listing['built_up_area_sqft']} sq ft")
    right.markdown(f"**Super built-up:** {listing['super_built_up_area_sqft']} sq ft")
    right.markdown(f"**Balconies:** {listing['balconies']} · **Bathrooms:** {listing['bathrooms']}")
    right.markdown(f"**Parking:** {listing['parking_slots']} slot")
    if listing.get("servant_room"):
        right.markdown("**Servant room:** yes")
    st.info("To arrange a visit, please contact the society office.")


# Build the graph once and reuse it on every rerun. The small model is Ollama; if Ollama is
# not running, a lighter Gemini model is the small model and backup instead.
@st.cache_resource
def load_graph():
    try:
        small_llm = create_small_llm()
        small_name = config.SMALL_LLM_MODEL
        small_status = small_name
    except Exception as error:
        small_llm = create_backup_llm()
        small_name = config.BACKUP_LLM_MODEL
        small_status = f"{small_name} (Ollama not available: {error})"
    return build_graph(create_llm(), small_llm, small_name), small_status


try:
    graph, small_status = load_graph()
except Exception as error:
    st.error(f"Could not start the main model. Check GOOGLE_API_KEY in your .env file. ({error})")
    st.stop()


# Start a fresh conversation: new ID, greeting only, nobody signed in
def start_conversation():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = [{"role": "assistant", "content": GREETING}]
    st.session_state.pending = None
    st.session_state.resident = None
    st.session_state.asked_question = False
    st.session_state.sign_in_error = ""


if "thread_id" not in st.session_state:
    start_conversation()

tracing = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"

# Sidebar: who is signed in, dues, reset button and model information
with st.sidebar:
    st.header("Session")
    resident = st.session_state.resident
    if resident:
        flat_type = get_flat_details(resident["flat_no"])["flat"]["type"]
        st.success(f"Signed in: **{resident['name']}**  \nFlat {resident['flat_no']} · {flat_type} · Tower {resident['tower']}")
        if resident["dues_pending"]:
            st.warning(f"Maintenance dues: Rs {resident['dues_pending']} ({resident['dues_months_pending']} month(s))")
        else:
            st.caption("Maintenance dues: none")
    else:
        st.info("Not signed in yet. Select your tower and flat to begin.")
    if st.button("New conversation", use_container_width=True):
        start_conversation()
        st.rerun()
    st.divider()
    st.caption(f"Main model: {config.LLM_MODEL}")
    st.caption(f"Small model: {small_status}")
    st.caption(f"LangSmith tracing: {'on, project ' + os.getenv('LANGSMITH_PROJECT', '') if tracing else 'off'}")
    st.caption(f"Today: {now_ist().strftime('%a %d %b %Y, %H:%M')} IST")
    st.caption(f"Conversation ID: {st.session_state.thread_id[:8]}")


# Step 2: check the flat number from the sign-in box (no LLM call).
# On success, add a welcome message to the chat; otherwise show an error under the box.
def sign_in(flat_no):
    result = get_resident(flat_no)
    if result["status"] == "ok":
        resident = result["resident"]
        st.session_state.resident = resident
        st.session_state.sign_in_error = ""
        welcome = (f"Welcome, **{resident['name']}** (flat {resident['flat_no']}, Tower {resident['tower']}). "
                   "How can I help you today?")
        if resident["dues_months_pending"] >= config.DUES_BLOCK_MONTHS:
            welcome += (f"\n\nNote: Rs {resident['dues_pending']} of maintenance is pending, so amenity bookings "
                        "are paused until it is paid.")
        st.session_state.history.append({"role": "assistant", "content": welcome})
    else:
        st.session_state.sign_in_error = f"{result['message']} Please check and try again."


# Step 3: run the graph for a new message or for the answer to a confirmation card, then save
# either the assistant's answer (with its explanation) or the new card to show.
def run_graph(graph_input):
    thread_id = st.session_state.thread_id
    # Our own ID for this run, so we can link to its trace in LangSmith afterwards
    run_id = uuid.uuid4()
    settings = {"configurable": {"thread_id": thread_id},
                "run_id": run_id,
                # These name and tag each run in LangSmith, so one conversation is easy to find
                "run_name": "ResiDesk turn",
                "tags": ["residesk", f"conversation:{thread_id}"],
                "metadata": {"conversation_id": thread_id}}
    try:
        with st.spinner("Thinking..."):
            result = graph.invoke(graph_input, settings)
    except Exception as error:
        st.session_state.history.append({"role": "assistant", "content":
            "Sorry, I couldn't get an answer from the AI models right now (they may be busy). "
            f"Please try again in a minute.\n\nDetails: `{type(error).__name__}: {str(error)[:200]}`"})
        return

    # The graph paused before saving a complaint or booking: show the confirmation card
    if result.get("__interrupt__"):
        st.session_state.pending = result["__interrupt__"][0].value
        return
    st.session_state.pending = None

    # Tool results of this turn: every ToolMessage after the user's last message,
    # with a one-line summary of what came back
    tool_lines = []
    raw_results = []
    rentals = []
    for message in reversed(result["messages"]):
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, ToolMessage):
            continue
        tool_result = json.loads(message.content)
        status = tool_result.get("status")
        if status == "ok" and message.name == "SearchSocietyRules":
            summary = ", ".join(f"{a['article_id']} {a['title']}" for a in tool_result["articles"])
        elif status == "ok" and message.name == "CheckServiceStatus":
            summary = ", ".join(f"{s['service']}: {s['status']}" for s in tool_result["services"])
        elif status == "ok" and message.name == "LookupComplaints":
            summary = ", ".join(f"{c['complaint_id']} ({c['category']}, {c['status']})" for c in tool_result["complaints"])
        elif status == "ok" and message.name == "RaiseComplaint":
            c = tool_result["complaint"]
            summary = f"{c['complaint_id']} created, priority {c['priority']}, SLA {c['sla']}"
        elif status == "ok" and message.name == "CheckAmenityAvailability":
            free = [s["slot"] for s in tool_result["slots"] if s["available"]]
            summary = f"{tool_result['amenity']} on {tool_result['date']}: free {', '.join(free) or 'none'}"
        elif status == "ok" and message.name == "BookAmenity":
            b = tool_result["booking"]
            summary = f"{b['booking_id']} confirmed: {b['amenity']} {b['date']} {b['slot']}, Rs {b['fee']}"
        elif status == "ok" and message.name == "LookupMyAccount":
            summary = f"dues Rs {tool_result['dues_pending']}, {len(tool_result['upcoming_bookings'])} upcoming booking(s)"
        elif status == "ok" and message.name == "GetFlatDetails":
            f = tool_result["flat"]
            summary = f"{f['flat_no']}: {f['type']}, {f['carpet_area_sqft']} sq ft carpet, {f['facing']} facing"
        elif status == "ok" and message.name == "SearchFlatsForRent":
            summary = f"{tool_result['count']} flat(s): " + ", ".join(f"{l['flat_no']} ({l['type']})" for l in tool_result["listings"])
        elif status == "ok" and message.name == "ListMyFlatForRent":
            l = tool_result["listing"]
            summary = f"{l['listing_id']} listed: {l['flat_no']} at Rs {l['rent_per_month']}"
        elif status == "ok" and message.name == "VerifyResident":
            summary = f"{tool_result['resident']['name']} ({tool_result['resident']['flat_no']})"
        else:
            summary = tool_result.get("message", "")
        tool_lines.insert(0, f"**{message.name}** → `{status}` {summary}")
        raw_results.insert(0, {"tool": message.name, "result": tool_result})
        # Rental search results are also shown as cards under the answer
        if status == "ok" and message.name == "SearchFlatsForRent":
            rentals = tool_result["listings"]

    # Link to this run's trace in LangSmith (only when tracing is on). The link is built
    # from our run ID; LangSmith shows the trace as soon as it has arrived.
    trace = "tracing off"
    if tracing:
        try:
            url = Client().get_run_url(run=types.SimpleNamespace(id=run_id),
                                       project_name=os.getenv("LANGSMITH_PROJECT", "default"))
            trace = f"[Open this trace in LangSmith]({url})"
        except Exception:
            trace = f"LangSmith tag conversation:{thread_id}"

    details = {"Input guard": result.get("guard_reason", ""),
               "Route": result.get("route_reason", "") if not result.get("blocked") else "Stopped by the input guard",
               "Model": result.get("model_used", "") if not result.get("blocked") else "none (LLM not called)",
               "Trace": trace}
    # .text gives plain text: Gemini 3 returns its answer as a list of content blocks
    st.session_state.history.append({"role": "assistant", "content": result["messages"][-1].text,
                                     "details": details, "tool_lines": tool_lines, "raw_results": raw_results,
                                     "emergency": result.get("emergency", False), "rentals": rentals})


# Send a resident's question to the agent, with the verified resident attached.
# The question is shown straight away, with "Thinking..." under it while the agent works.
def ask(text):
    st.session_state.history.append({"role": "user", "content": text})
    st.session_state.asked_question = True
    with st.chat_message("user", avatar="🧑"):
        st.markdown(text)
    with st.chat_message("assistant", avatar="🏢"):
        run_graph({"messages": [HumanMessage(text)], "resident": st.session_state.resident})


# Show the chat history; under each agent answer, rental cards (if any) and an explanation panel
for number, item in enumerate(st.session_state.history):
    avatar = "🏢" if item["role"] == "assistant" else "🧑"
    with st.chat_message(item["role"], avatar=avatar):
        if item.get("emergency"):
            st.error(EMERGENCY_TEXT)
        st.markdown(item["content"])
        # Rental notice board: one tab per flat type found, each flat as a card with a details button
        if item.get("rentals"):
            found_types = [t for t in config.FLAT_TYPES if any(l["type"] == t for l in item["rentals"])]
            tab_names = ["All"] + found_types if len(found_types) > 1 else found_types
            for tab, tab_type in zip(st.tabs(tab_names), tab_names):
                with tab:
                    for listing in item["rentals"]:
                        if tab_type != "All" and listing["type"] != tab_type:
                            continue
                        with st.container(border=True):
                            info, button = st.columns([3, 1])
                            info.markdown(f"**{listing['flat_no']}** · {listing['type']} · **Rs {listing['rent_per_month']:,}**/month  \n"
                                          f"{listing['furnishing'] or 'Furnishing not specified'} · available {listing['available_from']} · {listing['view']} view")
                            if button.button("View details", key=f"view-{number}-{tab_type}-{listing['listing_id']}"):
                                show_flat_details(listing)
        if item.get("details"):
            with st.expander("How this answer was made"):
                for label, value in item["details"].items():
                    st.markdown(f"**{label}:** {value}")
                st.markdown("**Tool results:**")
                if item["tool_lines"]:
                    for line in item["tool_lines"]:
                        st.markdown(f"- {line}")
                    st.caption("Full tool output")
                    st.json(item["raw_results"], expanded=False)
                else:
                    st.markdown("- none (answered without tools)")

# Example question buttons, shown after sign-in until the first question is asked
signed_in = st.session_state.resident is not None
if signed_in and not st.session_state.asked_question:
    st.caption("Try one of these:")
    columns = st.columns(len(EXAMPLE_QUESTIONS))
    for column, question in zip(columns, EXAMPLE_QUESTIONS):
        if column.button(question, use_container_width=True):
            ask(question)
            st.rerun()

# Confirmation card for a new complaint
pending = st.session_state.pending
if pending and pending["type"] == "confirm_complaint":
    complaint = pending["complaint"]
    with st.container(border=True):
        st.subheader("📝 Confirm new complaint")
        st.caption(f"Priority: **{complaint['priority']}** · Response within: **{complaint['sla']}** · "
                   f"{complaint['priority_reason']}")
        # Known issue on the service board: the resident may not need a complaint
        for issue in complaint.get("known_issues", []):
            st.warning(f"**Known issue: {issue['service']} is {issue['status']}.** {issue['message']}  \n"
                       "The society is already aware of this. You can still raise the complaint if you need to.")
        with st.form("confirm_complaint"):
            title = st.text_input("Title", complaint["title"])
            description = st.text_area("Description", complaint["description"])
            category = st.selectbox("Category", config.COMPLAINT_CATEGORIES,
                                    index=config.COMPLAINT_CATEGORIES.index(complaint["category"]))
            priority = st.selectbox("Priority", config.PRIORITIES, index=config.PRIORITIES.index(complaint["priority"]))
            approve, edit, cancel = st.columns(3)
            approved = approve.form_submit_button("Approve", type="primary", use_container_width=True)
            edited = edit.form_submit_button("Save edits and raise", use_container_width=True)
            cancelled = cancel.form_submit_button("Cancel", use_container_width=True)
        if approved:
            run_graph(Command(resume={"action": "approve"}))
            st.rerun()
        if edited:
            new_complaint = {"title": title, "description": description, "category": category, "priority": priority}
            run_graph(Command(resume={"action": "edit", "complaint": new_complaint}))
            st.rerun()
        if cancelled:
            run_graph(Command(resume={"action": "cancel"}))
            st.rerun()

# Confirmation card for a new amenity booking
if pending and pending["type"] == "confirm_booking":
    booking = pending["booking"]
    amenity = AMENITIES[booking["amenity_id"]]
    with st.container(border=True):
        st.subheader(f"📅 Confirm booking: {booking['amenity']}")
        st.caption(f"Fee: **Rs {booking['fee']}** · Capacity: {booking['capacity']} people · "
                   "Rules: see RULE-010 to RULE-012")
        with st.form("confirm_booking"):
            booking_date = st.date_input("Date", date.fromisoformat(booking["date"]))
            slot = st.selectbox("Slot", amenity["slots"], index=amenity["slots"].index(booking["slot"]))
            approve, edit, cancel = st.columns(3)
            approved = approve.form_submit_button("Approve", type="primary", use_container_width=True)
            edited = edit.form_submit_button("Save changes and book", use_container_width=True)
            cancelled = cancel.form_submit_button("Cancel", use_container_width=True)
        if approved:
            run_graph(Command(resume={"action": "approve"}))
            st.rerun()
        if edited:
            run_graph(Command(resume={"action": "edit",
                                      "booking": {"date": booking_date.isoformat(), "slot": slot}}))
            st.rerun()
        if cancelled:
            run_graph(Command(resume={"action": "cancel"}))
            st.rerun()

# Confirmation card for listing the owner's flat for rent
if pending and pending["type"] == "confirm_listing":
    listing = pending["listing"]
    with st.container(border=True):
        st.subheader(f"🏠 Confirm rental listing: {listing['flat_no']}")
        st.caption(f"{listing['type']} · {listing['carpet_area_sqft']} sq ft carpet · {listing['facing']} facing · "
                   f"{listing['view']} view. It will appear on the society's rental notice board.")
        with st.form("confirm_listing"):
            rent = st.number_input("Rent per month (Rs)", min_value=1, value=int(listing["rent_per_month"]), step=500)
            deposit = st.number_input("Security deposit (Rs, optional: 0 = not specified)", min_value=0,
                                      value=int(listing["security_deposit"] or 0), step=1000)
            available_from = st.date_input("Available from", date.fromisoformat(listing["available_from"]))
            # Optional fields: "Not specified" is saved as empty
            furnishing_choices = ["Not specified"] + config.FURNISHING_OPTIONS
            furnishing = st.selectbox("Furnishing (optional)", furnishing_choices,
                                      index=furnishing_choices.index(listing["furnishing"] or "Not specified"))
            preference_choices = ["Not specified"] + config.TENANT_PREFERENCES
            preference = st.selectbox("Tenant preference (optional)", preference_choices,
                                      index=preference_choices.index(listing["tenant_preference"] or "Not specified"))
            pets_choices = ["Not specified", "Allowed", "Not allowed"]
            pets_now = "Not specified" if listing["pets_allowed"] is None else ("Allowed" if listing["pets_allowed"] else "Not allowed")
            pets = st.selectbox("Pets (optional)", pets_choices, index=pets_choices.index(pets_now))
            approve, edit, cancel = st.columns(3)
            approved = approve.form_submit_button("Approve", type="primary", use_container_width=True)
            edited = edit.form_submit_button("Save edits and list", use_container_width=True)
            cancelled = cancel.form_submit_button("Cancel", use_container_width=True)
        if approved:
            run_graph(Command(resume={"action": "approve"}))
            st.rerun()
        if edited:
            new_listing = {"rent_per_month": int(rent), "available_from": available_from.isoformat(),
                           "furnishing": None if furnishing == "Not specified" else furnishing,
                           "tenant_preference": None if preference == "Not specified" else preference,
                           "security_deposit": int(deposit) if deposit else None,
                           "pets_allowed": None if pets == "Not specified" else pets == "Allowed"}
            run_graph(Command(resume={"action": "edit", "listing": new_listing}))
            st.rerun()
        if cancelled:
            run_graph(Command(resume={"action": "cancel"}))
            st.rerun()

# Before sign-in: tower and flat number lists (demo sign-in, no password; see README).
# After sign-in: the chat box (turned off while a confirmation card is waiting).
if not signed_in:
    left, right = st.columns(2)
    tower = left.selectbox("Tower", list(TOWERS),
                           format_func=lambda t: f"Tower {t} ({', '.join(TOWERS[t]['flat_types'])})")
    # Every flat in the chosen tower: floor number + position, e.g. 1204. Type to filter the list.
    flats = [f"{floor}{position}" for floor in range(1, TOWERS[tower]["floors"] + 1) for position in TOWERS[tower]["layout"]]
    flat = right.selectbox("Flat number", flats, index=None, placeholder="Select or type, e.g. 1204")
    if st.session_state.sign_in_error:
        st.error(st.session_state.sign_in_error)
    if st.button("Start", type="primary"):
        if flat is None:
            st.session_state.sign_in_error = "Please select your flat number."
        else:
            sign_in(f"{tower}-{flat}")
        st.rerun()
else:
    text = st.chat_input("Ask about the society, raise a complaint or book an amenity...",
                         disabled=st.session_state.pending is not None)
    if text:
        ask(text)
        st.rerun()
