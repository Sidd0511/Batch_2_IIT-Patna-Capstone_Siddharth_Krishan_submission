# Tool nodes: one node per tool. Each node runs the tool for every call the LLM made
# to it and returns the results as ToolMessages, so the LLM can read them next.
# Each ToolMessage carries the tool name, so the UI can show which tools were used.
import json

from langchain_core.messages import ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from agent.schemas import BookAmenity, ListMyFlatForRent, RaiseComplaint
from agent.triage import triage
from tools import (check_amenity_availability, check_booking, check_rental_listing, check_service_status,
                   create_booking, create_complaint, create_rental_listing, get_flat_details, get_resident,
                   lookup_account, lookup_complaints, search_rentals, search_society_rules)

NO_RESIDENT = {"status": "invalid", "message": "No signed-in resident. Ask for the flat number first."}


def knowledge_node(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "SearchSocietyRules":
            result = search_society_rules(call["args"].get("query", ""))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def status_node(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "CheckServiceStatus":
            result = check_service_status(call["args"].get("service", ""))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def resident_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "VerifyResident":
            result = get_resident(call["args"].get("flat_no", ""))
            # Remember the verified resident for later turns
            if result["status"] == "ok":
                resident = result["resident"]
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results, "resident": resident}


def complaints_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "LookupComplaints":
            # The flat always comes from state, never from the LLM
            if not resident:
                result = NO_RESIDENT
            else:
                result = lookup_complaints(resident["flat_no"], call["args"].get("keyword", ""),
                                           call["args"].get("open_only", False))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def account_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "LookupMyAccount":
            result = lookup_account(resident["flat_no"]) if resident else NO_RESIDENT
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def availability_node(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "CheckAmenityAvailability":
            result = check_amenity_availability(call["args"].get("amenity", ""), call["args"].get("date", ""))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


# Raising a complaint, in five steps:
#   1. a signed-in resident is needed (taken from state, never from the LLM)
#   2. the LLM's arguments are checked with the RaiseComplaint class
#   3. duplicate check: an open complaint in the same category stops it, unless the resident already said yes
#   4. triage decides the final priority and SLA, and known issues on the service board for
#      the resident's tower are added as a warning (the resident may not need a complaint)
#   5. the graph pauses with interrupt() and the resident approves, edits or cancels.
#      Nothing is written to the database before this pause.
# Note: after the resident answers, LangGraph runs this node again from the top, and
# interrupt() then returns the answer instead of pausing. Steps 1-4 only read data,
# so running them twice is safe.
def raise_complaint_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] != "RaiseComplaint":
            continue

        # Step 1: signed-in resident
        if not resident:
            results.append(ToolMessage(content=json.dumps(NO_RESIDENT), tool_call_id=call["id"], name=call["name"]))
            continue

        # Step 2: check the arguments with the same class the LLM was given
        try:
            args = RaiseComplaint(**call["args"])
        except ValidationError:
            result = {"status": "invalid", "message": "Title, description or category is missing or wrong. Ask the resident."}
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
            continue

        # Step 3: duplicate check
        open_complaints = lookup_complaints(resident["flat_no"], open_only=True).get("complaints", [])
        same_category = [c for c in open_complaints if c["category"] == args.category]
        if same_category and not args.confirmed_duplicate:
            result = {"status": "duplicate_found",
                      "message": "An open complaint in this category already exists. Show it and ask if the resident still wants a new one.",
                      "existing_complaints": same_category}
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
            continue

        # Step 4: triage, and known issues: services in the resident's tower (or all towers)
        # that are not Operational and are mentioned in the complaint text
        checked = triage(args.title, args.description, args.priority)
        text = f"{args.title} {args.description}".lower()
        known_issues = []
        for service in check_service_status()["services"]:
            in_my_tower = service["towers"] == "All" or resident["tower"] in service["towers"].split(",")
            if service["status"] != "Operational" and in_my_tower and any(w in text for w in service["keywords"]):
                known_issues.append({"service": service["service"], "status": service["status"],
                                     "message": service["message"]})
        draft = {"title": args.title, "description": args.description, "category": args.category,
                 "priority": checked["priority"], "priority_reason": checked["priority_reason"],
                 "sla": checked["sla"], "known_issues": known_issues}

        # Step 5: pause and ask the resident. The UI shows the draft on a card and sends back
        # {"action": "approve"}, {"action": "edit", "complaint": {...}} or {"action": "cancel"}.
        decision = interrupt({"type": "confirm_complaint", "flat_no": resident["flat_no"], "complaint": draft})

        if decision.get("action") == "cancel":
            result = {"status": "cancelled_by_user", "message": "The resident cancelled. No complaint was created."}
        elif decision.get("action") == "edit":
            # Edited values are checked again, and triage runs again on the new text
            try:
                edited = RaiseComplaint(**decision.get("complaint", {}))
                checked = triage(edited.title, edited.description, edited.priority)
                result = create_complaint(resident["flat_no"], edited.title, edited.description, edited.category,
                                          checked["priority"], checked["priority_reason"], checked["sla"])
            except ValidationError:
                result = {"status": "invalid", "message": "The edited complaint had a missing or wrong field. Nothing was created."}
        else:
            result = create_complaint(resident["flat_no"], draft["title"], draft["description"], draft["category"],
                                      draft["priority"], draft["priority_reason"], draft["sla"])
        # Tell the LLM about the known issues too, so it can mention them in its answer
        if known_issues and result["status"] == "ok":
            result["known_issues"] = known_issues
        results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


# Booking an amenity, in four steps:
#   1. a signed-in resident is needed (from state)
#   2. the LLM's arguments are checked with the BookAmenity class
#   3. the society rules are checked (date window, free slot, dues, amenity open, one per day)
#   4. the graph pauses and the resident approves, changes the date or slot, or cancels.
#      create_booking checks the rules again before saving.
def book_amenity_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] != "BookAmenity":
            continue
        if not resident:
            results.append(ToolMessage(content=json.dumps(NO_RESIDENT), tool_call_id=call["id"], name=call["name"]))
            continue
        try:
            args = BookAmenity(**call["args"])
        except ValidationError:
            result = {"status": "invalid", "message": "Amenity, date or slot is missing or wrong. Ask the resident."}
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
            continue

        checked = check_booking(resident["flat_no"], args.amenity, args.date, args.slot)
        if checked["status"] != "ok":
            results.append(ToolMessage(content=json.dumps(checked), tool_call_id=call["id"], name=call["name"]))
            continue

        # Pause and ask the resident. The UI sends back {"action": "approve"},
        # {"action": "edit", "booking": {"date": ..., "slot": ...}} or {"action": "cancel"}.
        decision = interrupt({"type": "confirm_booking", "flat_no": resident["flat_no"], "booking": checked["booking"]})

        if decision.get("action") == "cancel":
            result = {"status": "cancelled_by_user", "message": "The resident cancelled. No booking was made."}
        elif decision.get("action") == "edit":
            edited = decision.get("booking", {})
            result = create_booking(resident["flat_no"], args.amenity, edited.get("date", ""), edited.get("slot", ""))
        else:
            result = create_booking(resident["flat_no"], args.amenity, args.date, args.slot)
        results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def flat_details_node(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "GetFlatDetails":
            result = get_flat_details(call["args"].get("flat_no", ""))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


def rentals_node(state):
    results = []
    for call in state["messages"][-1].tool_calls:
        if call["name"] == "SearchFlatsForRent":
            result = search_rentals(call["args"].get("flat_type", "any"), call["args"].get("tower", ""))
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


# Listing the owner's flat for rent, in four steps:
#   1. a signed-in resident is needed; the flat is always theirs (from state, never from the LLM)
#   2. the LLM's arguments are checked with the ListMyFlatForRent class
#   3. the society checks run: owner only, not already listed, rent above 0 (check_rental_listing)
#   4. the graph pauses and the owner approves, edits or cancels; create_rental_listing checks again
def list_flat_node(state):
    results = []
    resident = state.get("resident")
    for call in state["messages"][-1].tool_calls:
        if call["name"] != "ListMyFlatForRent":
            continue
        if not resident:
            results.append(ToolMessage(content=json.dumps(NO_RESIDENT), tool_call_id=call["id"], name=call["name"]))
            continue
        try:
            args = ListMyFlatForRent(**call["args"])
        except ValidationError:
            result = {"status": "invalid", "message": "Rent, available-from date, furnishing or tenant preference is missing or wrong. Ask the owner."}
            results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
            continue

        checked = check_rental_listing(resident["flat_no"], args.rent_per_month, args.available_from, args.furnishing,
                                       args.tenant_preference, args.security_deposit, args.pets_allowed)
        if checked["status"] != "ok":
            results.append(ToolMessage(content=json.dumps(checked), tool_call_id=call["id"], name=call["name"]))
            continue

        # Pause and ask the owner. The UI sends back {"action": "approve"},
        # {"action": "edit", "listing": {...}} or {"action": "cancel"}.
        decision = interrupt({"type": "confirm_listing", "flat_no": resident["flat_no"], "listing": checked["listing"]})

        if decision.get("action") == "cancel":
            result = {"status": "cancelled_by_user", "message": "The owner cancelled. The flat was not listed."}
        elif decision.get("action") == "edit":
            # Edited values are checked again with the same class
            try:
                edited = ListMyFlatForRent(**decision.get("listing", {}))
                result = create_rental_listing(resident["flat_no"], edited.rent_per_month, edited.available_from,
                                               edited.furnishing, edited.tenant_preference, edited.security_deposit,
                                               edited.pets_allowed)
            except ValidationError:
                result = {"status": "invalid", "message": "The edited listing had a missing or wrong field. Nothing was listed."}
        else:
            result = create_rental_listing(resident["flat_no"], args.rent_per_month, args.available_from, args.furnishing,
                                           args.tenant_preference, args.security_deposit, args.pets_allowed)
        results.append(ToolMessage(content=json.dumps(result), tool_call_id=call["id"], name=call["name"]))
    return {"messages": results}


# Which node runs which tool
TOOL_NODES = {
    "SearchSocietyRules": "knowledge_node",
    "CheckServiceStatus": "status_node",
    "VerifyResident": "resident_node",
    "LookupComplaints": "complaints_node",
    "RaiseComplaint": "raise_complaint_node",
    "CheckAmenityAvailability": "availability_node",
    "BookAmenity": "book_amenity_node",
    "LookupMyAccount": "account_node",
    "GetFlatDetails": "flat_details_node",
    "SearchFlatsForRent": "rentals_node",
    "ListMyFlatForRent": "list_flat_node",
}
