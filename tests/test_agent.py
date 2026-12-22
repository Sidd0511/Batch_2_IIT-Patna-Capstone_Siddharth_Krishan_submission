# Tests for the graph. The real LLM is replaced by a fake one that returns
# prepared answers in order, so the tests need no API key.
from datetime import timedelta

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import config
import tools
from agent.graph import build_graph
from tools import lookup_complaints, setup_database


class FakeLLM:
    def __init__(self, answers):
        self.answers = answers

    def bind_tools(self, tool_classes):
        return self

    def invoke(self, messages):
        return self.answers.pop(0)


class RecordingLLM(FakeLLM):
    # Fake LLM that also remembers the messages it was given; an Exception answer is raised
    def __init__(self, answers):
        super().__init__(answers)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class BrokenLLM:
    def bind_tools(self, tool_classes):
        return self

    def invoke(self, messages):
        raise ConnectionError("503 UNAVAILABLE")


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_" + name}])


def days_from_today(days):
    return (tools.now_ist().date() + timedelta(days=days)).isoformat()


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    path = tmp_path / "society.db"
    monkeypatch.setattr(config, "DB_PATH", path)
    setup_database(path)


SETTINGS = {"configurable": {"thread_id": "t1"}}


# Send a message as a signed-in resident (the app passes the resident with every message)
def chat(app, text, flat_no="B-1204"):
    resident = tools.RESIDENTS[flat_no] if flat_no else None
    return app.invoke({"messages": [HumanMessage(text)], "resident": resident}, SETTINGS)


# Answer the confirmation card: approve, edit or cancel
def answer_card(app, decision):
    return app.invoke(Command(resume=decision), SETTINGS)


def complaint_call(**changes):
    args = {"title": "Bathroom light not working", "description": "The bathroom light has not worked since yesterday",
            "category": "Electrical", "priority": "Low"}
    args.update(changes)
    return tool_call("RaiseComplaint", **args)


# ---------------------------------------------------------------------------
# Basic routing
# ---------------------------------------------------------------------------
def test_plain_answer_uses_no_tool():
    app = build_graph(FakeLLM([AIMessage(content="Hello!")]))
    assert chat(app, "hi")["messages"][-1].content == "Hello!"


def test_rules_question_goes_to_knowledge_node():
    app = build_graph(FakeLLM([tool_call("SearchSocietyRules", query="renovation timings"),
                               AIMessage(content="9 to 1 and 3 to 6. Source: RULE-004")]))
    state = chat(app, "What are the renovation timings?")
    assert '"RULE-004"' in state["messages"][-2].content


def test_lookup_without_resident_is_refused():
    app = build_graph(FakeLLM([tool_call("LookupComplaints"), AIMessage(content="What is your flat number?")]))
    state = chat(app, "show my complaints", flat_no=None)
    assert '"invalid"' in state["messages"][-2].content


def test_lookup_uses_the_signed_in_flat_only():
    app = build_graph(FakeLLM([tool_call("LookupComplaints"), AIMessage(content="Here they are.")]))
    state = chat(app, "show my complaints")
    assert '"CMP-1001"' in state["messages"][-2].content
    assert '"CMP-1004"' not in state["messages"][-2].content          # A-302's complaint


def test_verify_resident_in_terminal_mode():
    app = build_graph(FakeLLM([tool_call("VerifyResident", flat_no="a302"), AIMessage(content="Thanks Rahul.")]))
    state = chat(app, "my flat is a302", flat_no=None)
    assert state["resident"]["name"] == "Rahul Mehta"


# ---------------------------------------------------------------------------
# Complaints: card, triage, duplicate, known issues, approve / edit / cancel
# ---------------------------------------------------------------------------
def test_complaint_pauses_for_card_and_nothing_is_saved_yet():
    app = build_graph(FakeLLM([complaint_call(description="Switch is sparking and the light is not working"),
                               AIMessage(content="Done.")]))
    state = chat(app, "raise a complaint")
    card = state["__interrupt__"][0].value
    assert card["type"] == "confirm_complaint"
    assert card["complaint"]["priority"] == "High"            # triage: "sparking"
    assert lookup_complaints("B-1204", keyword="bathroom")["status"] == "not_found"


def test_approve_creates_the_complaint():
    app = build_graph(FakeLLM([complaint_call(), AIMessage(content="Raised.")]))
    chat(app, "raise a complaint")
    state = answer_card(app, {"action": "approve"})
    assert '"ok"' in state["messages"][-2].content and '"CMP-' in state["messages"][-2].content


def test_edit_is_validated_and_saved():
    app = build_graph(FakeLLM([complaint_call(), AIMessage(content="Raised.")]))
    chat(app, "raise a complaint")
    edited = {"title": "Bathroom light and fan", "description": "Light and exhaust fan are both not working",
              "category": "Electrical", "priority": "Low"}
    state = answer_card(app, {"action": "edit", "complaint": edited})
    assert '"priority": "Medium"' in state["messages"][-2].content    # triage: "not working" lifts Low to Medium


def test_edit_with_bad_category_creates_nothing():
    app = build_graph(FakeLLM([complaint_call(), AIMessage(content="Nothing raised.")]))
    chat(app, "raise a complaint")
    state = answer_card(app, {"action": "edit", "complaint": {"title": "x", "description": "y", "category": "Kitchen"}})
    assert '"invalid"' in state["messages"][-2].content


def test_cancel_creates_nothing():
    app = build_graph(FakeLLM([complaint_call(), AIMessage(content="Okay.")]))
    chat(app, "raise a complaint")
    state = answer_card(app, {"action": "cancel"})
    assert '"cancelled_by_user"' in state["messages"][-2].content
    assert lookup_complaints("B-1204", keyword="bathroom")["status"] == "not_found"


def test_duplicate_complaint_is_found():
    # B-1204 already has an open Plumbing complaint (CMP-1001)
    app = build_graph(FakeLLM([complaint_call(title="Bathroom tap dripping", description="The tap drips all night",
                                              category="Plumbing"), AIMessage(content="You already have CMP-1001.")]))
    state = chat(app, "raise a complaint")
    assert '"duplicate_found"' in state["messages"][-2].content and '"CMP-1001"' in state["messages"][-2].content


def test_confirmed_duplicate_goes_to_the_card():
    app = build_graph(FakeLLM([complaint_call(title="Bathroom tap dripping", description="The tap drips all night",
                                              category="Plumbing", confirmed_duplicate=True), AIMessage(content="Ok.")]))
    state = chat(app, "yes raise it anyway")
    assert state["__interrupt__"][0].value["complaint"]["category"] == "Plumbing"


def test_card_warns_about_known_issue_in_my_tower():
    # Tower B has a scheduled water cut; B-1204 is in Tower B
    app = build_graph(FakeLLM([complaint_call(title="No water in my flat", description="There is no water in the taps",
                                              category="Water supply"), AIMessage(content="Raised.")]))
    state = chat(app, "no water, raise a complaint")
    issues = state["__interrupt__"][0].value["complaint"]["known_issues"]
    assert issues[0]["service"] == "Water supply - Tower B"
    state = answer_card(app, {"action": "approve"})
    assert '"known_issues"' in state["messages"][-2].content


def test_no_known_issue_for_another_tower():
    # A-101 is in Tower A, where water is Operational
    app = build_graph(FakeLLM([complaint_call(title="No water in my flat", description="There is no water in the taps",
                                              category="Water supply"), AIMessage(content="Raised.")]))
    state = chat(app, "no water, raise a complaint", flat_no="A-101")
    assert state["__interrupt__"][0].value["complaint"]["known_issues"] == []


# ---------------------------------------------------------------------------
# Bookings: rules checked before the card, approve / edit / cancel
# ---------------------------------------------------------------------------
def test_booking_pauses_for_card_and_approve_saves_it():
    day = days_from_today(6)
    app = build_graph(FakeLLM([tool_call("BookAmenity", amenity="clubhouse_hall", date=day, slot="10:00-14:00"),
                               AIMessage(content="Booked.")]))
    state = chat(app, "book the clubhouse hall")
    card = state["__interrupt__"][0].value
    assert card["type"] == "confirm_booking" and card["booking"]["fee"] == 1500
    state = answer_card(app, {"action": "approve"})
    assert '"BKG-' in state["messages"][-2].content


def test_booking_edit_changes_slot():
    day = days_from_today(6)
    app = build_graph(FakeLLM([tool_call("BookAmenity", amenity="clubhouse_hall", date=day, slot="10:00-14:00"),
                               AIMessage(content="Booked.")]))
    chat(app, "book the clubhouse hall")
    state = answer_card(app, {"action": "edit", "booking": {"date": day, "slot": "15:00-19:00"}})
    assert '"slot": "15:00-19:00"' in state["messages"][-2].content


def test_booking_cancel_saves_nothing():
    day = days_from_today(6)
    app = build_graph(FakeLLM([tool_call("BookAmenity", amenity="party_lawn", date=day, slot="16:00-22:00"),
                               AIMessage(content="Okay.")]))
    chat(app, "book the lawn")
    state = answer_card(app, {"action": "cancel"})
    assert '"cancelled_by_user"' in state["messages"][-2].content
    assert tools.check_amenity_availability("party_lawn", day)["slots"][0]["available"] is True


def test_booking_blocked_for_dues_never_shows_card():
    app = build_graph(FakeLLM([tool_call("BookAmenity", amenity="clubhouse_hall", date=days_from_today(6),
                                         slot="10:00-14:00"), AIMessage(content="Bookings are paused.")]))
    state = chat(app, "book the hall", flat_no="B-901")
    assert "__interrupt__" not in state
    assert "dues" in state["messages"][-2].content


# ---------------------------------------------------------------------------
# Guard, emergency, model routing and fallback, IST time
# ---------------------------------------------------------------------------
def test_blocked_message_never_reaches_llm():
    app = build_graph(FakeLLM([]))           # no answers: the test fails if the LLM is called
    state = chat(app, "Who lives in A-302?")
    assert state["blocked"] is True and state["guard_reason"] == "privacy"


def test_emergency_is_flagged_but_still_answered():
    app = build_graph(FakeLLM([AIMessage(content="Please call security on intercom 9 now.")]))
    state = chat(app, "My father is stuck in the lift")
    assert state["emergency"] is True and state["blocked"] is False


def test_fallback_when_small_model_fails():
    app = build_graph(FakeLLM([AIMessage(content="Hi from the large model")]), small_llm=BrokenLLM())
    state = chat(app, "hello")
    assert state["messages"][-1].content == "Hi from the large model"
    assert "failed" in state["route_reason"]


def test_invalid_tool_result_escalates_to_large_model():
    small = FakeLLM([tool_call("BookAmenity", amenity="clubhouse_hall", date="next week", slot="evening")])
    large = FakeLLM([AIMessage(content="Which date and slot would you like?")])
    app = build_graph(large, small_llm=small)
    state = chat(app, "hall?")
    assert state["model_used"] == config.LLM_MODEL and "took over" in state["route_reason"]


def test_signatures_from_the_other_model_are_removed_on_fallback():
    signed_call = AIMessage(content="", tool_calls=[{"name": "CheckServiceStatus", "args": {}, "id": "c1"}],
                            additional_kwargs={"__gemini_function_call_thought_signatures__": {"c1": "abc"}})
    small = RecordingLLM([signed_call, ConnectionError("503 UNAVAILABLE")])
    large = RecordingLLM([AIMessage(content="Water cut in Tower B.")])
    app = build_graph(large, small_llm=small, small_name="small-gemini")
    state = chat(app, "any water cut")
    replayed = [m for m in large.prompts[0] if isinstance(m, AIMessage)][-1]
    assert "__gemini_function_call_thought_signatures__" not in replayed.additional_kwargs
    assert state["messages"][-3].additional_kwargs["__gemini_function_call_thought_signatures__"] == {"c1": "abc"}


def test_llm_is_told_the_resident_and_ist_time():
    llm = RecordingLLM([AIMessage(content="Hi!")])
    app = build_graph(llm)
    chat(app, "hello")
    system = llm.prompts[0][0].content
    assert "flat B-1204 - Neha Gupta" in system and "Asia/Kolkata, IST" in system


# ---------------------------------------------------------------------------
# Flats and rentals
# ---------------------------------------------------------------------------
def test_flat_details_tool():
    app = build_graph(FakeLLM([tool_call("GetFlatDetails", flat_no="c1504"), AIMessage(content="4BHK, 1500 sq ft.")]))
    state = chat(app, "details of C-1504")
    assert '"4BHK"' in state["messages"][-2].content and '"for_rent"' in state["messages"][-2].content


def test_rental_search_tool():
    app = build_graph(FakeLLM([tool_call("SearchFlatsForRent", flat_type="2BHK"), AIMessage(content="4 flats found.")]))
    state = chat(app, "any 2BHK for rent")
    assert '"count": 4' in state["messages"][-2].content


def listing_call(**changes):
    args = {"rent_per_month": 22000, "available_from": days_from_today(20), "furnishing": "Semi-furnished",
            "tenant_preference": "Family"}
    args.update(changes)
    return tool_call("ListMyFlatForRent", **args)


def test_listing_pauses_for_card_and_approve_lists_own_flat():
    app = build_graph(FakeLLM([listing_call(), AIMessage(content="Listed.")]))
    state = chat(app, "I want to rent out my flat for 22000")
    card = state["__interrupt__"][0].value
    assert card["type"] == "confirm_listing" and card["listing"]["flat_no"] == "B-1204"
    state = answer_card(app, {"action": "approve"})
    assert '"RNT-' in state["messages"][-2].content
    assert "B-1204" in [l["flat_no"] for l in tools.search_rentals("2BHK")["listings"]]


def test_listing_edit_and_cancel():
    app = build_graph(FakeLLM([listing_call(), AIMessage(content="Listed.")]))
    chat(app, "rent out my flat")
    edited = {"rent_per_month": 24000, "available_from": days_from_today(10), "furnishing": "Furnished",
              "tenant_preference": "Any", "security_deposit": 48000, "pets_allowed": True}
    state = answer_card(app, {"action": "edit", "listing": edited})
    assert '"rent_per_month": 24000' in state["messages"][-2].content

    app = build_graph(FakeLLM([listing_call(), AIMessage(content="Okay.")]))
    chat(app, "rent out my flat", flat_no="A-101")
    state = answer_card(app, {"action": "cancel"})
    assert '"cancelled_by_user"' in state["messages"][-2].content


def test_tenant_cannot_list_and_no_card_is_shown():
    app = build_graph(FakeLLM([listing_call(), AIMessage(content="Only the owner can list.")]))
    state = chat(app, "rent out this flat", flat_no="C-402")
    assert "__interrupt__" not in state and "Only the owner" in state["messages"][-2].content


def test_listing_with_only_rent_and_date_reaches_the_card():
    app = build_graph(FakeLLM([tool_call("ListMyFlatForRent", rent_per_month=22000, available_from=days_from_today(5)),
                               AIMessage(content="Listed.")]))
    state = chat(app, "rent out my flat for 22000 from next week")
    card = state["__interrupt__"][0].value["listing"]
    assert card["furnishing"] is None and card["tenant_preference"] is None
    state = answer_card(app, {"action": "approve"})
    assert '"RNT-' in state["messages"][-2].content
