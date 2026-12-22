# Tests for the Streamlit UI. The real models are replaced by fake ones, so no API key is needed.
from datetime import timedelta
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import agent.graph
import config
import tools

APP = str(Path(__file__).resolve().parent.parent / "app.py")


class FakeLLM:
    def __init__(self, answers):
        self.answers = answers

    def bind_tools(self, tool_classes):
        return self

    def invoke(self, messages):
        return self.answers.pop(0)


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_" + name}])


# Use a temp database and fake models; clear Streamlit's cached graph between tests
def start_app(monkeypatch, tmp_path, answers):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "society.db")
    fake = FakeLLM(answers)
    monkeypatch.setattr(agent.graph, "create_llm", lambda: fake)
    monkeypatch.setattr(agent.graph, "create_small_llm", lambda: fake)
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=30).run()


# Select the tower and flat number and press Start
def sign_in(app, flat_no="B-1204"):
    tower, number = flat_no.split("-")
    app.selectbox[0].select(tower).run()
    app.selectbox[1].select(number)
    return [b for b in app.button if b.label == "Start"][0].click().run()


def last_message(app):
    return app.chat_message[-1].markdown[0].value          # the answer itself, before the panel


def test_greeting_asks_for_tower_and_flat(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [])
    assert "select your tower and flat" in last_message(app)
    assert [s.label for s in app.selectbox] == ["Tower", "Flat number"]
    assert len(app.chat_input) == 0          # no chat box before sign-in


def test_flat_lists_follow_the_tower(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [])
    app.selectbox[0].select("A").run()
    assert app.selectbox[1].options[-1] == "1606"            # Tower A: 16 floors
    app.selectbox[0].select("B").run()
    assert app.selectbox[1].options[-1] == "1806"            # Tower B: 18 floors


def test_missing_and_unknown_flats_are_asked_again(monkeypatch, tmp_path):
    # The fake LLM has no answers, so these tests also prove the LLM is not called
    app = start_app(monkeypatch, tmp_path, [])
    [b for b in app.button if b.label == "Start"][0].click().run()
    assert "Please select your flat number" in app.error[0].value
    sign_in(app, "B-1501")
    assert "No resident registered for flat B-1501" in app.error[0].value
    assert app.session_state.resident is None


def test_good_flat_signs_in(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [])
    sign_in(app, "B-1204")
    assert "Neha Gupta" in last_message(app)
    assert app.session_state.resident["flat_no"] == "B-1204"
    assert len(app.selectbox) == 0           # the sign-in lists are gone
    assert len(app.chat_input) == 1


def test_flat_with_dues_is_told_bookings_are_paused(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [])
    sign_in(app, "B-901")
    assert "bookings are paused" in last_message(app)


def test_chat_shows_answer_and_tool_results(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [tool_call("CheckServiceStatus", service="water"),
                                            AIMessage(content="Tower B has a water cut until 14:00.")])
    sign_in(app)
    app.chat_input[0].set_value("is there a water cut").run()
    assert last_message(app) == "Tower B has a water cut until 14:00."
    panel = " ".join(m.value for m in app.expander[0].markdown)
    assert "CheckServiceStatus" in panel and "Scheduled cut" in panel


def test_example_question_button_asks_the_agent(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [AIMessage(content="Which flat type are you looking for?")])
    sign_in(app)
    [b for b in app.button if b.label == "Any flats available for rent?"][0].click().run()
    assert last_message(app) == "Which flat type are you looking for?"
    assert not [b for b in app.button if b.label == "Any flats available for rent?"]


def test_complaint_card_with_known_issue_and_approve(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [
        tool_call("RaiseComplaint", title="No water in my flat", description="There is no water in the taps",
                  category="Water supply", priority="Medium"),
        AIMessage(content="Your complaint has been raised."),
    ])
    sign_in(app)
    app.chat_input[0].set_value("No water, please raise a complaint").run()
    assert "Confirm new complaint" in app.subheader[0].value
    assert "Known issue: Water supply - Tower B" in app.warning[0].value
    assert app.chat_input[0].disabled
    [b for b in app.button if b.label == "Approve"][0].click().run()
    assert last_message(app) == "Your complaint has been raised."
    assert len(app.subheader) == 0


def test_booking_card_and_approve(monkeypatch, tmp_path):
    day = (tools.now_ist().date() + timedelta(days=6)).isoformat()
    app = start_app(monkeypatch, tmp_path, [
        tool_call("BookAmenity", amenity="guest_room", date=day, slot="14:00 to 11:00 next day"),
        AIMessage(content="Guest room booked."),
    ])
    sign_in(app)
    app.chat_input[0].set_value("Book the guest room").run()
    assert "Confirm booking: Guest Room" in app.subheader[0].value
    [b for b in app.button if b.label == "Approve"][0].click().run()
    assert last_message(app) == "Guest room booked."


def test_emergency_banner(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [AIMessage(content="Please call security on intercom 9 now.")])
    sign_in(app)
    app.chat_input[0].set_value("There is smoke in the corridor").run()
    assert "112" in app.error[0].value


def test_privacy_block_shows_guard_reply(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [])
    sign_in(app)
    app.chat_input[0].set_value("Who lives in A-302?").run()
    assert "can't share other residents' details" in last_message(app)


def test_rental_search_shows_cards_with_details_buttons(monkeypatch, tmp_path):
    app = start_app(monkeypatch, tmp_path, [tool_call("SearchFlatsForRent", flat_type="any"),
                                            AIMessage(content="I found 11 flats for rent.")])
    sign_in(app)
    app.chat_input[0].set_value("Any flats for rent? any type").run()
    assert last_message(app) == "I found 11 flats for rent."
    assert len([b for b in app.button if b.label == "View details"]) >= 11
    assert [t.label for t in app.tabs][:3] == ["All", "Studio", "1BHK"]


def test_listing_card_and_approve(monkeypatch, tmp_path):
    day = (tools.now_ist().date() + timedelta(days=20)).isoformat()
    app = start_app(monkeypatch, tmp_path, [
        tool_call("ListMyFlatForRent", rent_per_month=22000, available_from=day, furnishing="Semi-furnished",
                  tenant_preference="Family"),
        AIMessage(content="Your flat is listed."),
    ])
    sign_in(app)
    app.chat_input[0].set_value("Rent out my flat for 22000 from next month, semi-furnished, family").run()
    assert "Confirm rental listing: B-1204" in app.subheader[0].value
    [b for b in app.button if b.label == "Approve"][0].click().run()
    assert last_message(app) == "Your flat is listed."
