# Tests for the model routing rules. No LLM needed.
from agent.router import choose_model


def test_greeting_goes_to_small_model():
    assert choose_model("hi there")[0] == "small"


def test_complaint_goes_to_large_model():
    assert choose_model("I want to complain about the lift")[0] == "large"


def test_booking_goes_to_large_model():
    assert choose_model("Book the clubhouse hall for Saturday")[0] == "large"


def test_long_message_goes_to_large_model():
    assert choose_model("word " * 60)[0] == "large"


def test_rental_question_goes_to_large_model():
    assert choose_model("Any 2BHK for rent?")[0] == "large"
