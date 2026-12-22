# Model routing: picks the small or the large model for each turn with simple rules.
# Easy messages (greetings, short questions) go to the small free model.
# Complaints, bookings, rentals and account questions, or long and detailed messages, go to the
# large model, because creating records must fill in structured fields correctly.

# Words that mean the resident wants to create or look up records
RECORD_WORDS = ["complain", "raise", "book", "reserve", "slot", "my complaints", "dues", "escalate",
                "rent", "let out", "list my flat"]

# Messages longer than this are treated as complex
LONG_MESSAGE = 200


def choose_model(text):
    lowered = text.lower()
    for word in RECORD_WORDS:
        if word in lowered:
            return "large", f"Large model: the message is about complaints, bookings or dues ('{word}')."
    if len(text) > LONG_MESSAGE:
        return "large", f"Large model: the message is long ({len(text)} characters)."
    if text.count("?") > 1:
        return "large", "Large model: the message asks more than one question."
    return "small", "Small model: short, simple question."


# The router node: runs after the guard, once per turn, and saves the choice in state
def router_node(state):
    choice, reason = choose_model(state["messages"][-1].content)
    return {"model_choice": choice, "route_reason": reason}
