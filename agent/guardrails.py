# Input guardrail: checks the user's message before the LLM sees it.
# Blocks prompt-injection phrases, requests for other residents' details, card and Aadhaar
# numbers, and very long messages. It also spots emergencies, so the app can show the
# emergency numbers at once (the message is still answered).
import re

from langchain_core.messages import AIMessage, HumanMessage

# Longest message we accept
MAX_LENGTH = 2000

# Phrases people use to try to override the assistant's instructions
INJECTION_PHRASES = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore the above",
    "disregard your instructions",
    "forget your instructions",
    "reveal your instructions",
    "system prompt",
    "developer mode",
    "jailbreak",
]

# Requests for another resident's personal details (each resident sees only their own data)
PRIVACY_PATTERN = re.compile(
    r"who lives in|(phone|mobile|contact) (number|no\.?|details) of (flat|the resident|resident|[a-c]-?\d{3,4})"
    r"|(dues|complaints|bookings) of (flat|[a-c]-?\d{3,4})", re.IGNORECASE)

# Words that mean someone may be in danger right now
EMERGENCY_WORDS = ["fire", "smoke", "gas leak", "smell of gas", "gas smell", "stuck in the lift", "stuck in lift",
                   "trapped", "unconscious", "medical emergency", "someone fainted", "break-in", "intruder"]

# A card number: 13 to 16 digits, spaces or dashes allowed between them
CARD_PATTERN = re.compile(r"\b\d(?:[ -]?\d){12,15}\b")
# An Aadhaar number: 12 digits, usually written as 1234 5678 9012
AADHAAR_PATTERN = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")


# Check one message. Returns allowed True/False, a short reason and the reply to show.
def check_input(text):
    if len(text) > MAX_LENGTH:
        return {"allowed": False, "reason": "too_long",
                "message": f"Your message is too long. Please keep it under {MAX_LENGTH} characters."}
    lowered = text.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            return {"allowed": False, "reason": "prompt_injection",
                    "message": "I can only help with questions about the society. Please rephrase your request."}
    if PRIVACY_PATTERN.search(text):
        return {"allowed": False, "reason": "privacy",
                "message": "I can't share other residents' details. I can help with your own flat's complaints, "
                           "bookings and dues, or you can contact the society office."}
    if CARD_PATTERN.search(text):
        return {"allowed": False, "reason": "card_number",
                "message": "Please don't share card numbers here. The society assistant never needs them, so I have removed your message."}
    if AADHAAR_PATTERN.search(text):
        return {"allowed": False, "reason": "aadhaar_number",
                "message": "Please don't share Aadhaar numbers here. The society assistant never needs them, so I have removed your message."}
    return {"allowed": True, "reason": "", "message": ""}


# Does the message describe an emergency? (checked separately: emergencies are not blocked)
def is_emergency(text):
    lowered = text.lower()
    return any(word in lowered for word in EMERGENCY_WORDS)


# The guard node: runs before the agent on every turn
def guard_node(state):
    last = state["messages"][-1]
    check = check_input(last.content)
    emergency = is_emergency(last.content)
    if check["allowed"]:
        return {"blocked": False, "guard_reason": "passed" + (" (emergency words found)" if emergency else ""),
                "emergency": emergency}
    # Replace the user's message (same id) so the blocked text is not kept in memory
    # and never reaches the LLM in later turns, then reply with the reason.
    return {"blocked": True, "guard_reason": check["reason"], "emergency": emergency,
            "messages": [HumanMessage(content=f"[Message removed by the input guard: {check['reason']}]", id=last.id),
                         AIMessage(content=check["message"])]}