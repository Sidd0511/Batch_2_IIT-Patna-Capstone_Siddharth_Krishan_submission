# Auto-triage: decides a new complaint's final priority and its SLA.
# The LLM suggests a priority. These rules look at the resident's own words and can
# raise the priority (for example "leaking" -> High) but never lower it.

# Priorities from lowest to highest, so we can compare them
PRIORITY_ORDER = ["Low", "Medium", "High"]

# Words that mean damage, danger or no basic service -> High (see RULE-014)
HIGH_WORDS = ["leak", "flooding", "overflow", "sparking", "short circuit", "burning smell", "fire",
              "gas smell", "smell of gas", "stuck", "no water", "no electricity", "power cut", "theft",
              "break-in", "stranger", "unknown person", "lock jammed", "door jammed"]

# Words that mean something is broken but not dangerous -> at least Medium
MEDIUM_WORDS = ["not working", "broken", "blocked", "clogged", "dripping", "seepage", "noise", "loud",
                "dirty", "smell", "flickering"]

# How quickly the facility manager promises to respond for each priority (RULE-014)
SLA = {"High": "4 hours", "Medium": "1 working day", "Low": "3 working days"}


def triage(title, description, suggested_priority):
    text = f"{title} {description}".lower()
    priority = suggested_priority if suggested_priority in PRIORITY_ORDER else "Medium"
    reason = f"{priority} as suggested by the assistant."

    # Raise to High if a High word appears
    for word in HIGH_WORDS:
        if word in text:
            if priority != "High":
                reason = f"Raised from {priority} to High because the resident said '{word}'."
                priority = "High"
            break

    # Raise Low to Medium if a Medium word appears
    if priority == "Low":
        for word in MEDIUM_WORDS:
            if word in text:
                reason = f"Raised from Low to Medium because the resident said '{word}'."
                priority = "Medium"
                break

    return {"priority": priority, "priority_reason": reason, "sla": SLA[priority]}
