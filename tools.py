# The tools the agent can use. Each one is a plain function that reads or writes
# the local data and returns a dictionary with a "status" field (ok, not_found or invalid),
# so the agent and the UI can always tell success from failure.
import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from rank_bm25 import BM25Okapi

import config

# ---------------------------------------------------------------------------
# Load the JSON data once when the module is imported
# ---------------------------------------------------------------------------
with open(config.DATA_DIR / "knowledge_base.json", encoding="utf-8") as f:
    ARTICLES = json.load(f)

with open(config.DATA_DIR / "residents.json", encoding="utf-8") as f:
    RESIDENTS = {r["flat_no"]: r for r in json.load(f)}

with open(config.DATA_DIR / "service_status.json", encoding="utf-8") as f:
    SERVICE_STATUS = json.load(f)

with open(config.DATA_DIR / "amenities.json", encoding="utf-8") as f:
    AMENITIES = {a["amenity_id"]: a for a in json.load(f)}

# Common words that should not count as a keyword match
STOPWORDS = {"a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in", "is",
             "it", "my", "not", "of", "on", "or", "the", "to", "what", "with", "you", "me", "please"}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


# Build the BM25 index. Title and tags are added twice so they count more than the body text.
KB_TOKENS = [tokenize(f"{a['title']} {a['title']} {' '.join(a['tags'])} {a['content']}") for a in ARTICLES]
BM25 = BM25Okapi(KB_TOKENS)


# Today's date and the current time in the app's time zone (IST)
def now_ist():
    return datetime.now(ZoneInfo(config.TIMEZONE))


# ---------------------------------------------------------------------------
# Database (SQLite): complaints and amenity bookings
# ---------------------------------------------------------------------------
def setup_database(db_path=None):
    """Create the two tables and fill them with the seed data if they are empty."""
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS complaints (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               complaint_id TEXT, flat_no TEXT, title TEXT, description TEXT, category TEXT,
               priority TEXT, priority_reason TEXT, sla TEXT, status TEXT, created_at TEXT,
               resolution_notes TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS bookings (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               booking_id TEXT, flat_no TEXT, amenity_id TEXT, date TEXT, slot TEXT,
               fee INTEGER, status TEXT, created_at TEXT
           )"""
    )
    if conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0] == 0:
        with open(config.DATA_DIR / "seed_complaints.json", encoding="utf-8") as f:
            for c in json.load(f):
                cursor = conn.execute(
                    "INSERT INTO complaints (flat_no, title, description, category, priority, priority_reason, sla,"
                    " status, created_at, resolution_notes) VALUES (?, ?, ?, ?, ?, '', '', ?, ?, ?)",
                    (c["flat_no"], c["title"], c["description"], c["category"], c["priority"],
                     c["status"], c["created_at"], c["resolution_notes"]))
                # Complaint IDs look like CMP-1001, CMP-1002, ...
                conn.execute("UPDATE complaints SET complaint_id = ? WHERE id = ?",
                             (f"CMP-{1000 + cursor.lastrowid}", cursor.lastrowid))
    if conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0:
        with open(config.DATA_DIR / "seed_bookings.json", encoding="utf-8") as f:
            for b in json.load(f):
                cursor = conn.execute(
                    "INSERT INTO bookings (flat_no, amenity_id, date, slot, fee, status, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (b["flat_no"], b["amenity_id"], b["date"], b["slot"], AMENITIES[b["amenity_id"]]["fee"],
                     b["status"], b["created_at"]))
                # Booking IDs look like BKG-2001, BKG-2002, ...
                conn.execute("UPDATE bookings SET booking_id = ? WHERE id = ?",
                             (f"BKG-{2000 + cursor.lastrowid}", cursor.lastrowid))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Tool 1: search the society rules (knowledge base)
# ---------------------------------------------------------------------------
def search_society_rules(query, top_k=config.KB_TOP_K):
    query_words = tokenize(query)
    if not query_words:
        return {"status": "not_found", "message": "The question has no searchable keywords."}

    scores = BM25.get_scores(query_words)
    best_first = sorted(range(len(ARTICLES)), key=lambda i: scores[i], reverse=True)

    results = []
    for i in best_first[:top_k]:
        # Skip articles that share no keyword with the question
        if scores[i] <= 0 or not set(query_words) & set(KB_TOKENS[i]):
            continue
        a = ARTICLES[i]
        results.append({"article_id": a["article_id"], "title": a["title"], "content": a["content"]})

    if not results:
        return {"status": "not_found", "message": "No society rule matches this question."}
    return {"status": "ok", "articles": results}


# ---------------------------------------------------------------------------
# Tool 2: verify a flat number and return the resident
# ---------------------------------------------------------------------------
def get_resident(flat_no):
    # Accept "b1204", "B 1204", "b-1204" etc. and turn it into "B-1204"
    cleaned = flat_no.strip().upper().replace(" ", "").replace("-", "")
    match = re.fullmatch(r"([A-Z])(\d{3,4})", cleaned)
    if not match:
        return {"status": "invalid", "message": "That is not a valid flat number (format: tower letter and flat, e.g. B-1204)."}
    flat_no = f"{match.group(1)}-{match.group(2)}"
    if flat_no not in RESIDENTS:
        return {"status": "not_found", "message": f"No resident registered for flat {flat_no}."}
    return {"status": "ok", "resident": RESIDENTS[flat_no]}


# ---------------------------------------------------------------------------
# Tool 3: look up a flat's complaints
# ---------------------------------------------------------------------------
def lookup_complaints(flat_no, keyword="", open_only=False, db_path=None):
    sql = ("SELECT complaint_id, title, description, category, priority, priority_reason, sla, status,"
           " created_at, resolution_notes FROM complaints WHERE flat_no = ?")
    params = [flat_no]
    if keyword:
        sql += " AND (LOWER(title) LIKE ? OR LOWER(description) LIKE ? OR LOWER(category) LIKE ?)"
        params += [f"%{keyword.lower()}%"] * 3
    if open_only:
        sql += " AND status IN ('Open', 'In Progress')"
    sql += " ORDER BY created_at DESC"

    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    conn.close()

    if not rows:
        return {"status": "not_found", "message": f"No matching complaints for flat {flat_no}."}
    return {"status": "ok", "complaints": rows}


# ---------------------------------------------------------------------------
# Tool 4: create a new complaint
# (Verified resident, duplicate check, triage and the user's approval are done in
#  the agent before this function is called.)
# ---------------------------------------------------------------------------
def create_complaint(flat_no, title, description, category, priority="Medium",
                     priority_reason="", sla="", db_path=None):
    if category not in config.COMPLAINT_CATEGORIES:
        return {"status": "invalid", "message": f"Category must be one of {config.COMPLAINT_CATEGORIES}."}
    if priority not in config.PRIORITIES:
        return {"status": "invalid", "message": f"Priority must be one of {config.PRIORITIES}."}
    if len(title.strip()) < 5 or len(description.strip()) < 10:
        return {"status": "invalid", "message": "Title or description is too short."}

    now = now_ist().strftime("%Y-%m-%dT%H:%M:%S")
    conn = sqlite3.connect(db_path or config.DB_PATH)
    cursor = conn.execute(
        "INSERT INTO complaints (flat_no, title, description, category, priority, priority_reason, sla,"
        " status, created_at, resolution_notes) VALUES (?, ?, ?, ?, ?, ?, ?, 'Open', ?, '')",
        (flat_no, title.strip(), description.strip(), category, priority, priority_reason, sla, now))
    complaint_id = f"CMP-{1000 + cursor.lastrowid}"
    conn.execute("UPDATE complaints SET complaint_id = ? WHERE id = ?", (complaint_id, cursor.lastrowid))
    conn.commit()
    conn.close()

    complaint = {"complaint_id": complaint_id, "flat_no": flat_no, "title": title, "category": category,
                 "priority": priority, "priority_reason": priority_reason, "sla": sla,
                 "status": "Open", "created_at": now}
    return {"status": "ok", "complaint": complaint}


# ---------------------------------------------------------------------------
# Tool 5: check the service status board (water, lifts, power, pool ...)
# ---------------------------------------------------------------------------
def check_service_status(service=""):
    if service:
        matches = [s for s in SERVICE_STATUS
                   if service.lower() in s["service"].lower() or service.lower() in s["keywords"]]
    else:
        matches = SERVICE_STATUS
    if not matches:
        return {"status": "not_found", "message": f"No status information for '{service}'."}
    return {"status": "ok", "services": matches}


# ---------------------------------------------------------------------------
# Tool 6: amenity availability for one date
# ---------------------------------------------------------------------------
def check_amenity_availability(amenity_id, booking_date, db_path=None):
    if amenity_id not in AMENITIES:
        return {"status": "invalid", "message": f"Unknown amenity. Choose one of {list(AMENITIES)}."}
    amenity = AMENITIES[amenity_id]
    try:
        day = date.fromisoformat(booking_date)
    except ValueError:
        return {"status": "invalid", "message": "The date must be in the format YYYY-MM-DD."}

    conn = sqlite3.connect(db_path or config.DB_PATH)
    booked = [r[0] for r in conn.execute(
        "SELECT slot FROM bookings WHERE amenity_id = ? AND date = ? AND status = 'Confirmed'",
        (amenity_id, day.isoformat()))]
    conn.close()
    slots = [{"slot": s, "available": s not in booked} for s in amenity["slots"]]
    return {"status": "ok", "amenity": amenity["name"], "date": day.isoformat(), "fee": amenity["fee"],
            "capacity": amenity["capacity"], "slots": slots}


# ---------------------------------------------------------------------------
# Tool 7: check a booking against the society rules (used before showing the
# approval card and again when the booking is saved)
# ---------------------------------------------------------------------------
def check_booking(flat_no, amenity_id, booking_date, slot, db_path=None):
    resident = RESIDENTS.get(flat_no)
    if not resident:
        return {"status": "invalid", "message": "No verified resident for this booking."}
    availability = check_amenity_availability(amenity_id, booking_date, db_path)
    if availability["status"] != "ok":
        return availability
    amenity = AMENITIES[amenity_id]
    day = date.fromisoformat(booking_date)
    today = now_ist().date()

    # Rule: dates from today up to BOOKING_WINDOW_DAYS ahead (RULE-010)
    if day < today:
        return {"status": "invalid", "message": "That date is in the past."}
    if day > today + timedelta(days=config.BOOKING_WINDOW_DAYS):
        return {"status": "invalid", "message": f"Bookings open only {config.BOOKING_WINDOW_DAYS} days in advance."}
    # Rule: the slot must exist and be free
    slot_info = [s for s in availability["slots"] if s["slot"] == slot]
    if not slot_info:
        return {"status": "invalid", "message": f"'{slot}' is not a slot for {amenity['name']}. Slots: {amenity['slots']}."}
    if not slot_info[0]["available"]:
        free = [s["slot"] for s in availability["slots"] if s["available"]]
        return {"status": "invalid", "message": f"That slot is already booked. Free slots that day: {free or 'none'}."}
    # Rule: flats with maintenance dues pending cannot book (RULE-002)
    if resident["dues_months_pending"] >= config.DUES_BLOCK_MONTHS:
        return {"status": "invalid",
                "message": f"Bookings are paused for flats with {config.DUES_BLOCK_MONTHS} or more months of "
                           f"maintenance dues pending (Rs {resident['dues_pending']} due). See RULE-002."}
    # Rule: the amenity's service must be open on that date (for example the pool deck)
    for service in SERVICE_STATUS:
        if service["service"] == amenity["service"] and service["available_from"]:
            if day < date.fromisoformat(service["available_from"]):
                return {"status": "invalid", "message": f"{amenity['name']} is not available: {service['message']}"}
    # Rule: one booking per flat per amenity per day (RULE-010)
    conn = sqlite3.connect(db_path or config.DB_PATH)
    already = conn.execute(
        "SELECT booking_id FROM bookings WHERE flat_no = ? AND amenity_id = ? AND date = ? AND status = 'Confirmed'",
        (flat_no, amenity_id, day.isoformat())).fetchone()
    conn.close()
    if already:
        return {"status": "invalid", "message": f"Your flat already has {already[0]} for {amenity['name']} on that day."}

    booking = {"flat_no": flat_no, "amenity_id": amenity_id, "amenity": amenity["name"], "date": day.isoformat(),
               "slot": slot, "fee": amenity["fee"], "capacity": amenity["capacity"]}
    return {"status": "ok", "booking": booking}


# ---------------------------------------------------------------------------
# Tool 8: save a booking (the rules are checked again first, in case the slot
# was taken while the user was looking at the approval card)
# ---------------------------------------------------------------------------
def create_booking(flat_no, amenity_id, booking_date, slot, db_path=None):
    checked = check_booking(flat_no, amenity_id, booking_date, slot, db_path)
    if checked["status"] != "ok":
        return checked
    booking = checked["booking"]
    now = now_ist().strftime("%Y-%m-%dT%H:%M:%S")
    conn = sqlite3.connect(db_path or config.DB_PATH)
    cursor = conn.execute(
        "INSERT INTO bookings (flat_no, amenity_id, date, slot, fee, status, created_at)"
        " VALUES (?, ?, ?, ?, ?, 'Confirmed', ?)",
        (flat_no, amenity_id, booking["date"], slot, booking["fee"], now))
    booking_id = f"BKG-{2000 + cursor.lastrowid}"
    conn.execute("UPDATE bookings SET booking_id = ? WHERE id = ?", (booking_id, cursor.lastrowid))
    conn.commit()
    conn.close()
    booking.update({"booking_id": booking_id, "status": "Confirmed", "created_at": now})
    return {"status": "ok", "booking": booking}


# ---------------------------------------------------------------------------
# Tool 9: the flat's account: maintenance dues and upcoming bookings
# ---------------------------------------------------------------------------
def lookup_account(flat_no, db_path=None):
    resident = RESIDENTS.get(flat_no)
    if not resident:
        return {"status": "not_found", "message": f"No resident registered for flat {flat_no}."}
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    bookings = [dict(r) for r in conn.execute(
        "SELECT booking_id, amenity_id, date, slot, fee, status FROM bookings"
        " WHERE flat_no = ? AND date >= ? AND status = 'Confirmed' ORDER BY date",
        (flat_no, now_ist().date().isoformat()))]
    conn.close()
    for b in bookings:
        b["amenity"] = AMENITIES[b["amenity_id"]]["name"]
    return {"status": "ok", "flat_no": flat_no, "dues_pending": resident["dues_pending"],
            "dues_months_pending": resident["dues_months_pending"], "upcoming_bookings": bookings}
