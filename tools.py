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

with open(config.DATA_DIR / "towers.json", encoding="utf-8") as f:
    TOWERS = {t["tower"]: t for t in json.load(f)["towers"]}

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
# Database (SQLite): complaints, amenity bookings and rental listings
# ---------------------------------------------------------------------------
def setup_database(db_path=None):
    """Create the tables and fill them with the seed data if they are empty."""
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
    conn.execute(
        """CREATE TABLE IF NOT EXISTS rental_listings (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               listing_id TEXT, flat_no TEXT, rent_per_month INTEGER, security_deposit INTEGER,
               available_from TEXT, furnishing TEXT, tenant_preference TEXT, pets_allowed INTEGER,
               listed_on TEXT, status TEXT, listed_by TEXT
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
    if conn.execute("SELECT COUNT(*) FROM rental_listings").fetchone()[0] == 0:
        with open(config.DATA_DIR / "rental_listings.json", encoding="utf-8") as f:
            for r in json.load(f):
                pets = r.get("pets_allowed")
                cursor = conn.execute(
                    "INSERT INTO rental_listings (flat_no, rent_per_month, security_deposit, available_from, furnishing,"
                    " tenant_preference, pets_allowed, listed_on, status, listed_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '')",
                    (r["flat_no"], r["rent_per_month"], r.get("security_deposit"), r["available_from"], r["furnishing"],
                     r["tenant_preference"], None if pets is None else int(pets), r["listed_on"], r["status"]))
                # Listing IDs look like RNT-3001, RNT-3002, ...
                conn.execute("UPDATE rental_listings SET listing_id = ? WHERE id = ?",
                             (f"RNT-{3000 + cursor.lastrowid}", cursor.lastrowid))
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
# Read and check a flat number against data/towers.json
# Every floor in a tower has the same layout, so B-1204 = Tower B, floor 12, position 04.
# Used by sign-in, VerifyResident, flat details and rentals.
# ---------------------------------------------------------------------------
def parse_flat(flat_no):
    # Accept "b1204", "B 1204", "b-1204" or "A0105" and split it into tower, floor and position
    cleaned = flat_no.strip().upper().replace(" ", "").replace("-", "")
    match = re.fullmatch(r"([A-Z])(\d{3,4})", cleaned)
    if not match:
        return {"status": "invalid", "message": "Flat numbers look like B-1204: tower letter, floor, then flat 01 to 06."}
    letter, digits = match.group(1), match.group(2)
    if letter not in TOWERS:
        return {"status": "invalid", "message": f"There is no Tower {letter}. Towers are {', '.join(TOWERS)}."}
    tower = TOWERS[letter]
    floor = int(digits[:-2])
    position = digits[-2:]
    if floor < 1 or floor > tower["floors"]:
        return {"status": "invalid", "message": f"Tower {letter} has floors 1 to {tower['floors']}."}
    if position not in tower["layout"]:
        return {"status": "invalid", "message": f"Tower {letter} has flats 01 to {tower['flats_per_floor']:02d} on each floor."}
    return {"status": "ok", "flat_no": f"{letter}-{floor}{position}", "tower": letter, "floor": floor, "position": position}


# ---------------------------------------------------------------------------
# Tool 2: verify a flat number and return the resident
# ---------------------------------------------------------------------------
def get_resident(flat_no):
    flat = parse_flat(flat_no)
    if flat["status"] != "ok":
        return flat
    if flat["flat_no"] not in RESIDENTS:
        return {"status": "not_found", "message": f"No resident registered for flat {flat['flat_no']}."}
    return {"status": "ok", "resident": RESIDENTS[flat["flat_no"]]}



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


# ---------------------------------------------------------------------------
# Tool 10: the layout of any flat (type, areas, facing, view ...) and whether it is
# listed for rent. A rental listing is public (it is on the notice board), but who
# lives in a flat is never shared.
# ---------------------------------------------------------------------------
def get_flat_details(flat_no, db_path=None):
    flat = parse_flat(flat_no)
    if flat["status"] != "ok":
        return flat
    details = {"flat_no": flat["flat_no"], "tower": flat["tower"], "floor": flat["floor"]}
    details.update(TOWERS[flat["tower"]]["layout"][flat["position"]])

    conn = sqlite3.connect(db_path or config.DB_PATH)
    listing = conn.execute(
        "SELECT listing_id, rent_per_month, available_from FROM rental_listings WHERE flat_no = ? AND status = 'Available'",
        (flat["flat_no"],)).fetchone()
    conn.close()
    if listing:
        details["for_rent"] = {"listing_id": listing[0], "rent_per_month": listing[1], "available_from": listing[2]}
    else:
        details["for_rent"] = None
    return {"status": "ok", "flat": details}


# ---------------------------------------------------------------------------
# Tool 11: flats available for rent (the society's rental notice board).
# Filter by flat type ("any" or one type) and optionally by tower. Each result is the
# listing joined with the flat's layout, so the UI can show cards and details directly.
# Deposit and pets are optional: None means the owner did not say.
# ---------------------------------------------------------------------------
def search_rentals(flat_type="any", tower="", db_path=None):
    if flat_type != "any" and flat_type not in config.FLAT_TYPES:
        return {"status": "invalid", "message": f"Flat type must be 'any' or one of {config.FLAT_TYPES}."}

    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT listing_id, flat_no, rent_per_month, security_deposit, available_from, furnishing,"
        " tenant_preference, pets_allowed, listed_on FROM rental_listings WHERE status = 'Available'")]
    conn.close()

    results = []
    for listing in rows:
        flat = parse_flat(listing["flat_no"])
        layout = TOWERS[flat["tower"]]["layout"][flat["position"]]
        if flat_type != "any" and layout["type"] != flat_type:
            continue
        if tower and flat["tower"] != tower.strip().upper():
            continue
        listing.update(layout)
        listing["tower"] = flat["tower"]
        listing["floor"] = flat["floor"]
        if listing["pets_allowed"] is not None:
            listing["pets_allowed"] = bool(listing["pets_allowed"])
        results.append(listing)
    # Smallest flats first, then cheapest first
    results.sort(key=lambda l: (config.FLAT_TYPES.index(l["type"]), l["rent_per_month"]))

    if not results:
        label = "flat" if flat_type == "any" else flat_type
        where = f" in Tower {tower.strip().upper()}" if tower else ""
        return {"status": "not_found", "message": f"No {label}{where} is listed for rent right now."}
    return {"status": "ok", "count": len(results), "listings": results}


# ---------------------------------------------------------------------------
# Tool 12: check a new rental listing (before the approval card, and again when saving).
# Only society-side checks. The flat is always the signed-in owner's own flat.
# Only rent and available-from are required; the rest is optional (None = not specified).
# ---------------------------------------------------------------------------
def check_rental_listing(flat_no, rent_per_month, available_from, furnishing=None, tenant_preference=None,
                         security_deposit=None, pets_allowed=None, db_path=None):
    resident = RESIDENTS.get(flat_no)
    if not resident:
        return {"status": "invalid", "message": "No signed-in resident for this listing."}
    # Rule: only the owner can let out a flat (Bye-law Clause 3)
    if resident["resident_type"] != "Owner":
        return {"status": "invalid", "message": "Only the owner can list a flat for rent. Please ask your owner or contact the society office."}
    # Rule: basic checks on the values
    if rent_per_month <= 0:
        return {"status": "invalid", "message": "Rent must be more than Rs 0."}
    if security_deposit is not None and security_deposit < 0:
        return {"status": "invalid", "message": "The deposit cannot be negative."}
    try:
        day = date.fromisoformat(available_from)
    except ValueError:
        return {"status": "invalid", "message": "The available-from date must be in the format YYYY-MM-DD."}
    if furnishing is not None and furnishing not in config.FURNISHING_OPTIONS:
        return {"status": "invalid", "message": f"Furnishing must be one of {config.FURNISHING_OPTIONS}."}
    if tenant_preference is not None and tenant_preference not in config.TENANT_PREFERENCES:
        return {"status": "invalid", "message": f"Tenant preference must be one of {config.TENANT_PREFERENCES}."}
    # Rule: one active listing per flat
    conn = sqlite3.connect(db_path or config.DB_PATH)
    already = conn.execute("SELECT listing_id FROM rental_listings WHERE flat_no = ? AND status = 'Available'",
                           (flat_no,)).fetchone()
    conn.close()
    if already:
        return {"status": "invalid", "message": f"Flat {flat_no} is already listed for rent ({already[0]})."}

    flat = parse_flat(flat_no)
    listing = {"flat_no": flat_no, "rent_per_month": rent_per_month, "security_deposit": security_deposit,
               "available_from": day.isoformat(), "furnishing": furnishing, "tenant_preference": tenant_preference,
               "pets_allowed": pets_allowed, "tower": flat["tower"], "floor": flat["floor"]}
    listing.update(TOWERS[flat["tower"]]["layout"][flat["position"]])
    return {"status": "ok", "listing": listing}


# ---------------------------------------------------------------------------
# Tool 13: save a new rental listing (the checks run again first)
# ---------------------------------------------------------------------------
def create_rental_listing(flat_no, rent_per_month, available_from, furnishing=None, tenant_preference=None,
                          security_deposit=None, pets_allowed=None, db_path=None):
    checked = check_rental_listing(flat_no, rent_per_month, available_from, furnishing, tenant_preference,
                                   security_deposit, pets_allowed, db_path)
    if checked["status"] != "ok":
        return checked
    listing = checked["listing"]
    today = now_ist().date().isoformat()
    # SQLite has no True/False: pets are stored as 1, 0 or empty (not specified)
    pets_value = None if pets_allowed is None else int(bool(pets_allowed))
    conn = sqlite3.connect(db_path or config.DB_PATH)
    cursor = conn.execute(
        "INSERT INTO rental_listings (flat_no, rent_per_month, security_deposit, available_from, furnishing,"
        " tenant_preference, pets_allowed, listed_on, status, listed_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Available', ?)",
        (flat_no, rent_per_month, security_deposit, listing["available_from"], furnishing, tenant_preference,
         pets_value, today, flat_no))
    listing_id = f"RNT-{3000 + cursor.lastrowid}"
    conn.execute("UPDATE rental_listings SET listing_id = ? WHERE id = ?", (listing_id, cursor.lastrowid))
    conn.commit()
    conn.close()
    listing.update({"listing_id": listing_id, "listed_on": today, "status": "Available"})
    return {"status": "ok", "listing": listing}
