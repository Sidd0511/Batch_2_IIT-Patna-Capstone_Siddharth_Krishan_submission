# Tests for the tools. Each test uses a fresh database in a temp folder.
# Booking tests use dates relative to today (IST), so they keep working on any day.
from datetime import timedelta

import pytest

import tools


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "society.db"
    tools.setup_database(path)
    return path


def days_from_today(days):
    return (tools.now_ist().date() + timedelta(days=days)).isoformat()


def test_rules_search_finds_renovation_rule():
    result = tools.search_society_rules("renovation work timings")
    assert result["articles"][0]["article_id"] == "RULE-004"


def test_rules_search_not_found_for_unrelated_question():
    assert tools.search_society_rules("best biryani recipe")["status"] == "not_found"


def test_get_resident_accepts_different_formats():
    assert tools.get_resident("b 1204")["resident"]["name"] == "Neha Gupta"
    assert tools.get_resident("b1204")["resident"]["flat_no"] == "B-1204"


def test_get_resident_rejects_bad_and_unknown_flats():
    assert tools.get_resident("hello")["status"] == "invalid"
    assert tools.get_resident("B-1501")["status"] == "not_found"          # real flat, no resident registered


def test_lookup_complaints_only_returns_that_flats_complaints(db):
    result = tools.lookup_complaints("B-1204", db_path=db)
    assert {c["complaint_id"] for c in result["complaints"]} == {"CMP-1001", "CMP-1002", "CMP-1003"}


def test_lookup_complaints_open_only(db):
    result = tools.lookup_complaints("B-1204", open_only=True, db_path=db)
    assert all(c["status"] in ("Open", "In Progress") for c in result["complaints"])


def test_create_complaint_saves_with_ist_time(db):
    result = tools.create_complaint("A-101", "Gym AC not working", "The gym air conditioner is not cooling",
                                    "Other", db_path=db)
    assert result["status"] == "ok"
    assert result["complaint"]["created_at"].startswith(tools.now_ist().date().isoformat())
    found = tools.lookup_complaints("A-101", keyword="gym", db_path=db)
    assert found["complaints"][0]["complaint_id"] == result["complaint"]["complaint_id"]


def test_create_complaint_rejects_invalid_category(db):
    assert tools.create_complaint("A-101", "Something broke", "It does not work at all", "Kitchen",
                                  db_path=db)["status"] == "invalid"


def test_service_status_by_word_and_all():
    water = tools.check_service_status("water")["services"]
    assert any(s["status"] == "Scheduled cut" for s in water)
    assert len(tools.check_service_status()["services"]) == len(tools.SERVICE_STATUS)


def test_availability_shows_booked_slots(db):
    tools.create_booking("A-101", "clubhouse_hall", days_from_today(5), "10:00-14:00", db_path=db)
    slots = tools.check_amenity_availability("clubhouse_hall", days_from_today(5), db_path=db)["slots"]
    assert slots[0] == {"slot": "10:00-14:00", "available": False}
    assert slots[1]["available"] is True


def test_booking_rules(db):
    assert "past" in tools.check_booking("A-101", "guest_room", days_from_today(-1), "14:00 to 11:00 next day", db)["message"]
    assert "30 days" in tools.check_booking("A-101", "guest_room", days_from_today(40), "14:00 to 11:00 next day", db)["message"]
    assert "not a slot" in tools.check_booking("A-101", "clubhouse_hall", days_from_today(3), "09:00-10:00", db)["message"]
    # B-901 has 2 months of dues pending (RULE-002)
    assert "dues" in tools.check_booking("B-901", "clubhouse_hall", days_from_today(3), "10:00-14:00", db)["message"]


def test_pool_deck_closed_until_maintenance_ends(db, monkeypatch):
    # Pretend the pool reopens in 10 days, so the test does not depend on today's date
    pool = [s for s in tools.SERVICE_STATUS if s["service"] == "Swimming pool"][0]
    monkeypatch.setitem(pool, "available_from", days_from_today(10))
    assert "not available" in tools.check_booking("A-101", "pool_deck", days_from_today(3), "18:00-22:00", db)["message"]
    assert tools.check_booking("A-101", "pool_deck", days_from_today(12), "18:00-22:00", db)["status"] == "ok"


def test_booking_saved_then_slot_and_same_day_blocked(db):
    day = days_from_today(4)
    result = tools.create_booking("A-101", "clubhouse_hall", day, "15:00-19:00", db_path=db)
    assert result["status"] == "ok" and result["booking"]["booking_id"].startswith("BKG-")
    assert "already booked" in tools.check_booking("A-302", "clubhouse_hall", day, "15:00-19:00", db)["message"]
    assert "already has" in tools.check_booking("A-101", "clubhouse_hall", day, "10:00-14:00", db)["message"]


def test_lookup_account_shows_dues_and_upcoming_bookings(db):
    tools.create_booking("A-101", "badminton_court", days_from_today(2), "06:00-07:00", db_path=db)
    account = tools.lookup_account("A-101", db_path=db)
    assert account["dues_pending"] == 0
    assert any(b["amenity"] == "Badminton Court" for b in account["upcoming_bookings"])
    assert tools.lookup_account("B-901", db_path=db)["dues_months_pending"] == 2


# ---------------------------------------------------------------------------
# Flats (data/towers.json) and the rental notice board
# ---------------------------------------------------------------------------
def test_parse_flat_reads_and_checks_flat_numbers():
    assert tools.parse_flat("b 1204")["flat_no"] == "B-1204"
    assert tools.parse_flat("A0105")["flat_no"] == "A-105"
    assert "Flat numbers look like" in tools.parse_flat("B122405")["message"]
    assert tools.parse_flat("B-1999")["message"] == "Tower B has floors 1 to 18."
    assert tools.parse_flat("B-1207")["message"] == "Tower B has flats 01 to 06 on each floor."
    assert "There is no Tower D" in tools.parse_flat("D-101")["message"]


def test_towers_add_up_to_312_flats():
    assert sum(t["floors"] * t["flats_per_floor"] for t in tools.TOWERS.values()) == 312


def test_flat_details_include_layout_and_rent_status(db):
    flat = tools.get_flat_details("B-1502", db_path=db)["flat"]
    assert flat["type"] == "2BHK" and flat["carpet_area_sqft"] == 720 and flat["corner"] is True
    assert flat["for_rent"]["rent_per_month"] == 26000
    assert tools.get_flat_details("B-1204", db_path=db)["flat"]["for_rent"] is None
    assert "name" not in flat                                              # never who lives there


def test_search_rentals_by_type_and_tower(db):
    two_bhk = tools.search_rentals("2BHK", db_path=db)["listings"]
    assert [l["flat_no"] for l in two_bhk] == ["B-703", "B-1101", "B-1606", "B-1502"]      # cheapest first
    everything = tools.search_rentals("any", db_path=db)
    assert everything["count"] == 11 and "B-305" not in [l["flat_no"] for l in everything["listings"]]  # let out is hidden
    assert all(l["tower"] == "A" for l in tools.search_rentals("any", tower="a", db_path=db)["listings"])
    assert tools.search_rentals("4BHK", tower="A", db_path=db)["status"] == "not_found"
    assert tools.search_rentals("5BHK", db_path=db)["status"] == "invalid"


def test_only_owner_can_list_and_only_once(db):
    assert "Only the owner" in tools.check_rental_listing("C-402", 30000, "2027-01-10", "Furnished", "Family", db_path=db)["message"]
    result = tools.create_rental_listing("B-1204", 22000, "2027-01-10", "Semi-furnished", "Family", db_path=db)
    assert result["status"] == "ok" and result["listing"]["listing_id"].startswith("RNT-")
    assert result["listing"]["security_deposit"] is None and result["listing"]["pets_allowed"] is None   # optional
    assert "already listed" in tools.check_rental_listing("B-1204", 22000, "2027-01-10", "Furnished", "Family", db_path=db)["message"]
    assert "B-1204" in [l["flat_no"] for l in tools.search_rentals("2BHK", db_path=db)["listings"]]


def test_listing_basic_checks(db):
    assert "Rent must be" in tools.check_rental_listing("A-101", 0, "2027-01-10", "Furnished", "Any", db_path=db)["message"]
    assert "negative" in tools.check_rental_listing("A-101", 15000, "2027-01-10", "Furnished", "Any", -1, db_path=db)["message"]
    assert "Furnishing" in tools.check_rental_listing("A-101", 15000, "2027-01-10", "Fully", "Any", db_path=db)["message"]


def test_listing_needs_only_rent_and_date(db):
    result = tools.create_rental_listing("A-101", 15000, "2027-01-10", db_path=db)
    assert result["status"] == "ok"
    assert result["listing"]["furnishing"] is None and result["listing"]["tenant_preference"] is None
