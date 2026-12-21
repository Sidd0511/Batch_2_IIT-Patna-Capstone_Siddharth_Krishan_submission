# Tool definitions shown to the LLM. The class name is the tool name, the docstring
# tells the LLM when to use it, and the fields are the arguments it must fill in.
# The same classes are used to check the arguments the LLM sends back.
from typing import Literal

from pydantic import BaseModel, Field

AMENITY_IDS = Literal["clubhouse_hall", "party_lawn", "guest_room", "badminton_court", "pool_deck"]


class SearchSocietyRules(BaseModel):
    """Search the society rules and FAQs (maintenance, water timings, parking, pets, renovation,
    moving, noise, garbage, amenities, visitors, emergencies)."""
    query: str = Field(description="The resident's question in a few words.")


class CheckServiceStatus(BaseModel):
    """Check the live status of society services: water supply, lifts, power backup, intercom,
    swimming pool, gym, clubhouse, CCTV."""
    service: str = Field(default="", description="Service name or word such as water or lift, or empty for all.")


class VerifyResident(BaseModel):
    """Verify a flat number. Call this as soon as the user gives their flat number."""
    flat_no: str = Field(description="The flat number as the user typed it, e.g. B-1204.")


class LookupComplaints(BaseModel):
    """Look up the complaints of the signed-in resident's flat."""
    keyword: str = Field(default="", description="Optional word to filter by, e.g. leak or parking.")
    open_only: bool = Field(default=False, description="True to return only open complaints.")


class RaiseComplaint(BaseModel):
    """Raise a new complaint for the signed-in resident's flat. Only use this when the resident
    has asked for a complaint and has described the problem."""
    title: str = Field(description="Short summary of the problem.")
    description: str = Field(description="The problem in the resident's own words. Do not add details.")
    category: Literal["Plumbing", "Water supply", "Electrical", "Lift", "Security", "Housekeeping",
                      "Parking", "Noise", "Other"]
    priority: Literal["Low", "Medium", "High"] = Field(default="Medium", description="High only for leaks, no water, sparking, lift stuck or security.")
    confirmed_duplicate: bool = Field(default=False, description="True only after the resident said they still want a new complaint although an open one exists in the same category.")


class CheckAmenityAvailability(BaseModel):
    """Show which slots of an amenity are free on a date, with the fee."""
    amenity: AMENITY_IDS
    date: str = Field(description="Date in the format YYYY-MM-DD. Work it out from today's date if the resident says 'this Saturday' etc.")


class BookAmenity(BaseModel):
    """Book an amenity slot for the signed-in resident. Only use this when the resident asked to
    book and chose the amenity, date and slot. The resident approves the booking on a card."""
    amenity: AMENITY_IDS
    date: str = Field(description="Date in the format YYYY-MM-DD.")
    slot: str = Field(description="One of the amenity's slots exactly as listed, e.g. 15:00-19:00.")


class LookupMyAccount(BaseModel):
    """Show the signed-in resident's maintenance dues and upcoming amenity bookings."""


# All tools, in the form the LLM needs them
TOOL_CLASSES = [SearchSocietyRules, CheckServiceStatus, VerifyResident, LookupComplaints, RaiseComplaint,
                CheckAmenityAvailability, BookAmenity, LookupMyAccount]
