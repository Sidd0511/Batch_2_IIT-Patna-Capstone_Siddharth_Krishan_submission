# Settings for the whole project. Values come from the .env file.
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The housing society this assistant works for (fictional)
SOCIETY_NAME = "Green Meadows Co-operative Housing Society"

# Time zone for all dates and times in the app (complaint times, booking dates, the date given to the LLM).
# Asia/Kolkata is Indian Standard Time (IST, UTC+05:30).
TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")

# Folders and files
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DB_PATH = DATA_DIR / "society.db"

# Which LLM to use (google_genai or openai)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "google_genai")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")

# The small, free model used by model routing (and as the backup if the large one fails)
SMALL_LLM_PROVIDER = os.getenv("SMALL_LLM_PROVIDER", "ollama")
SMALL_LLM_MODEL = os.getenv("SMALL_LLM_MODEL", "gemma4:e4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Used as the small model when Ollama is not running: a second, lighter Gemini model, so
# there is still a backup when the main model is busy (503) or slow
BACKUP_LLM_MODEL = os.getenv("BACKUP_LLM_MODEL", "gemini-3.1-flash-lite")

# How many society rules articles to return per search
KB_TOP_K = 3

# Allowed values for complaints
COMPLAINT_CATEGORIES = ["Plumbing", "Water supply", "Electrical", "Lift", "Security", "Housekeeping",
                        "Parking", "Noise", "Other"]
PRIORITIES = ["Low", "Medium", "High"]
OPEN_STATUSES = ["Open", "In Progress"]

# Amenity booking rules (see RULE-002 and RULE-010 in data/knowledge_base.json)
BOOKING_WINDOW_DAYS = 30      # how far ahead a flat can book
DUES_BLOCK_MONTHS = 2         # flats with this many months of dues pending cannot book

# Flats and rental listings (see data/towers.json and data/rental_listings.json)
FLAT_TYPES = ["Studio", "1BHK", "2BHK", "3BHK", "4BHK"]
FURNISHING_OPTIONS = ["Unfurnished", "Semi-furnished", "Furnished"]
TENANT_PREFERENCES = ["Any", "Family"]
