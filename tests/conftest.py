# Runs before every test file. Tests use fake models, so turn LangSmith tracing off:
# otherwise test runs would be sent to LangSmith and use up the free trace quota.
# (load_dotenv never overrides a variable that is already set, so .env cannot turn it back on.)
import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
