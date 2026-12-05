"""Point the app's own engine at the test database, so API tests never touch the real data."""
import os

if os.getenv("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]
