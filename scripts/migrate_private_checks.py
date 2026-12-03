"""Apply private-schema migrations using a migration-owner DSN supplied by environment."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pretrade.repository import migrate

if __name__ == "__main__":
    migrate(os.environ["THESISBOARD_PRIVATE_MIGRATION_URL"])
    print("Private migrations verified and applied.")
