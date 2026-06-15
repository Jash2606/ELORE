"""CLI: rebuild elore.db from data/.  Usage:  python scripts/seed_db.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elore.platform.config import DB_PATH
from elore.platform.database import Database
from elore.seed import seed_database


def main() -> None:
    db = Database(DB_PATH)
    db.init_schema()
    stats = seed_database(db)
    db.close()
    print(f"Seeded {DB_PATH}: {stats}")


if __name__ == "__main__":
    main()
