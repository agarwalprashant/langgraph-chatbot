"""Create the LangGraph checkpoint, thread-ownership and usage-limit tables.

Run before starting API instances, and again after an update adds tables:
    .venv/bin/python scripts/setup_postgres.py
"""

import asyncio
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from persistence import get_persistence


async def main() -> None:
    persistence = get_persistence()
    await persistence.open()
    try:
        await persistence.setup()
        print("PostgreSQL checkpoint, thread ownership and usage-limit tables are ready.")
    finally:
        await persistence.close()


if __name__ == "__main__":
    asyncio.run(main())
