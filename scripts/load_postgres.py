"""CLI script to load processed AdPulse data into PostgreSQL and verify SQL queries.

Before running:
1. Copy `.env.example` to `.env` and fill in your PostgreSQL credentials.
2. Create the target database in PostgreSQL (e.g. `CREATE DATABASE adpulse;`).
3. Run: `python -m scripts.load_postgres`
"""

import logging

from src.analytics.database import (
    check_connection,
    create_postgres_engine,
    load_processed_to_postgres,
    run_analytics_queries,
)
from src.config import load_config, resolve_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = load_config()
    processed_dir = resolve_path(config["data"]["processed_dir"])
    processed_path = processed_dir / "processed_impressions.parquet"

    engine = create_postgres_engine()
    if engine is None:
        print(
            "PostgreSQL credentials are not configured yet.\n"
            "Copy `.env.example` to `.env`, set DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD, "
            "and re-run `python -m scripts.load_postgres`."
        )
        return

    try:
        if not check_connection(engine):
            print(
                "Could not connect to PostgreSQL. Verify the PostgreSQL service is running, "
                "the database exists, and `.env` credentials are correct."
            )
            return

        counts = load_processed_to_postgres(
            processed_path=processed_path,
            engine=engine,
            agg_dir=processed_dir,
        )
        print("Loaded PostgreSQL tables:")
        for table, row_count in counts.items():
            print(f"  - {table}: {row_count:,} rows")

        results = run_analytics_queries(engine)
        overall = results["overall"].iloc[0]
        print(
            f"\nSQL verification -> impressions={int(overall['impressions']):,}, "
            f"clicks={int(overall['clicks']):,}, "
            f"CTR={float(overall['ctr']) * 100:.4f}%, "
            f"data_source={overall['data_source']}"
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
