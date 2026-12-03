import os
import re
from datetime import date, timedelta
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, get_run_logger, task
from supabase import Client, create_client

from weather_model import WeatherClassifier

#Video: https://youtu.be/QLUcW8LLpO0


ASSIGNMENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ASSIGNMENT_DIR / "models" / "weather_classifier.pkl"

CITY = "Las Vegas, Nevada"
LATITUDE = 36.17
LONGITUDE = -115.14
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
]

FALLBACK = "Recommendation unavailable."

SYSTEM_PROMPT = (
    "You write one-sentence outdoor running recommendations for "
    "a daily weather summary app. "
    "You receive daily weather measurements, an ML prediction, and "
    "the probability of good running conditions. "
    "Write exactly one complete sentence ending with a period. "
    "State whether the supplied model recommends running or skipping "
    "an outdoor run and explain using relevant supplied measurements. "
    "Preserve the supplied prediction; do not invent supporting facts. "
    "Precipitation in millimeters is an amount, not a probability. "
    "The model probability is P(good), even when the prediction is skip. "
    "Do not infer conditions at a particular hour from daily measurements. "
    "Do not guarantee safety or use bullets, headings, abbreviations "
    "with periods, or phrases like 'Based on the data'."
)


def get_supabase() -> Client:
    """Creating a Supabase client from environment variables."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_KEY", "").strip()

    if not url or not key:
        raise ValueError("SUPABASE_URL and SUPABASE_KEY are required.")

    return create_client(url, key)


def fetch_enriched_dates(supabase: Client) -> set[str]:
    """Read all existing enrichment dates using pagination."""
    dates = set()
    offset = 0
    page_size = 500

    while True:
        response = (
            supabase.table("weather_enriched")
            .select("date")
            .order("date")
            .range(offset, offset + page_size - 1)
            .execute()
        )

        rows = response.data
        if not rows:
            break

        dates.update(row["date"] for row in rows)
        offset += len(rows)

    return dates


def make_user_message(raw: dict, enrichment: dict) -> str:
    """Describe weather inputs and the classifier's prediction."""
    prediction = "good" if enrichment["good_for_running"] else "skip"

    return (
        f"Date: {raw['date']}\n"
        f"High temperature: {raw['temperature_2m_max']} °C\n"
        f"Low temperature: {raw['temperature_2m_min']} °C\n"
        f"Precipitation amount: {raw['precipitation_sum']} mm\n"
        f"Maximum wind speed: {raw['wind_speed_10m_max']} km/h\n"
        f"ML prediction: {prediction}\n"
        f"Probability of good: {enrichment['confidence']:.4f}"
    )


def validate_summary(text: str | None) -> str | None:
    """Apply a basic one-sentence format check without splitting decimals."""
    if not text:
        return None

    text = text.strip()
    if "\n" in text or not text.endswith("."):
        return None

    without_decimals = re.sub(r"(?<=\d)\.(?=\d)", "", text)
    if len(re.findall(r"[.!?]", without_decimals)) != 1:
        return None

    return text


# --- Task 1: Extract ------------------------------------------------------------------------------------------

@task(
    retries=2,
    retry_delay_seconds=10,
    persist_result=False,
    cache_policy=None,
)
def extract() -> list[dict]:
    """Fetching and reshaping the full year of Las Vegas weather."""
    logger = get_run_logger()

    response = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": FEATURES,
            "timezone": "America/Los_Angeles",
            "temperature_unit": "celsius",
            "precipitation_unit": "mm",
            "wind_speed_unit": "kmh",
        },
        timeout=60,
    )
    response.raise_for_status()
    daily = response.json()["daily"]

    required = ["time", *FEATURES]
    for column in required:
        if column not in daily or not isinstance(daily[column], list):
            raise ValueError(f"Missing or invalid daily array: {column}")

    lengths = {column: len(daily[column]) for column in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Mismatched daily array lengths: {lengths}")

    records = [
        {
            "date": daily["time"][i],
            **{column: daily[column][i] for column in FEATURES},
        }
        for i in range(len(daily["time"]))
    ]

    start = date.fromisoformat(START_DATE)
    end = date.fromisoformat(END_DATE)
    expected_count = (end - start).days + 1
    expected_dates = {
        (start + timedelta(days=i)).isoformat()
        for i in range(expected_count)
    }

    if (
        len(records) != expected_count
        or {row["date"] for row in records} != expected_dates
    ):
        raise ValueError(
            f"Expected {expected_count} unique dates covering 2023."
        )

    for row in records:
        if any(row[column] is None for column in FEATURES):
            raise ValueError(f"Missing weather measurement on {row['date']}.")

    records.sort(key=lambda row: row["date"])
    logger.info("Extracted %d daily records for %s.", len(records), CITY)
    return records


# --- Task 2: Load Raw ------------------------------------------------------------------------------------------

@task(
    retries=2,
    retry_delay_seconds=5,
    persist_result=False,
    cache_policy=None,
)
def load_raw(records: list[dict]) -> None:
    """Upserting extracted observations into weather_raw."""
    logger = get_run_logger()

    if not records:
        logger.info("No raw records to load.")
        return

    response = (
        get_supabase().table("weather_raw")
        .upsert(
            records,
            on_conflict="date",
            returning="representation",
        )
        .execute()
    )

    logger.info("Upserted %d rows into weather_raw.", len(response.data))


# --- Task 3: Transform ------------------------------------------------------------------------------------------

@task(persist_result=False, cache_policy=None)
def transform(raw_records: list[dict]) -> list[dict]:
    """Classifying and generating recommendations for unprocessed dates."""
    logger = get_run_logger()

    already_done = fetch_enriched_dates(get_supabase())
    to_process = [
        row for row in raw_records
        if row["date"] not in already_done
    ]
    skipped = len(raw_records) - len(to_process)

    logger.info(
        "Records to transform: %d; skipping %d already enriched input dates.",
        len(to_process),
        skipped,
    )

    if not to_process:
        logger.info("All input dates are already enriched; no LLM calls needed.")
        return []

    # Using the reusable Week 4 component rather than loading sklearn directly.
    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(to_process)

    enrichment_records = [
        {
            "date": raw["date"],
            "good_for_running": prediction.label == "good",
            # This is P(good), not confidence in whichever label was chosen.
            "confidence": round(float(prediction.probability), 4),
        }
        for raw, prediction in zip(to_process, predictions, strict=True)
    ]

    good_count = sum(
        record["good_for_running"] for record in enrichment_records
    )
    logger.info(
        "ML classification complete: %d good days out of %d.",
        good_count,
        len(enrichment_records),
    )

    openai_client = OpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        max_retries=0,
        timeout=30.0,
    )

    fallback_count = 0
    total = len(enrichment_records)

    for index, (raw, record) in enumerate(
        zip(to_process, enrichment_records, strict=True),
        start=1,
    ):
        summary = FALLBACK

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": make_user_message(raw, record),
                    },
                ],
                temperature=0.3,
                max_completion_tokens=120,
            )

            choice = response.choices[0]
            validated = validate_summary(choice.message.content)

            if choice.finish_reason == "stop" and validated:
                summary = validated
            else:
                logger.warning(
                    "Invalid or incomplete summary for %s.", raw["date"]
                )

        except Exception as error:
            logger.warning(
                "LLM request failed for %s: %s: %s",
                raw["date"],
                type(error).__name__,
                error,
            )

        record["llm_summary"] = summary
        fallback_count += summary == FALLBACK

        if index % 50 == 0 or index == total:
            logger.info("LLM progress: %d/%d records.", index, total)

    logger.info(
        "Transform complete: %d records; %d fallback summaries.",
        total,
        fallback_count,
    )
    return enrichment_records


# --- Task 4: Load Enriched ------------------------------------------------------------------------------------------

@task(
    retries=2,
    retry_delay_seconds=5,
    persist_result=False,
    cache_policy=None,
)
def load_enriched(enrichment_records: list[dict]) -> None:
    """Upserting transformed records into weather_enriched."""
    logger = get_run_logger()

    if not enrichment_records:
        logger.info("No new enrichment records to load.")
        return

    response = (
        get_supabase().table("weather_enriched")
        .upsert(
            enrichment_records,
            on_conflict="date",
            returning="representation",
        )
        .execute()
    )

    logger.info(
        "Upserted %d rows into weather_enriched.", len(response.data)
    )


# --- Full ETL Flow ------------------------------------------------------------------------------------------

@flow(log_prints=True)
def etl_pipeline() -> None:
    """Extracting, loading raw observations, transforming, and loading enrichment."""
    load_dotenv(ASSIGNMENT_DIR.parent / ".env")

    required = ["SUPABASE_URL", "SUPABASE_KEY", "OPENAI_API_KEY"]
    missing = [
        name for name in required
        if not os.getenv(name, "").strip()
    ]
    if missing:
        raise ValueError(
            f"Missing environment variables: {', '.join(missing)}"
        )

    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)

    print(
        f"Pipeline complete: {len(raw_records)} raw records handled; "
        f"{len(enrichment_records)} new enrichment records handled."
    )


if __name__ == "__main__":
    etl_pipeline()


# Pipeline design notes:
# Task caching is disabled so each run performs its external reads and
# writes; existing database dates control incremental processing.
# Upserts make repeated date-based writes safe, but do not automatically
# resume work that was completed only in memory before a crash.
#
# This pipeline transforms the records extracted for 2023, not every
# record already in weather_raw. The 2026 warmup row remains untouched.
# Because Week 10 enriched that row too, both tables should still have
# 366 rows if no other changes have been made.
#
# The incremental check skips any existing enrichment date, including
# fallback summaries. It also does not detect changed weather values
# or older model/prompt versions; those need a richer reprocessing policy.