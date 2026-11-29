import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from prefect import flow, task
from supabase import Client, create_client

from weather_model import WeatherClassifier

#Video: https://youtu.be/ChrJFrv_sxg


ASSIGNMENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ASSIGNMENT_DIR / "models" / "weather_classifier.pkl"
FALLBACK = "Recommendation unavailable."

SYSTEM_PROMPT = (
    "You write one-sentence outdoor running recommendations for "
    "a daily weather summary app. "
    "You receive weather measurements, an ML prediction, and P(good), "
    "which is the probability of good running conditions, not necessarily "
    "confidence in the predicted label. "
    "Write exactly one complete sentence ending with a period. "
    "State whether the model recommends running or skipping an outdoor "
    "run, and explain using relevant supplied measurements and units. "
    "Preserve the supplied prediction and do not invent facts, causes, "
    "or conditions at particular times of day. "
    "If conditions appear inconsistent with the prediction, acknowledge "
    "that briefly rather than inventing support for it. "
    "Do not claim guaranteed safety. "
    "Do not use bullets, headings, abbreviations with periods, or "
    "phrases like 'Based on the data'."
)


def get_supabase() -> Client:
    """Creating a client using environment variables loaded by the flow."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_KEY", "").strip()

    if not url or not key:
        raise ValueError("SUPABASE_URL and SUPABASE_KEY are required.")

    return create_client(url, key)


def fetch_all(supabase: Client, table: str, columns: str = "*",) -> list[dict]:
    """Fetching every row in a table, ordered by its unique date."""
    rows = []
    offset = 0
    page_size = 500

    while True:
        response = (
            supabase.table(table)
            .select(columns)
            .order("date")
            .range(offset, offset + page_size - 1)
            .execute()
        )

        page = response.data
        if not page:
            break

        rows.extend(page)
        offset += len(page)

    return rows


# --- Step 1: Incremental Read ----------------------------------------------------------------------

@task(persist_result=False, cache_policy=None)
def read_new_records() -> list[dict]:
    """Returning raw records whose dates have no enrichment row."""
    supabase = get_supabase()
    raw_rows = fetch_all(supabase, "weather_raw")
    enriched_dates = fetch_all(supabase, "weather_enriched", "date")

    already_done = {row["date"] for row in enriched_dates}
    records = [
        row for row in raw_rows
        if row["date"] not in already_done
    ]
    matched = sum(row["date"] in already_done for row in raw_rows)

    print("Raw records:", len(raw_rows))
    print("Existing enrichment rows:", len(already_done))
    print("Raw records already enriched:", matched)
    print("Records to process this run:", len(records))

    return records


# --- Step 2: ML Transform ----------------------------------------------------------------------

@task(persist_result=False, cache_policy=None)
def classify(records: list[dict]) -> list[dict]:
    """Classifying new weather rows and creating enrichment records."""
    if not records:
        print("Classification: no new records.")
        return []

    classifier = WeatherClassifier(MODEL_PATH)
    predictions = classifier.predict(records)

    enrichment_records = []
    for row, prediction in zip(records, predictions, strict=True):
        enrichment_records.append(
            {
                "date": row["date"],
                "good_for_running": prediction.label == "good",
                # The component returns P(good), including for skip days.
                "confidence": round(float(prediction.probability), 4),
            }
        )

    good_count = sum(
        record["good_for_running"] for record in enrichment_records
    )
    probabilities = [
        record["confidence"] for record in enrichment_records
    ]

    print("New days classified as good:", good_count)
    print("New days classified as skip:", len(records) - good_count)
    print(
        "Confidence field range (P(good)): "
        f"{min(probabilities):.4f} to {max(probabilities):.4f}"
    )

    return enrichment_records


# --- Step 3: LLM Transform --------------------------------------------------------------------------

def make_user_message(raw: dict, enrichment: dict) -> str:
    """Describe one day's measurements and the classifier's output."""
    label = "good" if enrichment["good_for_running"] else "skip"

    return (
        f"Date: {raw['date']}\n"
        f"High temperature: {raw['temperature_2m_max']} °C\n"
        f"Low temperature: {raw['temperature_2m_min']} °C\n"
        f"Precipitation: {raw['precipitation_sum']} mm\n"
        f"Maximum wind speed: {raw['wind_speed_10m_max']} km/h\n"
        f"ML prediction: {label}\n"
        f"Probability of good: {enrichment['confidence']:.4f}"
    )


def validate_summary(text: str | None) -> str | None:
    """Apply a simple one-sentence format check, preserving decimals."""
    if not text:
        return None

    text = text.strip()

    if "\n" in text or not text.endswith("."):
        return None

    # Remove decimal points between digits before counting punctuation.
    # This is a format heuristic, not a full language or accuracy check.
    without_decimals = re.sub(r"(?<=\d)\.(?=\d)", "", text)
    if len(re.findall(r"[.!?]", without_decimals)) != 1:
        return None

    return text


@task(persist_result=False, cache_policy=None)
def enrich(enrichment_records: list[dict], raw_records: list[dict],) -> list[dict]:
    """Generating recommendations, keeping a fallback on each failure."""
    if not enrichment_records:
        print("LLM enrichment: no new records.")
        return []

    # No application or SDK retries for this week's exercise.
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=30.0)
    by_date = {row["date"]: row for row in raw_records}

    results = []
    failures = 0
    total = len(enrichment_records)

    for index, record in enumerate(enrichment_records, start=1):
        summary = FALLBACK

        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": make_user_message(
                            by_date[record["date"]], record
                        ),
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
                print(f"Invalid or incomplete summary on {record['date']}.")

        except Exception as error:
            print(
                f"API error on {record['date']}: "
                f"{type(error).__name__}: {error}"
            )

        if summary == FALLBACK:
            failures += 1

        results.append({**record, "llm_summary": summary})

        if index % 50 == 0 or index == total:
            print(f"LLM progress: {index}/{total} records.")

    print("Fallback summaries:", failures)
    return results


# --- Step 4: Load -----------------------------------------------------------------------------------

@task(persist_result=False, cache_policy=None)
def load(enrichment_records: list[dict]) -> int:
    """Upsert results using date as the conflict key."""
    if not enrichment_records:
        print("Upserted 0 enrichment rows.")
        return 0

    supabase = get_supabase()
    response = (
        supabase.table("weather_enriched")
        .upsert(
            enrichment_records,
            on_conflict="date",
            returning="representation",
        )
        .execute()
    )

    count = len(response.data)
    print("Upserted enrichment rows:", count)
    return count


# --- Step 5: Verify ---------------------------------------------------------------------------------

def verify_enrichment() -> None:
    """Print stored counts and samples alongside their raw measurements."""
    supabase = get_supabase()
    rows = fetch_all(
        supabase,
        "weather_enriched",
        "date,good_for_running,confidence,llm_summary",
    )

    good_count = sum(row["good_for_running"] is True for row in rows)
    fallback_count = sum(
        row["llm_summary"] == FALLBACK for row in rows
    )

    print("\n--- Verification ---")
    print("Total enriched rows:", len(rows))
    print("Total good-for-running days:", good_count)
    print("Stored fallback summaries:", fallback_count)

    print("\nFive sample enrichment rows:")
    for row in rows[:5]:
        print(json.dumps(row, ensure_ascii=False))

    # Showing the same sample dates' inputs to help evaluate explanations.
    sample_dates = [row["date"] for row in rows[:5]]
    if sample_dates:
        raw_samples = (
            supabase.table("weather_raw")
            .select(
                "date,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,wind_speed_10m_max"
            )
            .in_("date", sample_dates)
            .order("date")
            .execute()
            .data
        )
        print("\nRaw measurements for those sample dates:")
        for row in raw_samples:
            print(json.dumps(row, ensure_ascii=False))


# Summary review:
# A good example is 2023-01-02: the summary preserves the "good"
# prediction and correctly mentions the 11.0°C high, zero precipitation,
# and maximum wind speed of 23.0 km/h.
#
# A weaker example is 2023-01-04: the summary says "a low probability
# of precipitation at 0.5 mm". The input is a precipitation amount,
# not a probability, so the explanation misinterprets the measurement.
# The recommendation agrees with the classifier, but that does not
# make every statement in its explanation accurate.
#
# This error passed the one-sentence format check, showing that
# structural validation does not establish factual correctness.
# Explicitly distinguishing precipitation amount from probability
# in the prompt could help, but would not guarantee accurate wording.


# --- Step 7: Orchestrate with Prefect -----------------------------------------------------------------

@flow(log_prints=True)
def double_transform_flow() -> None:
    """Runningthe four tracked stages, then verify the stored results."""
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

    records = read_new_records()
    enrichment_records = classify(records)
    enrichment_records = enrich(enrichment_records, records)
    count = load(enrichment_records)

    if not records:
        print("Nothing new to process; no LLM calls were made.")

    print("Loaded this run:", count)
    verify_enrichment()


# First-run observations:
# The incremental read found 366 raw rows and zero existing enrichment
# rows, so all 366 records were processed.
# This includes 365 historical observations and the synthetic warmup row.
#
# The classifier predicted 120 good days and 246 skip days.
# The confidence field, which stores P(good), ranged from 0.0000
# to 0.9836. These are model probabilities, not guaranteed outcomes.
#
# LLM enrichment produced zero fallback summaries, and the load
# upserted all 366 enrichment records successfully.
# All four Prefect tasks and the flow finished in the Completed state.
# LLM enrichment took approximately seven minutes.
#
# After completion, Windows logged an asyncio connection-reset error
# during shutdown. The completed flow and database verification show
# that the processing and load finished before this error appeared.
# A separate uv warning also reported missing certifi package metadata;
# successful processing does not resolve that environment warning.


if __name__ == "__main__":
    double_transform_flow()


# --- Step 8: Reflection ---
#
# 1. My classifier was trained on Las Vegas data, and the historical
# observations loaded in Week 9 are also for Las Vegas.
# This avoids introducing a different city's weather distribution,
# although it does not guarantee that every prediction is correct.
# These 2023 observations also overlap the year used for training,
# so this pipeline run is not a new, independent model evaluation.
# A different city could have unfamiliar combinations of temperature,
# rain, and wind, so I would evaluate on representative labeled local
# data before relying on its predictions.
#
# 2. The LLM is additive in this implementation: it supplies llm_summary
# but cannot change good_for_running or confidence.
# It can still produce text that contradicts the prediction, so its
# explanation needs review and cannot validate the classifier itself.
# A fluent explanation does not make an incorrect prediction correct.
#
# 3. At 50,000 records, both API cost and sequential latency would be
# major concerns, along with rate limits and recovery after failure.
# I would measure token usage and runtime, process only new or changed
# inputs, and consider bounded concurrency or batch processing.
# I would also checkpoint completed batches so a failure would not
# require repeating all earlier paid calls.
#
# Current incremental limitation:
# This exercise considers any existing enrichment date complete,
# including rows containing "Recommendation unavailable.".
# Those fallbacks are counted and reported but are not retried on rerun.
# A production version should track enrichment status and model/prompt
# versions so failed or stale results can be selected for reprocessing.