import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# --- ML vs. LLM in Pipelines ---

# Q1
# The trained weather classifier takes numeric weather measurements
# and returns a good/skip label plus the probability of the good class.
# The LLM receives that prediction and the weather measurements, then
# generates a readable recommendation explaining the conditions.
#
# The classifier is designed for this specific prediction task and has
# been evaluated against labeled examples. The LLM is designed to
# generate language, making it useful for explaining the result.
#
# An LLM could produce a binary label, but replacing our classifier
# would introduce a different, separately evaluated decision process,
# with additional API costs and potentially inconsistent predictions.
# Our sklearn classifier cannot write recommendations because its
# output is a class prediction, not generated text.
#
# We run the classifier first because the recommendation is supposed
# to explain its prediction rather than independently choose a label.
# The LLM should not invent reasons or present the prediction as certain.


# Q2
# Date string to day-of-week:
# Use deterministic code because calendar conversion follows exact
# rules and does not require learning or language generation.
#
# Classify a job posting from freeform text:
# Use an LLM as a starting point because it can interpret descriptions
# of responsibilities and experience without a labeled training set.
# A trained text classifier could also suit a high-volume task if
# representative labeled examples were available.
#
# Predict customer churn from 15 numeric features and labeled data:
# Use a trained ML model because this is a structured supervised
# prediction problem with examples available for training and evaluation.
#
# Normalize NYC, New York City, and New York, NY:
# Use deterministic code with a lookup mapping because these known
# aliases can be converted consistently without model calls.
# An LLM could help suggest mappings for unfamiliar or ambiguous names,
# but those suggestions would need checking.
#
# Sum a column of revenue figures:
# Use deterministic code because addition requires exact calculations,
# not predictions or generated language.


# Q3
# Incremental processing means handling only records that are new,
# changed, or still need a processing step, rather than processing
# the entire dataset on every run.
#
# For this pipeline, checking which dates already have completed
# enrichment avoids unnecessary classifier work and paid LLM calls.
# Reprocessing all 365 dates would repeatedly incur API costs and
# could replace earlier summaries with different wording.
#
# Upserting by date would prevent duplicate rows, but it would not
# prevent repeated computation, API charges, or overwritten results.
# Existing enrichment may also need refreshing if the raw weather
# changes or we deploy a new model or prompt version.
# Failed or incomplete summaries should remain eligible for retry.


# --- Prompt Design ---

# Q1
SYSTEM_PROMPT = (
    "You write running recommendations for a daily weather summary app. "
    "You will receive one day's weather measurements, an ML prediction "
    "of good or skip, and the probability that the day is good for running. "
    "Write exactly two sentences. "
    "The first sentence must state whether the supplied model prediction "
    "recommends running or skipping an outdoor run. "
    "The second sentence must explain that prediction using the supplied "
    "weather measurements, mentioning relevant conditions and units. "
    "Do not change the supplied prediction, invent facts, or claim "
    "that the recommendation guarantees safety. "
    "Use direct, practical language without bullets, headings, "
    "or phrases like 'Based on the data'."
)

# Validation changes:
# The lesson validator accepts one OR two period-separated pieces,
# so it does not enforce its original exactly-one-sentence prompt.
# For our prompt, validation should require exactly two sentences,
# rejecting empty responses and responses with any other count.
#
# Simply changing "> 2" to "!= 2" follows the lesson's heuristic,
# but splitting on "." can incorrectly split decimals such as 18.5
# and fails to recognize sentence endings such as "!" and "?".
# A better sentence-boundary check would be needed for robust use.
# Sentence counting alone also cannot verify that sentence one states
# the prediction and sentence two explains it accurately.
# We should check those requirements and ensure generation was not
# cut off by the output-token limit.


# Q2
def call_with_retry(client: OpenAI, messages: list[dict[str, str]], max_retries: int = 3,) -> str | None:
    """Request a completion, retrying failed calls after two seconds.

    Args:
        client: Configured OpenAI client.
        messages: Conversation messages to send.
        max_retries: Number of retries after the initial attempt.

    Returns:
        The response text, or None if every attempt raises an exception.

    Raises:
        ValueError: If max_retries is negative.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be zero or greater.")

    total_attempts = max_retries + 1

    for attempt in range(total_attempts):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3,
                max_completion_tokens=150,
            )
            return response.choices[0].message.content

        except Exception as error:
            print(
                f"Attempt {attempt + 1}/{total_attempts} failed: "
                f"{type(error).__name__}: {error}"
            )

            if attempt == total_attempts - 1:
                print("All attempts failed; returning None.")
                return None

            print("Retrying in 2 seconds...")
            time.sleep(2)

    return None


# Production use:
# Retries help with temporary failures such as network interruptions,
# rate limits, or brief API outages without restarting the entire batch.
# This exercise retries any exception as requested.
# In production, I would normally retry only transient failures,
# respect server retry guidance, and use exponential backoff with jitter.
# Invalid credentials or malformed requests usually need correction,
# so repeatedly retrying them would not solve the underlying problem.
# A successful API response still needs separate content validation.


def main() -> None:
    """Display the prompt and demonstrate the retry helper."""
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY is missing from the environment. "
            "Add it to the repository-root .env file."
        )

    # Disable SDK retries so this exercise's helper controls the attempts.
    client = OpenAI(max_retries=0, timeout=30.0)

    print("--- Prompt Q1: Two-Sentence System Prompt ---")
    print(SYSTEM_PROMPT)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Hypothetical practice day: "
                "high temperature 18.5°C; low temperature 7.0°C; "
                "precipitation 0.0 mm; maximum wind speed 12.0 km/h. "
                "Supplied ML prediction: good. "
                "Probability of good: 0.90."
            ),
        },
    ]

    print("\n--- Prompt Q2: Completion With Retry ---")
    summary = call_with_retry(client, messages)

    if summary is None:
        print("Recommendation unavailable.")
    else:
        print("Recommendation:", summary)


if __name__ == "__main__":
    main()