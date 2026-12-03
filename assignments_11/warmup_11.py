from prefect import flow, get_run_logger, task


# --- Prefect Orchestration --------------------------------------------------------------------------------

# Q1
# A @task represents a unit of work that Prefect tracks separately,
# with its own state, logs, and optional retry settings.
# A @flow coordinates the overall workflow, including task calls,
# dependencies, parameters, and conditional decisions.
# A flow can run tasks sequentially or concurrently, depending on
# how it is written.
#
# I would usually leave a simple Celsius-to-Fahrenheit conversion as
# a regular helper function. It is a small, pure calculation with no
# external service that needs retries or separate operational tracking.
# Making every tiny helper a task would add overhead and clutter the
# workflow without providing much benefit.
# Pure functions can still be tasks when separate tracking or caching
# is useful; having I/O is not a requirement.


# Q2
# Requested decorator line for the call_api function:
# @task(name="call_api", retries=3, retry_delay_seconds=30)
#
# This allows one initial attempt followed by up to three retries,
# with a 30-second delay before each retry.
# The line is shown as a comment because a bare decorator must be
# followed by a function definition to form valid Python.


# Q3
# I would open the failed flow run in the Prefect UI and select the
# transform task in its task list or graph.
# I would inspect that task's logs and failure details for the
# exception type, error message, traceback, and failing line of code.
# I would also look for contextual information such as the affected
# date, record count, API status, and any retry attempts.
#
# The completed extract and load_raw tasks show that those stages
# finished, while transform is the first reported failure.
# I would inspect its input assumptions as well, because an earlier
# task can complete successfully while returning unsuitable data.
# load_enriched did not run because it depended on successful
# transformation in this workflow.


# --- Production Patterns ------------------------------------------------------------------------------------------------

# Q1
# response.raise_for_status() raises an HTTPError for an HTTP response
# with a 4xx or 5xx status, such as a 500 server error.
# It does not validate the response's data or guarantee its correctness;
# a successful HTTP response still needs content validation.
#
# If the exception propagates out of a Prefect task, Prefect can retry
# it when configured, and mark it Failed if the attempts are exhausted.
# In our sequential pipeline, dependent downstream stages would not
# proceed normally with that failed task's result.
#
# By contrast, printing "error" does not raise an exception or stop
# execution. The task could continue using an error response or return
# normally and appear Completed, allowing downstream code to run.
# That code might then load invalid data or fail later with a less
# informative error.
# Checking only status_code != 200 also treats other successful
# statuses, such as 201, as errors.


# Q2
# Upsert with on_conflict="date" protects the raw table from duplicate
# dates when I rerun the pipeline after fixing the transform failure.
# Existing dates are updated and new dates are inserted.
#
# With plain insert, the existing date primary key would cause a
# duplicate-key error on the reload. Without a unique constraint,
# repeated inserts could instead create duplicate observations.
#
# Upsert does not remember how far the transform got or automatically
# resume at the next record. An incremental check must identify which
# enrichment records have already been stored successfully.
# If the pipeline crashed before saving any enrichment results,
# unfinished in-memory work may need to be repeated, including paid
# LLM calls made before the crash.


# Q3
@task
def load_enriched(enrichment_records: list[dict]) -> None:
    get_run_logger().info(
        "Upserted %d enrichment records.", len(enrichment_records)
    )


# Q4
# The incremental check selects records that still need transformation,
# such as raw dates with no corresponding enrichment row.
# This avoids repeating completed ML predictions and paid LLM calls,
# helping repeated runs preserve existing results.
#
# Without it, every run would repeat processing for all 365 records,
# increasing API charges, execution time, and rate-limit exposure.
# Upsert could still prevent duplicate dates, but new LLM responses
# might overwrite previous summaries with different wording or errors.
# Therefore, avoiding duplicate rows does not by itself guarantee
# stable outputs or efficient processing.
#
# A simple existing-date check also has limitations: it may skip
# fallback summaries, changed raw data, or results from an older model.
# A production pipeline should distinguish completed, failed, and
# stale enrichment so it can reprocess records when appropriate.


