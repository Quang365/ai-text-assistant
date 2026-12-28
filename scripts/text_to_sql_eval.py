
import argparse
import asyncio
import csv
import json
import time

from collections import Counter
from decimal import Decimal
from itertools import permutations
from pathlib import Path
from statistics import mean

from app.services.agent_service import run_agent

from app.services.mcp_service import (
    create_text_to_sql_sessions,
    call_tool,
    normalize_tool_result,
)

from app.services.sql_guard import (
    prepare_sql,
    MAX_RESULT_ROWS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "banking_text_to_sql_eval.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "text_to_sql"
)

MODES = [
    "text_to_sql",
    "schema_linking",
]

ITERATION_LIMIT = 10

def load_dataset() -> list[dict]:
    with DATASET_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Invalid evaluation dataset.")

    return dataset

def normalize_rows(data) -> list[dict]:
    if isinstance(data, dict):
        return [data]

    if isinstance(data, list):
        if not all(
            isinstance(row, dict)
            for row in data
        ):
            raise ValueError(
                "SQL result must contain dictionary rows."
            )

        return data

    raise ValueError("Unsupported SQL result format.")

def normalize_value(value):
    if value is None:
        return ("null", None)

    if isinstance(value, bool):
        return ("boolean", value)

    if isinstance(value, (int, float, Decimal)):
        return ("number", Decimal(str(value)))

    if isinstance(value, str):
        return ("string", value)

    raise ValueError(
        f"Unsupported SQL value type: {type(value)}"
    )

def rows_to_tuples(
    rows: list[dict],
) -> list[tuple]:
    if not rows:
        return []

    columns = list(rows[0].keys())
    result = []

    for row in rows:
        if set(row.keys()) != set(columns):
            raise ValueError(
                "Inconsistent SQL result columns."
            )

        result.append(
            tuple(
                normalize_value(row[column])
                for column in columns
            )
        )

    return result

def compare_results(
    predicted_data,
    expected_data,
    ordered: bool = False,
) -> bool:
    predicted = rows_to_tuples(
        normalize_rows(predicted_data)
    )

    expected = rows_to_tuples(
        normalize_rows(expected_data)
    )

    if len(predicted) != len(expected):
        return False

    if not predicted:
        return True

    predicted_width = len(predicted[0])
    expected_width = len(expected[0])

    if predicted_width != expected_width:
        return False

    if ordered:
        if predicted == expected:
            return True
    else:
        if Counter(predicted) == Counter(expected):
            return True

    # Handle different output column orders.
    if predicted_width > 6:
        return False

    for order in permutations(range(predicted_width)):
        reordered = [
            tuple(row[index] for index in order)
            for row in predicted
        ]

        if ordered:
            if reordered == expected:
                return True
        else:
            if Counter(reordered) == Counter(expected):
                return True

    return False

async def execute_ground_truth(
    dataset: list[dict],
) -> dict:
    expected_results = {}

    async with create_text_to_sql_sessions() as sessions:
        session = sessions["text_to_sql"]

        for item in dataset:
            question_id = item["id"]

            print(
                f"Executing ground truth: {question_id}"
            )

            sql = prepare_sql(
                item["ground_truth_sql"]
            )

            result = await call_tool(
                session,
                "execute_sql",
                {"sql": sql},
            )

            if result.is_error:
                raise RuntimeError(
                    f"Ground truth execution failed: "
                    f"{question_id}"
                )

            data = normalize_tool_result(result)
            rows = normalize_rows(data)

            if len(rows) >= MAX_RESULT_ROWS:
                raise RuntimeError(
                    f"Ground truth may be truncated: "
                    f"{question_id}"
                )

            expected_results[question_id] = data

    return expected_results

async def evaluate_question(
    item: dict,
    expected_result,
    mode: str,
) -> dict:
    trace = {}

    response = None
    agent_error = None

    start_time = time.perf_counter()

    try:
        response = await run_agent(
            item["question"],
            mode=mode,
            trace=trace,
            iteration_limit=ITERATION_LIMIT,
        )

    except Exception as exc:
        agent_error = str(exc)

        print(
            f"Agent error: {type(exc).__name__}: {exc}"
        )

        if exc.__cause__ is not None:
            print(f"Original error: {exc.__cause__}")

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    sql_executions = trace.get(
        "sql_executions", []
    )

    final_execution = (
        sql_executions[-1]
        if sql_executions else None
    )

    execution_success = (
        final_execution is not None
        and not final_execution["is_error"]
    )

    predicted_result = (
        final_execution["result"]
        if execution_success else None
    )

    execution_correct = False
    comparison_error = None

    if execution_success and agent_error is None:
        try:
            execution_correct = compare_results(
                predicted_data=predicted_result,
                expected_data=expected_result,
                ordered=item["ordered_result"],
            )

        except ValueError as exc:
            comparison_error = str(exc)

    return {
        "question_id": item["id"],
        "question": item["question"],
        "category": item["category"],
        "difficulty": item["difficulty"],
        "mode": mode,

        "ground_truth_sql": item["ground_truth_sql"],

        "generated_sql": (
            final_execution["validated_sql"]
            if final_execution else None
        ),

        "expected_result": expected_result,
        "predicted_result": predicted_result,

        "execution_success": execution_success,
        "execution_correct": execution_correct,

        "latency_ms": latency_ms,

        "iterations": trace.get(
            "iterations", 0
        ),

        "tool_call_count": len(
            trace.get("tool_calls", [])
        ),

        "tool_calls": trace.get(
            "tool_calls", []
        ),

        "sql_execution_count": len(
            sql_executions
        ),

        "sql_executions": sql_executions,

        "response": response,

        "agent_error": agent_error,
        "comparison_error": comparison_error,
    }

async def evaluate_dataset(
    dataset: list[dict],
    expected_results: dict,
) -> list[dict]:
    records = []

    for item in dataset:
        for mode in MODES:
            print("\n" + "=" * 60)

            print(
                f"Evaluating {item['id']} "
                f"with mode: {mode}"
            )

            print("=" * 60)

            record = await evaluate_question(
                item=item,
                expected_result=expected_results[
                    item["id"]
                ],
                mode=mode,
            )

            records.append(record)

            status = (
                "CORRECT"
                if record["execution_correct"]
                else "INCORRECT"
            )

            print(f"Result: {status}")

            print(
                f"Latency: "
                f"{record['latency_ms']:.2f} ms"
            )

    return records

def aggregate_results(
    records: list[dict],
) -> list[dict]:
    summary = []

    for mode in MODES:
        group = [
            record
            for record in records
            if record["mode"] == mode
        ]

        if not group:
            continue

        total = len(group)

        successful = sum(
            record["execution_success"]
            for record in group
        )

        correct = sum(
            record["execution_correct"]
            for record in group
        )

        tool_usage = Counter(
            tool_call["name"]
            for record in group
            for tool_call in record["tool_calls"]
        )

        summary.append({
            "mode": mode,
            "total_questions": total,

            "successful_executions": successful,
            "correct_executions": correct,

            "execution_success_rate": (
                successful / total
            ),

            "execution_accuracy": (
                correct / total
            ),

            "mean_latency_ms": mean(
                record["latency_ms"]
                for record in group
            ),

            "mean_tool_calls": mean(
                record["tool_call_count"]
                for record in group
            ),

            "mean_iterations": mean(
                record["iterations"]
                for record in group
            ),

            "agent_error_count": sum(
                record["agent_error"] is not None
                for record in group
            ),

            "tool_usage": dict(tool_usage),
        })

    return summary

def export_results(
    records: list[dict],
    summary: list[dict],
) -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with (OUTPUT_DIR / "detailed_results.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with (OUTPUT_DIR / "summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    with (OUTPUT_DIR / "summary.csv").open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys()),
        )

        writer.writeheader()

        for row in summary:
            writer.writerow({
                **row,
                "tool_usage": json.dumps(
                    row["tool_usage"]
                ),
            })

def print_summary(summary: list[dict]):
    print("\n" + "=" * 100)
    print("TEXT-TO-SQL EVALUATION SUMMARY")
    print("=" * 100)

    print(
        f"{'Mode':<20}"
        f"{'Questions':>10}"
        f"{'EX':>10}"
        f"{'ESR':>10}"
        f"{'Latency(ms)':>15}"
        f"{'Tools':>10}"
        f"{'Iterations':>12}"
    )

    print("-" * 100)

    for row in summary:
        print(
            f"{row['mode']:<20}"
            f"{row['total_questions']:>10}"
            f"{row['execution_accuracy']:>10.4f}"
            f"{row['execution_success_rate']:>10.4f}"
            f"{row['mean_latency_ms']:>15.2f}"
            f"{row['mean_tool_calls']:>10.2f}"
            f"{row['mean_iterations']:>12.2f}"
        )

    print("\nTool usage:")

    for row in summary:
        print(f"\n{row['mode']}")

        for name, count in row["tool_usage"].items():
            print(f"- {name}: {count}")

async def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of evaluation questions.",
    )

    args = parser.parse_args()

    dataset = load_dataset()

    if args.limit is not None:
        if args.limit < 1:
            parser.error(
                "--limit must be positive."
            )

        dataset = dataset[:args.limit]

    print("Dataset loaded successfully.")
    print(f"Total questions: {len(dataset)}")
    print(f"Total agent runs: {len(dataset) * len(MODES)}")

    expected_results = await execute_ground_truth(
        dataset
    )

    print("\nGround truth execution completed.")

    records = await evaluate_dataset(
        dataset,
        expected_results,
    )

    summary = aggregate_results(records)

    export_results(records, summary)

    print_summary(summary)

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())