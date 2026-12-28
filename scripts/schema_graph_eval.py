import asyncio
import csv
import json
import time

from collections import defaultdict
from pathlib import Path
from statistics import mean

from app.services.schema_service import (
    load_enriched_schema_catalog,
)
from app.services.schema_graph_service import (
    build_schema_graph,
    expand_schema_context,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BASELINE_RESULTS_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "schema_linking"
    / "detailed_results.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "schema_graph"
)

def load_baseline_results() -> list[dict]:
    if not BASELINE_RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Baseline evaluation results not found. "
            "Run scripts.schema_linking_eval first."
        )

    with BASELINE_RESULTS_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Invalid baseline results.")

    return records

def reconstruct_retrieved_schema(
    record: dict,
) -> list[dict]:
    columns_by_table = defaultdict(list)

    for qualified_column in record["retrieved_columns"]:
        table_name, column_name = qualified_column.split(
            ".", 1
        )

        columns_by_table[table_name].append({
            "column_name": column_name,
        })

    return [
        {
            "table_name": table_name,
            "matched_columns": columns_by_table[table_name],
        }
        for table_name in record["retrieved_tables"]
    ]

def calculate_metrics(
    retrieved_tables: list[str],
    retrieved_columns: list[str],
    relevant_tables: list[str],
    relevant_columns: list[str],
) -> dict:
    predicted_tables = set(retrieved_tables)
    predicted_columns = set(retrieved_columns)

    expected_tables = set(relevant_tables)
    expected_columns = set(relevant_columns)

    correct_tables = predicted_tables & expected_tables
    correct_columns = predicted_columns & expected_columns

    table_precision = (
        len(correct_tables) / len(predicted_tables)
        if predicted_tables else 0.0
    )

    table_recall = (
        len(correct_tables) / len(expected_tables)
        if expected_tables else 1.0
    )

    if expected_columns:
        column_precision = (
            len(correct_columns) / len(predicted_columns)
            if predicted_columns else 0.0
        )

        column_recall = (
            len(correct_columns) / len(expected_columns)
        )
    else:
        column_precision = None
        column_recall = None

    table_coverage = expected_tables.issubset(
        predicted_tables
    )

    column_coverage = expected_columns.issubset(
        predicted_columns
    )

    return {
        "table_precision": table_precision,
        "table_recall": table_recall,
        "column_precision": column_precision,
        "column_recall": column_recall,
        "table_coverage": table_coverage,
        "column_coverage": column_coverage,
        "complete_schema_coverage": (
            table_coverage and column_coverage
        ),
        "retrieved_table_count": len(predicted_tables),
        "retrieved_column_count": len(predicted_columns),
    }

def evaluate_record(
    record: dict,
    graph,
    catalog: dict,
) -> dict:
    retrieved_schema = reconstruct_retrieved_schema(
        record
    )

    start_time = time.perf_counter()

    expansion = expand_schema_context(
        graph=graph,
        catalog=catalog,
        retrieved_schema=retrieved_schema,
    )

    expansion_time_ms = (
        time.perf_counter() - start_time
    ) * 1000

    expanded_tables = [
        table["table_name"]
        for table in expansion["expanded_schema"]
    ]

    expanded_columns = [
        f"{table['table_name']}.{column['name']}"
        for table in expansion["expanded_schema"]
        for column in table["columns"]
    ]

    baseline_metrics = calculate_metrics(
        retrieved_tables=record["retrieved_tables"],
        retrieved_columns=record["retrieved_columns"],
        relevant_tables=record["relevant_tables"],
        relevant_columns=record["relevant_columns"],
    )

    expanded_metrics = calculate_metrics(
        retrieved_tables=expanded_tables,
        retrieved_columns=expanded_columns,
        relevant_tables=record["relevant_tables"],
        relevant_columns=record["relevant_columns"],
    )

    added_tables = sorted(
        set(expanded_tables)
        - set(record["retrieved_tables"])
    )

    added_columns = sorted(
        set(expanded_columns)
        - set(record["retrieved_columns"])
    )

    return {
        "question_id": record["question_id"],
        "question": record["question"],
        "category": record["category"],
        "difficulty": record["difficulty"],
        "method": record["method"],
        "top_k_tables": record["top_k_tables"],
        "top_k_columns": record["top_k_columns"],

        "relevant_tables": record["relevant_tables"],
        "relevant_columns": record["relevant_columns"],

        "baseline": baseline_metrics,
        "expanded": expanded_metrics,

        "baseline_tables": record["retrieved_tables"],
        "baseline_columns": record["retrieved_columns"],

        "expanded_tables": expanded_tables,
        "expanded_columns": expanded_columns,

        "added_tables": added_tables,
        "added_columns": added_columns,

        "bridge_table_count": len(
            expansion["bridge_tables"]
        ),
        "added_column_count": len(added_columns),

        "expansion_time_ms": expansion_time_ms,

        "coverage_improved": (
            not baseline_metrics["complete_schema_coverage"]
            and expanded_metrics["complete_schema_coverage"]
        ),

        "coverage_lost": (
            baseline_metrics["complete_schema_coverage"]
            and not expanded_metrics["complete_schema_coverage"]
        ),

        "join_paths": expansion["join_paths"],
        "unresolved_pairs": expansion["unresolved_pairs"],
    }

def aggregate_results(
    records: list[dict],
) -> list[dict]:
    groups = defaultdict(list)

    for record in records:
        key = (
            record["method"],
            record["top_k_tables"],
            record["top_k_columns"],
        )

        groups[key].append(record)

    summary = []

    metrics = [
        "table_precision",
        "table_recall",
        "column_precision",
        "column_recall",
        "complete_schema_coverage",
        "retrieved_table_count",
        "retrieved_column_count",
    ]

    for key, group in groups.items():
        method, top_k_tables, top_k_columns = key

        row = {
            "method": method,
            "top_k_tables": top_k_tables,
            "top_k_columns": top_k_columns,
            "question_count": len(group),
        }

        for metric in metrics:
            baseline_values = [
                record["baseline"][metric]
                for record in group
                if record["baseline"][metric] is not None
            ]

            expanded_values = [
                record["expanded"][metric]
                for record in group
                if record["expanded"][metric] is not None
            ]

            baseline_mean = (
                mean(baseline_values)
                if baseline_values else None
            )

            expanded_mean = (
                mean(expanded_values)
                if expanded_values else None
            )

            row[f"baseline_{metric}"] = baseline_mean
            row[f"expanded_{metric}"] = expanded_mean

            row[f"delta_{metric}"] = (
                expanded_mean - baseline_mean
                if baseline_mean is not None
                and expanded_mean is not None
                else None
            )

        row["mean_bridge_tables"] = mean(
            record["bridge_table_count"]
            for record in group
        )

        row["mean_added_columns"] = mean(
            record["added_column_count"]
            for record in group
        )

        row["mean_expansion_time_ms"] = mean(
            record["expansion_time_ms"]
            for record in group
        )

        row["improved_questions"] = sum(
            record["coverage_improved"]
            for record in group
        )

        row["lost_questions"] = sum(
            record["coverage_lost"]
            for record in group
        )

        summary.append(row)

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
        writer.writerows(summary)

def print_summary(summary: list[dict]) -> None:
    print("\n" + "=" * 110)
    print("GRAPH-BASED SCHEMA LINKING EVALUATION")
    print("=" * 110)

    print(
        f"{'Method':<10}"
        f"{'K-T':>4}"
        f"{'K-C':>4}"
        f"{'T-Recall':>20}"
        f"{'C-Recall':>20}"
        f"{'Coverage':>20}"
        f"{'+Tables':>10}"
        f"{'+Columns':>10}"
    )

    print("-" * 110)

    for row in summary:
        table_recall = (
            f"{row['baseline_table_recall']:.4f} -> "
            f"{row['expanded_table_recall']:.4f}"
        )

        column_recall = (
            f"{row['baseline_column_recall']:.4f} -> "
            f"{row['expanded_column_recall']:.4f}"
        )

        coverage = (
            f"{row['baseline_complete_schema_coverage']:.4f} -> "
            f"{row['expanded_complete_schema_coverage']:.4f}"
        )

        print(
            f"{row['method']:<10}"
            f"{row['top_k_tables']:>4}"
            f"{row['top_k_columns']:>4}"
            f"{table_recall:>20}"
            f"{column_recall:>20}"
            f"{coverage:>20}"
            f"{row['delta_retrieved_table_count']:>10.2f}"
            f"{row['mean_added_columns']:>10.2f}"
        )

async def main():
    baseline_records = load_baseline_results()

    print("Baseline results loaded successfully.")
    print(f"Total records: {len(baseline_records)}")

    catalog = await load_enriched_schema_catalog()

    graph = build_schema_graph(catalog)

    print("\nSchema graph constructed successfully.")
    print(f"Total nodes: {graph.number_of_nodes()}")
    print(f"Total edges: {graph.number_of_edges()}")

    results = []

    print("\nEvaluating graph expansion...")

    for record in baseline_records:
        result = evaluate_record(
            record=record,
            graph=graph,
            catalog=catalog,
        )

        results.append(result)

    summary = aggregate_results(results)

    export_results(results, summary)

    print("\nEvaluation completed successfully.")
    print(f"Total evaluation records: {len(results)}")
    print(f"Total summary records: {len(summary)}")

    print_summary(summary)

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())