import asyncio
import json
import csv

from collections import defaultdict
from statistics import mean
from pathlib import Path

from shared.voyage import generate_embeddings

from app.services.schema_service import (
    load_enriched_schema_catalog,
)

from app.services.schema_index_service import (
    build_schema_documents,
    load_or_build_schema_vector_index,
)

from app.services.schema_linking_service import (
    lexical_schema_linking,
    rank_schema_documents,
    rank_semantic_tables,
    fuse_schema_rankings,
)

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "banking_text_to_sql_eval.json"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "results"
    / "schema_linking"
)

EVALUATION_CONFIGS = [
    {"top_k_tables": 1, "top_k_columns": 3},
    {"top_k_tables": 3, "top_k_columns": 3},
    {"top_k_tables": 5, "top_k_columns": 3},
    {"top_k_tables": 5, "top_k_columns": 5},
]

def evaluate_tables(
    retrieved_tables: list[str],
    relevant_tables: list[str],
    top_k: int,
) -> dict:

    if top_k < 1:
        raise ValueError("Top-k must be positive.")

    retrieved = list(dict.fromkeys(retrieved_tables))[:top_k]

    predicted = set(retrieved)
    expected = set(relevant_tables)

    if not expected:
        raise ValueError(
            "Expected tables must not be empty."
        )

    matched = predicted & expected

    precision = len(matched) / top_k
    recall = len(matched) / len(expected)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, table in enumerate(retrieved, start=1)
            if table in expected
        ),
        0.0,
    )

    return {
        "table_precision": precision,
        "table_recall": recall,
        "table_reciprocal_rank": reciprocal_rank,
        "table_coverage": expected.issubset(predicted),
    }

def evaluate_columns(
    retrieved_columns: list[str],
    relevant_columns: list[str],
) -> dict:

    predicted = set(retrieved_columns)
    expected = set(relevant_columns)

    if not expected:
        return {
            "column_precision": None,
            "column_recall": None,
            "column_coverage": True,
        }

    matched = predicted & expected

    precision = (
        len(matched) / len(predicted)
        if predicted
        else 0.0
    )

    recall = len(matched) / len(expected)

    return {
        "column_precision": precision,
        "column_recall": recall,
        "column_coverage": expected.issubset(predicted),
    }

def evaluate_retrieval(
    results: list[dict],
    relevant_tables: list[str],
    relevant_columns: list[str],
    top_k_tables: int,
    top_k_columns: int,
) -> dict:

    if top_k_tables < 1 or top_k_columns < 1:
        raise ValueError("Top-k values must be positive.")

    selected_tables = results[:top_k_tables]

    retrieved_tables = [
        table["table_name"]
        for table in selected_tables
    ]

    retrieved_columns = [
        f"{table['table_name']}.{column['column_name']}"
        for table in selected_tables
        for column in table["matched_columns"][:top_k_columns]
    ]

    table_metrics = evaluate_tables(
        retrieved_tables=retrieved_tables,
        relevant_tables=relevant_tables,
        top_k=top_k_tables,
    )

    column_metrics = evaluate_columns(
        retrieved_columns=retrieved_columns,
        relevant_columns=relevant_columns,
    )

    return {
        **table_metrics,
        **column_metrics,
        "complete_schema_coverage": (
            table_metrics["table_coverage"]
            and column_metrics["column_coverage"]
        ),
        "retrieved_tables": retrieved_tables,
        "retrieved_columns": retrieved_columns,
        "retrieved_table_count": len(set(retrieved_tables)),
        "retrieved_column_count": len(set(retrieved_columns)),
    }

async def evaluate_dataset(
    dataset: list[dict],
    catalog: dict,
    vector_index: dict,
) -> list[dict]:

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    if not catalog:
        raise ValueError("Schema catalog is empty.")

    total_tables = len(catalog)

    max_columns = max(
        1,
        max(
            len(table["columns"])
            for table in catalog.values()
        ),
    )

    # Generate embeddings for all evaluation questions
    questions = [
        item["question"]
        for item in dataset
    ]

    print("\nGenerating batch query embeddings...")

    query_embeddings = await generate_embeddings(
        texts=questions,
        input_type="query",
        batch_size=len(questions),
    )

    print(
        f"Generated {len(query_embeddings)} "
        "query embeddings."
    )

    evaluation_records = []

    for item, query_embedding in zip(
        dataset,
        query_embeddings,
        strict=True,
    ):
        print(f"Evaluating {item['id']}...")

        # Lexical retrieval
        lexical_results = lexical_schema_linking(
            question=item["question"],
            catalog=catalog,
            top_k_tables=total_tables,
            top_k_columns=max_columns,
        )

        # Semantic document ranking
        ranked_documents = rank_schema_documents(
            query_embedding=query_embedding,
            vector_index=vector_index,
        )

        # Semantic table and column ranking
        semantic_results = rank_semantic_tables(
            ranked_documents=ranked_documents,
            top_k_tables=total_tables,
            top_k_columns=max_columns,
        )

        # Hybrid retrieval
        hybrid_results = fuse_schema_rankings(
            lexical_results=lexical_results,
            semantic_results=semantic_results,
            top_k_tables=total_tables,
            top_k_columns=max_columns,
        )

        method_results = {
            "lexical": lexical_results,
            "semantic": semantic_results,
            "hybrid": hybrid_results,
        }

        # Evaluate all methods and configurations
        for method, results in method_results.items():
            for config in EVALUATION_CONFIGS:

                metrics = evaluate_retrieval(
                    results=results,
                    relevant_tables=item["relevant_tables"],
                    relevant_columns=item["relevant_columns"],
                    top_k_tables=config["top_k_tables"],
                    top_k_columns=config["top_k_columns"],
                )

                evaluation_records.append({
                    "question_id": item["id"],
                    "question": item["question"],
                    "category": item["category"],
                    "difficulty": item["difficulty"],
                    "method": method,
                    **config,
                    "relevant_tables": item["relevant_tables"],
                    "relevant_columns": item["relevant_columns"],
                    **metrics,
                })

    return evaluation_records

def aggregate_records(
    records: list[dict],
    group_by: list[str],
) -> list[dict]:

    groups = defaultdict(list)

    for record in records:
        key = tuple(
            record[field]
            for field in group_by
        )

        groups[key].append(record)

    summaries = []

    for key, group in groups.items():

        summary = dict(zip(
            group_by,
            key,
            strict=True,
        ))

        column_records = [
            record
            for record in group
            if record["column_recall"] is not None
        ]

        summary.update({
            "question_count": len(group),

            "mean_table_precision": mean(
                record["table_precision"]
                for record in group
            ),

            "mean_table_recall": mean(
                record["table_recall"]
                for record in group
            ),

            "mrr": mean(
                record["table_reciprocal_rank"]
                for record in group
            ),

            "table_coverage_rate": mean(
                record["table_coverage"]
                for record in group
            ),

            "column_evaluated_count": len(column_records),

            "mean_column_precision": (
                mean(
                    record["column_precision"]
                    for record in column_records
                )
                if column_records
                else None
            ),

            "mean_column_recall": (
                mean(
                    record["column_recall"]
                    for record in column_records
                )
                if column_records
                else None
            ),

            "column_coverage_rate": (
                mean(
                    record["column_coverage"]
                    for record in column_records
                )
                if column_records
                else None
            ),

            "complete_schema_coverage_rate": mean(
                record["complete_schema_coverage"]
                for record in group
            ),

            "mean_retrieved_tables": mean(
                record["retrieved_table_count"]
                for record in group
            ),

            "mean_retrieved_columns": mean(
                record["retrieved_column_count"]
                for record in group
            ),
        })

        summaries.append(summary)

    return summaries

def export_json(data, path: Path) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

def export_csv(
    records: list[dict],
    path: Path,
) -> None:

    if not records:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(records[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for record in records:
            row = {
                key: (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (list, dict))
                    else value
                )
                for key, value in record.items()
            }

            writer.writerow(row)

def export_evaluation_results(
    records: list[dict],
    output_dir: Path = OUTPUT_DIR,
) -> dict:

    base_groups = [
        "method",
        "top_k_tables",
        "top_k_columns",
    ]

    overall = aggregate_records(
        records=records,
        group_by=base_groups,
    )

    by_category = aggregate_records(
        records=records,
        group_by=[
            *base_groups,
            "category",
        ],
    )

    by_difficulty = aggregate_records(
        records=records,
        group_by=[
            *base_groups,
            "difficulty",
        ],
    )

    summary = {
        "overall": overall,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
    }

    export_json(
        records,
        output_dir / "detailed_results.json",
    )

    export_csv(
        records,
        output_dir / "detailed_results.csv",
    )

    export_json(
        summary,
        output_dir / "summary.json",
    )

    export_csv(
        overall,
        output_dir / "summary.csv",
    )

    export_csv(
        by_category,
        output_dir / "summary_by_category.csv",
    )

    export_csv(
        by_difficulty,
        output_dir / "summary_by_difficulty.csv",
    )

    return summary

def print_evaluation_summary(
    summaries: list[dict],
) -> None:

    print("\n" + "=" * 100)
    print("SCHEMA LINKING EVALUATION SUMMARY")
    print("=" * 100)

    header = (
        f"{'Method':<12}"
        f"{'K-T':>5}"
        f"{'K-C':>5}"
        f"{'T-Prec':>10}"
        f"{'T-Recall':>10}"
        f"{'MRR':>10}"
        f"{'C-Prec':>10}"
        f"{'C-Recall':>10}"
        f"{'Coverage':>10}"
    )

    print(header)
    print("-" * len(header))

    def format_metric(value):
        if value is None:
            return "N/A"

        return f"{value:.4f}"

    for item in summaries:
        print(
            f"{item['method']:<12}"
            f"{item['top_k_tables']:>5}"
            f"{item['top_k_columns']:>5}"
            f"{format_metric(item['mean_table_precision']):>10}"
            f"{format_metric(item['mean_table_recall']):>10}"
            f"{format_metric(item['mrr']):>10}"
            f"{format_metric(item['mean_column_precision']):>10}"
            f"{format_metric(item['mean_column_recall']):>10}"
            f"{format_metric(item['complete_schema_coverage_rate']):>10}"
        )

async def main():

    # Load evaluation dataset
    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    print("Evaluation dataset loaded successfully.")
    print(f"Total questions: {len(dataset)}")

    # Load enriched schema catalog
    catalog = await load_enriched_schema_catalog()

    print(f"Total schema tables: {len(catalog)}")

    # Prepare schema vector index
    documents = build_schema_documents(catalog)

    vector_index, cache_hit = (
        await load_or_build_schema_vector_index(
            documents=documents,
            batch_size=len(documents),
        )
    )

    print(f"Schema documents: {len(documents)}")
    print(f"Cache: {'HIT' if cache_hit else 'MISS'}")
    print(f"Embedding model: {vector_index['model']}")
    print(f"Dimensions: {vector_index['dimensions']}")

    # Run evaluation
    records = await evaluate_dataset(
        dataset=dataset,
        catalog=catalog,
        vector_index=vector_index,
    )

    print("\nEvaluation completed successfully.")
    print(f"Total evaluation records: {len(records)}")

    summary = export_evaluation_results(records)

    print_evaluation_summary(
        summary["overall"]
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    asyncio.run(main())