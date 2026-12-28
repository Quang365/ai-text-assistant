import pytest

from scripts.schema_linking_eval import (
    evaluate_tables,
    evaluate_columns,
    evaluate_retrieval,
    aggregate_records,
    export_evaluation_results,
)

def test_evaluate_tables():
    result = evaluate_tables(
        retrieved_tables=[
            "accounts",
            "customers",
            "loans",
        ],
        relevant_tables=[
            "customers",
            "loans",
        ],
        top_k=3,
    )

    assert result["table_precision"] == pytest.approx(2 / 3)
    assert result["table_recall"] == 1.0
    assert result["table_reciprocal_rank"] == 0.5
    assert result["table_coverage"] is True

def test_evaluate_tables_no_match():
    result = evaluate_tables(
        retrieved_tables=["cards", "branches"],
        relevant_tables=["loans"],
        top_k=2,
    )

    assert result["table_precision"] == 0.0
    assert result["table_recall"] == 0.0
    assert result["table_reciprocal_rank"] == 0.0
    assert result["table_coverage"] is False

def test_evaluate_columns():
    result = evaluate_columns(
        retrieved_columns=[
            "customers.full_name",
            "customers.customer_id",
            "accounts.balance",
        ],
        relevant_columns=[
            "customers.full_name",
            "customers.customer_type",
        ],
    )

    assert result["column_precision"] == pytest.approx(1 / 3)
    assert result["column_recall"] == 0.5
    assert result["column_coverage"] is False

def test_evaluate_columns_not_applicable():
    result = evaluate_columns(
        retrieved_columns=[
            "customers.customer_id"
        ],
        relevant_columns=[],
    )

    assert result["column_precision"] is None
    assert result["column_recall"] is None
    assert result["column_coverage"] is True

def test_evaluate_columns_different_tables():
    result = evaluate_columns(
        retrieved_columns=[
            "accounts.customer_id"
        ],
        relevant_columns=[
            "customers.customer_id"
        ],
    )

    assert result["column_precision"] == 0.0
    assert result["column_recall"] == 0.0
    assert result["column_coverage"] is False

def test_evaluate_retrieval_complete_coverage():
    results = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "customer_id"},
                {"column_name": "full_name"},
            ],
        }
    ]

    metrics = evaluate_retrieval(
        results=results,
        relevant_tables=["customers"],
        relevant_columns=[
            "customers.customer_id",
            "customers.full_name",
        ],
        top_k_tables=1,
        top_k_columns=2,
    )

    assert metrics["complete_schema_coverage"] is True
    assert metrics["table_recall"] == 1.0
    assert metrics["column_recall"] == 1.0
    assert metrics["retrieved_column_count"] == 2

def test_evaluate_retrieval_column_truncation():
    results = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "customer_id"},
                {"column_name": "full_name"},
            ],
        }
    ]

    metrics = evaluate_retrieval(
        results=results,
        relevant_tables=["customers"],
        relevant_columns=[
            "customers.customer_id",
            "customers.full_name",
        ],
        top_k_tables=1,
        top_k_columns=1,
    )

    assert metrics["table_coverage"] is True
    assert metrics["column_recall"] == 0.5
    assert metrics["complete_schema_coverage"] is False

@pytest.fixture
def evaluation_records():
    return [
        {
            "method": "semantic",
            "top_k_tables": 1,
            "top_k_columns": 3,
            "category": "single_table",
            "difficulty": "easy",

            "table_precision": 1.0,
            "table_recall": 1.0,
            "table_reciprocal_rank": 1.0,
            "table_coverage": True,

            "column_precision": None,
            "column_recall": None,
            "column_coverage": True,

            "complete_schema_coverage": True,
            "retrieved_table_count": 1,
            "retrieved_column_count": 3,
        },
        {
            "method": "semantic",
            "top_k_tables": 1,
            "top_k_columns": 3,
            "category": "single_table",
            "difficulty": "easy",

            "table_precision": 1.0,
            "table_recall": 1.0,
            "table_reciprocal_rank": 1.0,
            "table_coverage": True,

            "column_precision": 0.5,
            "column_recall": 0.5,
            "column_coverage": False,

            "complete_schema_coverage": False,
            "retrieved_table_count": 1,
            "retrieved_column_count": 2,
        },
    ]

def test_aggregate_records(evaluation_records):
    summaries = aggregate_records(
        records=evaluation_records,
        group_by=[
            "method",
            "top_k_tables",
            "top_k_columns",
        ],
    )

    assert len(summaries) == 1

    summary = summaries[0]

    assert summary["question_count"] == 2
    assert summary["mean_table_recall"] == 1.0
    assert summary["mrr"] == 1.0

    assert summary["column_evaluated_count"] == 1
    assert summary["mean_column_precision"] == 0.5
    assert summary["mean_column_recall"] == 0.5

    assert summary["complete_schema_coverage_rate"] == 0.5
    assert summary["mean_retrieved_columns"] == 2.5

def test_export_evaluation_results(
    tmp_path,
    evaluation_records,
):
    summary = export_evaluation_results(
        records=evaluation_records,
        output_dir=tmp_path,
    )

    expected_files = [
        "detailed_results.json",
        "detailed_results.csv",
        "summary.json",
        "summary.csv",
        "summary_by_category.csv",
        "summary_by_difficulty.csv",
    ]

    for filename in expected_files:
        assert (tmp_path / filename).exists()

    assert len(summary["overall"]) == 1