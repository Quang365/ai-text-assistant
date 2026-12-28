from copy import deepcopy

import networkx as nx
import pytest

from app.services.schema_graph_service import (
    build_schema_graph,
    find_join_paths,
    expand_schema_context,
)


@pytest.fixture
def catalog():
    return {
        "customers": {
            "columns": [
                {
                    "name": "customer_id",
                    "data_type": "integer",
                },
                {
                    "name": "full_name",
                    "data_type": "varchar",
                },
            ],
            "foreign_keys": [],
        },

        "accounts": {
            "columns": [
                {
                    "name": "account_id",
                    "data_type": "integer",
                },
                {
                    "name": "customer_id",
                    "data_type": "integer",
                },
                {
                    "name": "balance",
                    "data_type": "numeric",
                },
            ],
            "foreign_keys": [
                {
                    "columns": ["customer_id"],
                    "referenced_table": "customers",
                    "referenced_columns": ["customer_id"],
                },
            ],
        },

        "transactions": {
            "columns": [
                {
                    "name": "transaction_id",
                    "data_type": "integer",
                },
                {
                    "name": "account_id",
                    "data_type": "integer",
                },
                {
                    "name": "amount",
                    "data_type": "numeric",
                },
            ],
            "foreign_keys": [
                {
                    "columns": ["account_id"],
                    "referenced_table": "accounts",
                    "referenced_columns": ["account_id"],
                },
            ],
        },

        "employees": {
            "columns": [
                {
                    "name": "employee_id",
                    "data_type": "integer",
                },
            ],
            "foreign_keys": [],
        },
    }


@pytest.fixture
def graph(catalog):
    return build_schema_graph(catalog)

def test_build_schema_graph(graph):
    assert isinstance(graph, nx.MultiGraph)

    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 2

    assert graph.has_edge("customers", "accounts")
    assert graph.has_edge("accounts", "transactions")

    assert nx.number_connected_components(graph) == 2


def test_foreign_key_metadata(graph):
    edges = graph.get_edge_data(
        "customers",
        "accounts",
    )

    relationship = next(iter(edges.values()))

    assert relationship["source_table"] == "accounts"
    assert relationship["source_columns"] == ["customer_id"]

    assert relationship["target_table"] == "customers"
    assert relationship["target_columns"] == ["customer_id"]


def test_parallel_foreign_keys(catalog):
    catalog["accounts"]["foreign_keys"].append({
        "columns": ["secondary_customer_id"],
        "referenced_table": "customers",
        "referenced_columns": ["customer_id"],
    })

    graph = build_schema_graph(catalog)

    assert graph.number_of_edges(
        "accounts", "customers"
    ) == 2

    paths = find_join_paths(
        graph,
        "customers",
        "accounts",
    )

    assert len(paths) == 1

    relationships = paths[0]["join_steps"][0][
        "relationships"
    ]

    assert len(relationships) == 2

def test_direct_join_path(graph):
    paths = find_join_paths(
        graph,
        "customers",
        "accounts",
    )

    assert len(paths) == 1

    assert paths[0]["tables"] == [
        "customers",
        "accounts",
    ]

    assert paths[0]["hop_count"] == 1
    assert paths[0]["bridge_tables"] == []


def test_indirect_join_path(graph):
    paths = find_join_paths(
        graph,
        "customers",
        "transactions",
    )

    assert len(paths) == 1

    assert paths[0]["tables"] == [
        "customers",
        "accounts",
        "transactions",
    ]

    assert paths[0]["hop_count"] == 2

    assert paths[0]["bridge_tables"] == [
        "accounts"
    ]


def test_disconnected_tables(graph):
    paths = find_join_paths(
        graph,
        "customers",
        "employees",
    )

    assert paths == []


def test_max_hops(graph):
    paths = find_join_paths(
        graph,
        "customers",
        "transactions",
        max_hops=1,
    )

    assert paths == []


def test_unknown_table(graph):
    with pytest.raises(ValueError):
        find_join_paths(
            graph,
            "customers",
            "unknown_table",
        )


def test_max_paths(graph):
    graph.add_edge(
        "customers",
        "transactions",
        source_table="transactions",
        source_columns=["customer_id"],
        target_table="customers",
        target_columns=["customer_id"],
    )

    paths = find_join_paths(
        graph,
        "customers",
        "transactions",
        max_paths=1,
    )

    assert len(paths) == 1
    assert paths[0]["hop_count"] == 1


@pytest.mark.parametrize(
    "max_hops, max_paths",
    [
        (0, 5),
        (4, 0),
        (-1, 5),
    ],
)
def test_invalid_path_limits(
    graph,
    max_hops,
    max_paths,
):
    with pytest.raises(ValueError):
        find_join_paths(
            graph,
            "customers",
            "accounts",
            max_hops=max_hops,
            max_paths=max_paths,
        )

def test_expand_bridge_table(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "full_name"},
            ],
        },
        {
            "table_name": "transactions",
            "matched_columns": [
                {"column_name": "amount"},
            ],
        },
    ]

    result = expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    assert result["bridge_tables"] == ["accounts"]

    tables = {
        table["table_name"]: table
        for table in result["expanded_schema"]
    }

    assert set(tables) == {
        "customers",
        "accounts",
        "transactions",
    }

    assert tables["accounts"]["is_bridge_table"] is True

    assert set(tables["accounts"]["added_columns"]) == {
        "account_id",
        "customer_id",
    }

    assert tables["customers"]["added_columns"] == [
        "customer_id"
    ]

    assert tables["transactions"]["added_columns"] == [
        "account_id"
    ]


def test_expand_direct_relationship(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "full_name"},
            ],
        },
        {
            "table_name": "accounts",
            "matched_columns": [
                {"column_name": "balance"},
            ],
        },
    ]

    result = expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    assert result["bridge_tables"] == []

    assert len(result["expanded_schema"]) == 2

    tables = {
        table["table_name"]: table
        for table in result["expanded_schema"]
    }

    assert "customer_id" in tables["customers"]["added_columns"]
    assert "customer_id" in tables["accounts"]["added_columns"]


def test_expand_single_table(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "full_name"},
            ],
        },
    ]

    result = expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    assert result["bridge_tables"] == []
    assert result["join_paths"] == []

    assert len(result["expanded_schema"]) == 1
    assert result["expanded_schema"][0]["added_columns"] == []

    assert [
        column["name"]
        for column in result["expanded_schema"][0]["columns"]
    ] == ["full_name"]


def test_expand_empty_schema(graph, catalog):
    result = expand_schema_context(
        graph,
        catalog,
        [],
    )

    assert result["selected_tables"] == []
    assert result["bridge_tables"] == []
    assert result["expanded_schema"] == []
    assert result["join_paths"] == []


def test_expand_disconnected_tables(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [],
        },
        {
            "table_name": "employees",
            "matched_columns": [],
        },
    ]

    result = expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    assert result["bridge_tables"] == []

    assert result["unresolved_pairs"] == [
        {
            "source_table": "customers",
            "target_table": "employees",
        },
    ]


def test_expansion_preserves_input(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "full_name"},
            ],
        },
        {
            "table_name": "transactions",
            "matched_columns": [
                {"column_name": "amount"},
            ],
        },
    ]

    original_schema = deepcopy(retrieved_schema)
    original_catalog = deepcopy(catalog)

    original_edges = graph.number_of_edges()

    expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    assert retrieved_schema == original_schema
    assert catalog == original_catalog
    assert graph.number_of_edges() == original_edges


def test_join_columns_not_duplicated(graph, catalog):
    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {"column_name": "customer_id"},
            ],
        },
        {
            "table_name": "accounts",
            "matched_columns": [
                {"column_name": "customer_id"},
            ],
        },
    ]

    result = expand_schema_context(
        graph,
        catalog,
        retrieved_schema,
    )

    for table in result["expanded_schema"]:
        assert table["added_columns"] == []

        column_names = [
            column["name"]
            for column in table["columns"]
        ]

        assert len(column_names) == len(set(column_names))