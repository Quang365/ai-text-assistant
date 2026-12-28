import asyncio
import json

import networkx as nx

from app.services.schema_service import (
    load_enriched_schema_catalog,
)

from app.services.schema_graph_service import (
    build_schema_graph,
    find_join_paths,
    expand_schema_context,
)


async def main():
    catalog = await load_enriched_schema_catalog()

    graph = build_schema_graph(catalog)

    print("Schema graph constructed successfully.")

    print(f"Graph type: {type(graph).__name__}")
    print(f"Total nodes: {graph.number_of_nodes()}")
    print(f"Total edges: {graph.number_of_edges()}")

    print(
        f"Connected components: "
        f"{nx.number_connected_components(graph)}"
    )

    print("\nForeign key relationships:")

    for _, _, attributes in graph.edges(data=True):

        source_table = attributes["source_table"]
        target_table = attributes["target_table"]

        source_columns = ", ".join(
            attributes["source_columns"]
        )

        target_columns = ", ".join(
            attributes["target_columns"]
        )

        print(
            f"- {source_table}({source_columns}) "
            f"-> {target_table}({target_columns})"
        )

    print("\nNeighbors of accounts:")

    for neighbor in sorted(graph.neighbors("accounts")):
        print(f"- {neighbor}")

    test_cases = [
        ("customers", "accounts"),
        ("customers", "transactions"),
        ("customers", "branches"),
        ("cards", "loan_payments"),
    ]

    for source, target in test_cases:

        print(f"\n{'=' * 60}")
        print(f"Join paths: {source} -> {target}")
        print("=" * 60)

        paths = find_join_paths(
            graph=graph,
            source_table=source,
            target_table=target,
        )

        print(f"Total candidate paths: {len(paths)}")

        print(json.dumps(
            paths,
            indent=2,
            ensure_ascii=False,
        ))

    print("\n" + "=" * 60)
    print("Graph-based Schema Expansion")
    print("=" * 60)

    retrieved_schema = [
        {
            "table_name": "customers",
            "matched_columns": [
                {
                    "column_name": "full_name",
                    "score": 0.8,
                }
            ],
        },
        {
            "table_name": "transactions",
            "matched_columns": [
                {
                    "column_name": "amount",
                    "score": 0.9,
                }
            ],
        },
    ]

    expansion = expand_schema_context(
        graph=graph,
        catalog=catalog,
        retrieved_schema=retrieved_schema,
    )

    print("\nSelected tables:")
    for table_name in expansion["selected_tables"]:
        print(f"- {table_name}")

    print("\nBridge tables:")
    for table_name in expansion["bridge_tables"]:
        print(f"- {table_name}")

    print("\nExpanded schema:")

    for table in expansion["expanded_schema"]:
        print(f"\nTable: {table['table_name']}")
        print(f"Bridge table: {table['is_bridge_table']}")

        for column in table["columns"]:
            marker = (
                "[ADDED]"
                if column["name"] in table["added_columns"]
                else "[RETRIEVED]"
            )

            print(
                f"  {marker} "
                f"{column['name']} "
                f"({column['data_type']})"
            )

    print("\nSelected join paths:")

    for item in expansion["join_paths"]:
        path = item["selected_path"]

        print(
            f"- {' -> '.join(path['tables'])} "
            f"({path['hop_count']} hops)"
        )

    print("\nUnresolved pairs:")
    print(expansion["unresolved_pairs"])

if __name__ == "__main__":
    asyncio.run(main())