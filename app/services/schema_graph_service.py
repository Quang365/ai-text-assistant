import networkx as nx

from itertools import combinations

DEFAULT_MAX_HOPS = 4
DEFAULT_MAX_PATHS = 5

def build_schema_graph(
    catalog: dict,
) -> nx.MultiGraph:

    graph = nx.MultiGraph()

    graph.add_nodes_from(catalog.keys())

    for table_name, table in catalog.items():

        for foreign_key in table.get("foreign_keys", []):

            referenced_table = foreign_key["referenced_table"]

            if referenced_table not in catalog:
                continue

            graph.add_edge(
                table_name,
                referenced_table,
                source_table=table_name,
                source_columns=foreign_key["columns"],
                target_table=referenced_table,
                target_columns=foreign_key["referenced_columns"],
            )

    return graph

def find_join_paths(
    graph: nx.MultiGraph,
    source_table: str,
    target_table: str,
    max_hops: int = DEFAULT_MAX_HOPS,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> list[dict]:

    if max_hops < 1 or max_paths < 1:
        raise ValueError(
            "Path limits must be positive."
        )

    if source_table not in graph:
        raise ValueError(
            f"Unknown source table: {source_table}"
        )

    if target_table not in graph:
        raise ValueError(
            f"Unknown target table: {target_table}"
        )

    # Convert MultiGraph to a simple graph for pathfinding
    simple_graph = nx.Graph(graph)

    results = []

    try:
        candidate_paths = nx.shortest_simple_paths(
            simple_graph,
            source=source_table,
            target=target_table,
        )

        for path in candidate_paths:
            hop_count = len(path) - 1

            if hop_count > max_hops:
                break

            join_steps = []

            for left_table, right_table in zip(
                path[:-1],
                path[1:],
                strict=True,
            ):
                edge_data = graph.get_edge_data(
                    left_table,
                    right_table,
                )

                relationships = [
                    {
                        "source_table": edge["source_table"],
                        "source_columns": list(
                            edge["source_columns"]
                        ),
                        "target_table": edge["target_table"],
                        "target_columns": list(
                            edge["target_columns"]
                        ),
                    }
                    for edge in edge_data.values()
                ]

                join_steps.append({
                    "from_table": left_table,
                    "to_table": right_table,
                    "relationships": relationships,
                })

            results.append({
                "tables": path,
                "hop_count": hop_count,
                "bridge_tables": path[1:-1],
                "join_steps": join_steps,
            })

            if len(results) >= max_paths:
                break

    except nx.NetworkXNoPath:
        return []

    return results

def expand_schema_context(
    graph: nx.MultiGraph,
    catalog: dict,
    retrieved_schema: list[dict],
    max_hops: int = DEFAULT_MAX_HOPS,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> dict:
    """Expand retrieved schema using foreign key relationships."""

    if max_hops < 1 or max_paths < 1:
        raise ValueError("Path limits must be positive.")

    selected_tables = list(dict.fromkeys(
        item["table_name"]
        for item in retrieved_schema
    ))

    selected_table_set = set(selected_tables)

    expanded_columns = {}
    original_columns = {}

    for item in retrieved_schema:
        table_name = item["table_name"]

        if table_name not in catalog or table_name not in graph:
            raise ValueError(f"Unknown table: {table_name}")

        column_names = {
            column["column_name"]
            for column in item.get("matched_columns", [])
        }

        original_columns.setdefault(
            table_name, set()
        ).update(column_names)

        expanded_columns.setdefault(
            table_name, set()
        ).update(column_names)

    bridge_tables = set()
    join_paths = []
    unresolved_pairs = []

    # Discover paths between selected tables
    for source_table, target_table in combinations(
        selected_tables, 2
    ):
        paths = find_join_paths(
            graph=graph,
            source_table=source_table,
            target_table=target_table,
            max_hops=max_hops,
            max_paths=max_paths,
        )

        if not paths:
            unresolved_pairs.append({
                "source_table": source_table,
                "target_table": target_table,
            })
            continue

        # Prefer shorter paths with fewer additional tables
        selected_path = min(
            paths,
            key=lambda path: (
                path["hop_count"],
                len(
                    set(path["bridge_tables"])
                    - selected_table_set
                ),
                tuple(path["tables"]),
            ),
        )

        join_paths.append({
            "source_table": source_table,
            "target_table": target_table,
            "selected_path": selected_path,
            "candidate_paths": paths,
        })

        # Discover missing bridge tables
        for table_name in selected_path["bridge_tables"]:
            if table_name not in selected_table_set:
                bridge_tables.add(table_name)

            expanded_columns.setdefault(table_name, set())

        # Include columns required by foreign key relationships
        for step in selected_path["join_steps"]:
            for relationship in step["relationships"]:
                source = relationship["source_table"]
                target = relationship["target_table"]

                expanded_columns.setdefault(
                    source, set()
                ).update(
                    relationship["source_columns"]
                )

                expanded_columns.setdefault(
                    target, set()
                ).update(
                    relationship["target_columns"]
                )

    # Construct expanded schema using catalog metadata
    expanded_schema = []

    for table_name, column_names in expanded_columns.items():
        table = catalog[table_name]

        added_columns = (
            column_names
            - original_columns.get(table_name, set())
        )

        columns = [
            dict(column)
            for column in table.get("columns", [])
            if column["name"] in column_names
        ]

        expanded_schema.append({
            "table_name": table_name,
            "description": table.get("description"),
            "is_bridge_table": table_name in bridge_tables,
            "columns": columns,
            "added_columns": sorted(added_columns),
        })

    return {
        "selected_tables": selected_tables,
        "bridge_tables": sorted(bridge_tables),
        "expanded_schema": expanded_schema,
        "join_paths": join_paths,
        "unresolved_pairs": unresolved_pairs,
    }