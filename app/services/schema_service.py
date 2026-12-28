import json

from copy import deepcopy
from pathlib import Path

from app.services.mcp_service import (
    create_http_mcp_session,
    call_tool,
    normalize_tool_result,
    MCP_TEXT_TO_SQL_URL,
)

from app.services.exceptions import MCPError

SCHEMA_METADATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "metadata"
    / "banking_schema_metadata.json"
)

def normalize_column(column: dict) -> dict:
    return {
        "name": column["column_name"],
        "data_type": column["data_type"],
        "nullable": not column["is_not_nullable"],
        "description": column.get("column_comment")
    }


def normalize_table(record: dict) -> dict:
    details = record["object_details"]

    columns = [
        normalize_column(column)
        for column in details["columns"]
    ]

    primary_key = []
    foreign_keys = []
    check_constraints = []

    for constraint in details.get("constraints", []):
        constraint_type = constraint["constraint_type"]

        if constraint_type == "PRIMARY KEY":
            primary_key = constraint["constraint_columns"]

        elif constraint_type == "FOREIGN KEY":
            foreign_keys.append({
                "columns": constraint[
                    "constraint_columns"
                ],
                "referenced_table": constraint[
                    "foreign_key_referenced_table"
                ],
                "referenced_columns": constraint[
                    "foreign_key_referenced_columns"
                ]
            })

        elif constraint_type == "CHECK":
            check_constraints.append(
                constraint["constraint_definition"]
            )

    return {
        "schema_name": record["schema_name"],
        "table_name": record["object_name"],
        "description": details.get("comment"),
        "columns": columns,
        "primary_key": primary_key,
        "foreign_keys": foreign_keys,
        "check_constraints": check_constraints
    }


def build_schema_catalog(records: list) -> dict:
    catalog = {}

    for record in records:
        if record["schema_name"] != "public":
            continue

        if record["object_details"]["object_type"] != "TABLE":
            continue

        table = normalize_table(record)

        catalog[table["table_name"]] = table

    return catalog


async def load_schema_catalog() -> dict:
    async with create_http_mcp_session(
        MCP_TEXT_TO_SQL_URL
    ) as session:

        result = await call_tool(
            session,
            "list_tables",
            {
                "output_format": "detailed"
            }
        )

        if result.is_error:
            raise MCPError(
                "Failed to retrieve database schema."
            )

        records = normalize_tool_result(result)

        if isinstance(records, dict):
            records = [records]

        if not isinstance(records, list):
            raise MCPError(
                "Invalid database schema response."
            )

        catalog = build_schema_catalog(records)

        if not catalog:
            raise MCPError(
                "No database tables found."
            )

        return catalog

def load_business_metadata() -> dict:
    with open(
        SCHEMA_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)

def enrich_schema_catalog(
    catalog: dict,
    metadata: dict
) -> dict:

    enriched_catalog = deepcopy(catalog)

    for table_name, table in enriched_catalog.items():
        table_metadata = metadata.get(
            table_name,
            {}
        )

        table["description"] = (
            table.get("description")
            or table_metadata.get("description")
        )

        table["synonyms"] = table_metadata.get(
            "synonyms",
            []
        )

        column_metadata = table_metadata.get(
            "columns",
            {}
        )

        for column in table["columns"]:
            column_name = column["name"]

            business_column = column_metadata.get(
                column_name,
                {}
            )

            column["description"] = (
                column.get("description")
                or business_column.get("description")
            )

            column["synonyms"] = business_column.get(
                "synonyms",
                []
            )

    return enriched_catalog

async def load_enriched_schema_catalog() -> dict:
    catalog = await load_schema_catalog()

    metadata = load_business_metadata()

    return enrich_schema_catalog(
        catalog,
        metadata
    )