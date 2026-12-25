from pglast import ast, parse_sql
from pglast.enums import LimitOption
from pglast.parser import ParseError
from pglast.stream import RawStream
from pglast.visitors import Visitor


MAX_RESULT_ROWS = 100
MAX_SQL_LENGTH = 10000

ALLOWED_FUNCTIONS = {
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "round",
    "abs",
    "lower",
    "upper",
    "length",
    "concat",
    "date_trunc",
    "date_part",
    "extract",
    "to_char",
    "now",
    "row_number",
    "rank",
    "dense_rank",
}


class SQLValidationError(ValueError):
    """Raised when a SQL query violates validation rules."""


class ReadOnlySQLVisitor(Visitor):

    def visit_SelectStmt(self, ancestors, node):
        if node.intoClause is not None:
            raise SQLValidationError(
                "SELECT INTO is not allowed."
            )

        if node.lockingClause:
            raise SQLValidationError(
                "Row locking is not allowed."
            )

    def visit_CommonTableExpr(self, ancestors, node):
        if not isinstance(node.ctequery, ast.SelectStmt):
            raise SQLValidationError(
                "Only read-only CTEs are allowed."
            )

    def visit_FuncCall(self, ancestors, node):
        function_parts = [
            part.sval for part in node.funcname
        ]

        function_name = function_parts[-1]

        if function_name not in ALLOWED_FUNCTIONS:
            raise SQLValidationError(
                f"Function '{function_name}' is not allowed."
            )

        if (
            len(function_parts) > 1
            and function_parts[:-1] != ["pg_catalog"]
        ):
            raise SQLValidationError(
                "Function schema is not allowed."
            )

    def visit_RangeVar(self, ancestors, node):
        if node.schemaname not in (None, "public"):
            raise SQLValidationError(
                "Access to this schema is not allowed."
            )


def prepare_sql(sql: str) -> str:
    if not isinstance(sql, str) or not sql.strip():
        raise SQLValidationError(
            "SQL query must not be empty."
        )

    if len(sql) > MAX_SQL_LENGTH:
        raise SQLValidationError(
            "SQL query exceeds maximum length."
        )

    try:
        statements = parse_sql(sql)
    except ParseError as exc:
        raise SQLValidationError(
            "Invalid SQL syntax."
        ) from exc

    if len(statements) != 1:
        raise SQLValidationError(
            "Only one SQL statement is allowed."
        )

    statement = statements[0].stmt

    if not isinstance(statement, ast.SelectStmt):
        raise SQLValidationError(
            "Only SELECT queries are allowed."
        )

    ReadOnlySQLVisitor()(statement)

    if statement.limitOption == LimitOption.LIMIT_OPTION_WITH_TIES:
        raise SQLValidationError(
            "FETCH WITH TIES is not allowed."
        )

    row_limit = MAX_RESULT_ROWS

    if statement.limitCount is not None:
        limit = statement.limitCount

        if (
            not isinstance(limit, ast.A_Const)
            or not isinstance(limit.val, ast.Integer)
        ):
            raise SQLValidationError(
                "LIMIT must be a non-negative integer."
            )

        if limit.val.ival < 0:
            raise SQLValidationError(
                "LIMIT must be a non-negative integer."
            )

        row_limit = min(
            limit.val.ival,
            MAX_RESULT_ROWS
        )

    statement.limitCount = ast.A_Const(
        val=ast.Integer(ival=row_limit)
    )

    statement.limitOption = LimitOption.LIMIT_OPTION_COUNT

    return RawStream()(statement)