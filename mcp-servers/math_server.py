"""A local stdio MCP server that exposes the chatbot's arithmetic capability."""

from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Math Server", log_level="WARNING")


@mcp.tool()
def calculate(first_num: float, second_num: float, operation: str) -> dict:
    """Perform one arithmetic operation: add, sub, mul, or div."""
    operations = {
        "add": lambda: first_num + second_num,
        "sub": lambda: first_num - second_num,
        "mul": lambda: first_num * second_num,
        "div": lambda: first_num / second_num,
    }

    if operation not in operations:
        return {"error": f"Unsupported operation: {operation}. Use add, sub, mul, or div."}
    if operation == "div" and second_num == 0:
        return {"error": "Division by zero is not allowed."}

    return {"result": operations[operation]()}


if __name__ == "__main__":
    mcp.run(transport="stdio")
