from mcp.server.fastmcp import FastMCP

mcp = FastMCP("personal-ai-assistant")

@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@mcp.tool()
def analyze_text(text: str) -> dict[str, int]:
    """Return text statistics."""
    return {"characters": len(text), "words": len(text.split())}

@mcp.resource("project://description")
def project_description() -> str:
    return "Personal AI Assistant"

@mcp.prompt()
def review_code(code: str) -> str:
    return f"Review the following code:\n{code}"

if __name__ == "__main__":
    mcp.run(transport="stdio")
