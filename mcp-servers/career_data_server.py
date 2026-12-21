"""A local stdio MCP server for public career and job-listing data."""

from collections.abc import Callable
from urllib.parse import urlparse

from ddgs import DDGS
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Career Data Server", log_level="WARNING")


def find_jobs(
    role: str,
    location: str,
    skills: list[str] | None = None,
    ddgs_factory: Callable = DDGS,
) -> dict:
    """Search public job listings. Kept separate from the MCP wrapper for tests."""
    normalized_skills = [skill.strip() for skill in (skills or []) if skill.strip()]
    skill_terms = " ".join(normalized_skills[:8])
    search_query = f"{role} jobs in {location} {skill_terms}".strip()

    try:
        results = ddgs_factory().text(search_query, max_results=8)
        listings = [
            {
                "title": result.get("title", ""),
                "url": result.get("href", ""),
                "snippet": result.get("body", ""),
                "source": urlparse(result.get("href", "")).netloc,
            }
            for result in results
        ]
    except Exception as error:
        return {"error": f"Job search failed: {error}", "query": search_query}

    return {
        "query": search_query,
        "role": role,
        "location": location,
        "skills": normalized_skills,
        "listings": listings,
        "note": "Results are public web matches. Verify each listing's requirements and application status on its source page.",
    }


@mcp.tool()
def search_jobs(role: str, location: str, skills: list[str] | None = None) -> dict:
    """Search public job listings by role, location, and optional skills."""
    return find_jobs(role, location, skills)


if __name__ == "__main__":
    mcp.run(transport="stdio")
