import asyncio
import importlib.util
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATH_SERVER = PROJECT_ROOT / "mcp-servers" / "math_server.py"
WEATHER_SERVER = PROJECT_ROOT / "mcp-servers" / "weather_server.py"
FINANCE_SERVER = PROJECT_ROOT / "mcp-servers" / "finance_server.py"
WEB_RESEARCH_SERVER = PROJECT_ROOT / "mcp-servers" / "web_research_server.py"
CAREER_DATA_SERVER = PROJECT_ROOT / "mcp-servers" / "career_data_server.py"


async def _load_and_call_math_tool():
    client = MultiServerMCPClient(
        {
            "math": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(MATH_SERVER)],
            }
        }
    )
    tools = await client.get_tools()
    calculate = next(tool for tool in tools if tool.name == "calculate")
    response = await calculate.ainvoke(
        {"first_num": 7, "second_num": 5, "operation": "mul"}
    )
    return [tool.name for tool in tools], str(response)


def test_math_server_is_discoverable_and_calculates():
    tool_names, response = asyncio.run(_load_and_call_math_tool())

    assert tool_names == ["calculate"]
    assert "35" in response


def test_weather_server_formats_open_meteo_response_without_network():
    spec = importlib.util.spec_from_file_location("weather_server", WEATHER_SERVER)
    weather_server = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(weather_server)

    payloads = iter(
        [
            {
                "results": [
                    {
                        "name": "Delhi",
                        "admin1": "Delhi",
                        "country": "India",
                        "latitude": 28.61,
                        "longitude": 77.21,
                    }
                ]
            },
            {
                "current": {
                    "time": "2026-09-22T12:00",
                    "temperature_2m": 31.0,
                    "apparent_temperature": 34.0,
                    "relative_humidity_2m": 58,
                    "weather_code": 2,
                    "wind_speed_10m": 12.0,
                },
                "daily": {
                    "time": ["2026-09-22"],
                    "weather_code": [3],
                    "temperature_2m_min": [25.0],
                    "temperature_2m_max": [33.0],
                    "precipitation_probability_max": [20],
                },
            },
        ]
    )

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return next(payloads)

    def fake_get(*args, **kwargs):
        return FakeResponse()

    result = weather_server.fetch_weather("Delhi", request_get=fake_get)
    assert result["location"] == "Delhi, Delhi, India"
    assert result["condition"] == "Partly cloudy"
    assert result["today"]["max_celsius"] == 33.0


def test_finance_server_formats_stock_quote_without_network():
    spec = importlib.util.spec_from_file_location("finance_server", FINANCE_SERVER)
    finance_server = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(finance_server)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "Global Quote": {
                    "01. symbol": "AAPL",
                    "05. price": "250.10",
                    "07. latest trading day": "2026-09-22",
                    "10. change percent": "1.20%",
                }
            }

    def fake_get(*args, **kwargs):
        return FakeResponse()

    result = finance_server.fetch_stock_price(
        "aapl", api_key="test-key", request_get=fake_get
    )
    assert result["symbol"] == "AAPL"
    assert result["price"] == "250.10"
    assert result["source"] == "Alpha Vantage GLOBAL_QUOTE"


def test_web_research_server_searches_and_blocks_private_urls_without_network():
    spec = importlib.util.spec_from_file_location("web_research_server", WEB_RESEARCH_SERVER)
    web_research_server = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(web_research_server)

    class FakeDDGS:
        def text(self, query, max_results):
            assert query == "LangGraph"
            assert max_results == 5
            return [{"title": "LangGraph", "href": "https://example.com", "body": "Graph docs"}]

    results = web_research_server.search_web("LangGraph", ddgs_factory=FakeDDGS)
    assert results == [
        {"title": "LangGraph", "url": "https://example.com", "snippet": "Graph docs"}
    ]

    blocked = web_research_server.fetch_public_page("http://127.0.0.1")
    assert blocked["error"] == "Private or local network addresses cannot be fetched."


def test_career_data_server_formats_public_job_listings_without_network():
    spec = importlib.util.spec_from_file_location("career_data_server", CAREER_DATA_SERVER)
    career_data_server = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(career_data_server)

    class FakeDDGS:
        def text(self, query, max_results):
            assert query == "Python Developer jobs in Bengaluru Python FastAPI"
            assert max_results == 8
            return [
                {
                    "title": "Python Developer",
                    "href": "https://jobs.example.com/python-developer",
                    "body": "Build APIs with FastAPI.",
                }
            ]

    result = career_data_server.find_jobs(
        "Python Developer",
        "Bengaluru",
        ["Python", "FastAPI"],
        ddgs_factory=FakeDDGS,
    )
    assert result["skills"] == ["Python", "FastAPI"]
    assert result["listings"][0]["source"] == "jobs.example.com"


def test_backend_uses_mcp_tools_instead_of_local_math_weather_stock_web_and_job_tools():
    import langgraph_backend

    tool_names = [tool.name for tool in langgraph_backend.tools]
    assert "calculate" in tool_names
    assert "calculator" not in tool_names
    assert "get_weather" in tool_names
    assert "get_stock_price" in tool_names
    assert "web_search" in tool_names
    assert "fetch_web_page" in tool_names
    assert "search_jobs" in tool_names


def test_finance_server_receives_its_api_key_without_an_env_file():
    import langgraph_backend

    # MCP starts servers with a minimal environment, so the key must be passed on.
    assert "ALPHA_VANTAGE_API_KEY" in langgraph_backend._MCP_SERVER_CONFIGS["finance"]["env"]


def test_mcp_startup_isolates_a_failed_server_from_healthy_servers():
    import langgraph_backend

    class FakeTool:
        def __init__(self, name):
            self.name = name

    class HealthyClient:
        async def get_tools(self):
            return [FakeTool("calculate")]

    class FailingClient:
        async def get_tools(self):
            raise RuntimeError("server did not start")

    tools, status = asyncio.run(
        langgraph_backend._load_mcp_tools_from_clients(
            {"math": HealthyClient(), "weather": FailingClient()}
        )
    )

    assert [tool.name for tool in tools] == ["calculate"]
    assert status["math"] == {
        "status": "available",
        "tools": ["calculate"],
        "error": None,
    }
    assert status["weather"]["status"] == "unavailable"
    assert "RuntimeError: server did not start" == status["weather"]["error"]


def test_spotify_mcp_config_requires_both_oauth_credentials_and_filters_tools():
    import langgraph_backend

    assert langgraph_backend._spotify_connection_config(None, None, None) is None

    config = langgraph_backend._spotify_connection_config(
        "test-client-id",
        "test-client-secret",
        "http://127.0.0.1:8888/callback",
    )
    assert config is not None
    assert config["transport"] == "stdio"
    assert config["env"]["SPOTIFY_REDIRECT_URI"] == "http://127.0.0.1:8888/callback"
    assert config["env"]["SPOTIFY_MCP_TRANSPORT"] == "stdio"

    class FakeTool:
        def __init__(self, name):
            self.name = name

    selected = langgraph_backend._filter_mcp_tools(
        "spotify", [FakeTool("play"), FakeTool("create_playlist"), FakeTool("get_my_top_items")]
    )
    assert [tool.name for tool in selected] == ["play", "get_my_top_items"]
