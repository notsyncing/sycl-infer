import sys

from sycl_infer_ui.config import MCPServerConfig
from sycl_infer_ui.tools.mcp_tools import MCPManager

SERVER = """
from mcp.server.mcpserver import MCPServer

srv = MCPServer("fake")

@srv.tool()
def add(a: int, b: int) -> int:
    \"\"\"Add two numbers.\"\"\"
    return a + b

srv.run("stdio")
"""


async def test_stdio_mcp_lists_and_calls(tmp_path):
    script = tmp_path / "mcp_server.py"
    script.write_text(SERVER, encoding="utf-8")
    cfg = MCPServerConfig(name="fake", transport="stdio", command=sys.executable,
                          args=[str(script)])
    mgr = MCPManager([cfg], startup_timeout_s=30, call_timeout_s=15)
    await mgr.start()
    try:
        status = mgr.status()[0]
        assert status["status"] == "ready", status
        specs = mgr.specs()
        assert len(specs) == 1
        name = specs[0]["name"]
        assert name.startswith("mcp__fake__")
        res = await mgr.call(name, {"a": 2, "b": 3})
        assert "5" in res["content"]
    finally:
        await mgr.close()
