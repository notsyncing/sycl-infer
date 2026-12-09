from sycl_infer_ui.config import PythonToolConfig
from sycl_infer_ui.tools.python_tools import PythonToolProvider

SCRIPT = """
from sycl_infer_ui.plugin import tool, main

@tool(name="add", description="add numbers", parameters={
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
})
def add(args, ctx):
    return {"content": str(args["a"] + args["b"]), "structured": {"sum": args["a"] + args["b"]}}

@tool(name="fail", description="always fails")
def fail(args, ctx):
    raise RuntimeError("boom")

if __name__ == "__main__":
    main()
"""


async def test_discover_and_execute(tmp_path):
    path = tmp_path / "tools.py"
    path.write_text(SCRIPT, encoding="utf-8")
    p = PythonToolProvider([PythonToolConfig(name="t", path=str(path))])
    await p.discover()
    assert p.names() == ["add", "fail"]
    specs = {s["name"]: s for s in p.specs()}
    assert specs["add"]["parameters"]["required"] == ["a", "b"]

    res = await p.execute("add", {"a": 2, "b": 3})
    assert res["content"] == "5"
    assert res["structured"] == {"sum": 5}
