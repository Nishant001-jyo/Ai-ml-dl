"""Data Agent — answers questions about the company sales dataset using a
SAFE, whitelisted query tool (fixed aggregate operations only, never
arbitrary code execution), grounding every numeric claim in real pandas
computation instead of letting the LLM guess numbers."""
import os

import pandas as pd

MODEL = "claude-sonnet-5"
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "sales_data.csv")
_DF = pd.read_csv(DATA_PATH)

SYSTEM = f"""You are a Data Agent with access to a sales dataset via the
query_sales_data tool. Columns: {list(_DF.columns)}. Regions: {sorted(_DF['region'].unique())}.
Products: {sorted(_DF['product'].unique())}. ALWAYS use the tool to get real
numbers — never guess or estimate a figure yourself."""


def query_sales_data(operation: str, column: str = "revenue", group_by: str = None, n: int = 5) -> str:
    df = _DF
    try:
        if operation == "sum":
            return str(round(df[column].sum(), 2))
        if operation == "mean":
            return str(round(df[column].mean(), 2))
        if operation == "count":
            return str(len(df))
        if operation == "groupby_sum" and group_by:
            result = df.groupby(group_by)[column].sum().round(2).to_dict()
            return str(result)
        if operation == "top_n" and group_by:
            result = df.groupby(group_by)[column].sum().round(2).sort_values(ascending=False).head(n)
            return str(result.to_dict())
        return f"Unsupported operation '{operation}' or missing group_by."
    except Exception as e:
        return f"Query error: {e}"


TOOLS = [{
    "name": "query_sales_data",
    "description": "Run a safe aggregate query on the sales dataset.",
    "input_schema": {
        "type": "object",
        "properties": {
            "operation": {"type": "string", "enum": ["sum", "mean", "count", "groupby_sum", "top_n"]},
            "column": {"type": "string", "enum": ["revenue", "units"]},
            "group_by": {"type": "string", "enum": ["region", "product"]},
            "n": {"type": "integer"},
        },
        "required": ["operation"],
    },
}]


def run(client, request, max_turns=4):
    if client is None:
        return (f"[offline mode] Example query -> top regions by revenue:\n"
                 f"{query_sales_data('top_n', 'revenue', 'region', 4)}")

    messages = [{"role": "user", "content": request}]
    for _ in range(max_turns):
        resp = client.messages.create(model=MODEL, max_tokens=500, system=SYSTEM,
                                       tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            return "".join(b.text for b in resp.content if b.type == "text")
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                 "content": query_sales_data(**block.input)})
        messages.append({"role": "user", "content": results})
    return "[Data agent ran out of turns]"
