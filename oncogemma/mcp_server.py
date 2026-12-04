"""
OncoGemma-MCP Server (JSON-RPC 2.0 over stdio — Model Context Protocol v2024-11-05).

Allows MedGemma 2 (or any MCP-capable host such as LangGraph, Antigravity, or Claude)
to call HL7 FHIR R4 patient bundles, Python TME risk calculators, CellGemma-E4B
single-cell drug/cytokine simulators, ChEMBL/PDB/NCG evidence, and safety guardrails.

Usage:
    python -m oncogemma.mcp_server
"""
import inspect
import json
import sys
from typing import Any, Dict

from .tools import ONCOGEMMA_TOOLS, TOOL_REGISTRY


def _build_tool_schemas():
    schemas = []
    for fn in ONCOGEMMA_TOOLS:
        sig = inspect.signature(fn)
        props = {}
        req = []
        for pname, param in sig.parameters.items():
            props[pname] = {"type": "string", "description": f"Parameter '{pname}'"}
            if param.default is inspect.Parameter.empty:
                req.append(pname)
        schemas.append(
            {
                "name": fn.__name__,
                "description": (fn.__doc__ or "").strip(),
                "inputSchema": {
                    "type": "object",
                    "properties": props,
                    "required": req,
                },
            }
        )
    return schemas


def handle_rpc(msg: Dict[str, Any]) -> Dict[str, Any]:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "oncogemma-mcp", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": _build_tool_schemas()},
        }
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name not in TOOL_REGISTRY:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            text_out = TOOL_REGISTRY[name](**args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text_out}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"error": str(exc)})}], "isError": True},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Unsupported method: {method}"},
    }


def main():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            if "id" not in msg:
                # Notification (e.g. notifications/initialized)
                continue
            resp = handle_rpc(msg)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
