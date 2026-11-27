"""query_graph - owner: Yustina 2. See project.docx section 5.
Must never raise: always return {"status": "ok", ...} or {"status": "error", "error_code": ..., "message": ...}."""


def query_graph(query_type: str, name: str) -> dict:
    return {"status": "error", "error_code": "TOOL_ERROR", "message": "not implemented yet"}
