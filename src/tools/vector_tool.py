"""search_retention_docs - owner: Yustina 1. See project.docx section 5.
Must never raise: always return {"status": "ok", ...} or {"status": "error", "error_code": ..., "message": ...}."""


def search_retention_docs(query: str, k: int = 4) -> dict:
    return {"status": "error", "error_code": "TOOL_ERROR", "message": "not implemented yet"}
