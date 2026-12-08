"""Typed domain exceptions.

Services raise these; the API maps them to HTTP responses in one place (``api/errors.py``).
Each class carries a stable machine-readable ``code`` and its ``http_status``, so clients can
branch on the code and the mapping lives next to the definition.

Messages are safe to show to a client. The underlying cause is attached with ``raise ... from``
and stays in the server log.
"""

from typing import ClassVar


class RagError(Exception):
    """Base class of every expected failure; carries a stable machine-readable ``code``."""

    code: ClassVar[str] = "internal_error"
    http_status: ClassVar[int] = 500


class ConfigurationError(RagError):
    """The system is configured in a way it cannot run with (found at startup)."""

    code = "configuration_error"
    http_status = 500


class KnowledgeBaseUnavailable(RagError):
    """The database cannot be reached or did not answer in time."""

    code = "knowledge_base_unavailable"
    http_status = 503


class EmbeddingUnavailable(RagError):
    """The embedding API failed after its retries."""

    code = "embedding_unavailable"
    http_status = 503


class DocumentNotFound(RagError):
    """No document with the requested id (and version) exists."""

    code = "document_not_found"
    http_status = 404


class DocumentConflict(RagError):
    """A concurrent write to the same document version was detected."""

    code = "document_conflict"
    http_status = 409


class InvalidDocument(RagError):
    """A document is malformed: bad front matter, empty body or too large.

    ``errors`` lists every problem found as ``{"field", "message"}`` so a client can fix them
    all at once.
    """

    code = "invalid_document"
    http_status = 422

    def __init__(self, message: str, errors: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [{"field": "document", "message": message}]


class QueryNotFound(RagError):
    """Feedback refers to a query id the system does not know."""

    code = "query_not_found"
    http_status = 404


class InvalidFeedback(RagError):
    """Feedback that cannot be applied: no agent answered, or a verdict names the wrong domain.

    ``errors`` lists the problems as ``{"field", "message"}``.
    """

    code = "invalid_feedback"
    http_status = 422

    def __init__(self, message: str, errors: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or [{"field": "feedback", "message": message}]
