"""Input validation scenarios S01-S10: bad requests are refused in one error format."""

from typing import Any

from rag_system.demo_state import QUERY_ID_PREFIX
from rag_system.scenario_checks.base import (
    CAREFUL,
    QUESTION_BUSINESS,
    QUESTION_OUT_OF_SCOPE,
    WEATHER_KEY,
    Outcome,
    ScenarioContext,
    api_client,
    check,
    error_of,
)

MARKDOWN = {"Content-Type": "text/markdown"}
VALID_FRONT_MATTER = (
    "---\ndoc_id: TECH-DEMO-900\ntitle: Demo\ndomain: technical\nauthority: official\n"
    "effective_date: 2026-01-01\n---\n# Demo\n\nText.\n"
)


@check("S01")
async def empty_question(ctx: ScenarioContext) -> Outcome:
    """An empty question is a 422 before any model is called."""
    async with api_client() as client:
        response = await client.post("/query", json={"query": "   "})
    return Outcome(
        response.status_code == 422 and error_of(response).get("code") == "invalid_request",
        f"HTTP {response.status_code}, error {error_of(response).get('details')}",
    )


@check("S02")
async def question_too_long(ctx: ScenarioContext) -> Outcome:
    """A question over MAX_QUERY_CHARS is a 422."""
    limit = ctx.settings.max_query_chars
    async with api_client() as client:
        response = await client.post("/query", json={"query": "a" * (limit + 1)})
    return Outcome(
        response.status_code == 422,
        f"HTTP {response.status_code} for {limit + 1} characters (limit {limit})",
    )


@check("S03")
async def malformed_body(ctx: ScenarioContext) -> Outcome:
    """Broken JSON and a wrongly typed field both get the common 422 format."""
    async with api_client() as client:
        broken = await client.post(
            "/query", content="{nope", headers={"Content-Type": "application/json"}
        )
        typed = await client.post("/query", json={"query": 5})
    codes = (broken.status_code, typed.status_code)
    return Outcome(
        codes == (422, 422) and error_of(typed).get("code") == "invalid_request",
        f"broken JSON: HTTP {codes[0]}; query as a number: HTTP {codes[1]}",
    )


async def post_document(text: str | bytes, **kwargs: object) -> tuple[int, dict[str, Any]]:
    """POST a document as markdown; return the status and the error object."""
    async with api_client() as client:
        response = await client.post("/documents", content=text, headers=MARKDOWN, **kwargs)  # type: ignore[arg-type]
    return response.status_code, error_of(response)


@check("S04")
async def no_front_matter(ctx: ScenarioContext) -> Outcome:
    """A document without front matter is refused with the field named."""
    status, error = await post_document("# Just a title\n\nBody.")
    return Outcome(
        status == 422 and error.get("code") == "invalid_document",
        f"HTTP {status}, {error.get('details')}",
    )


@check("S05")
async def broken_yaml(ctx: ScenarioContext) -> Outcome:
    """Broken YAML is reported with its line number."""
    status, error = await post_document("---\ndoc_id: [unclosed\n---\n# T\n\nBody.")
    text = str(error.get("details"))
    return Outcome(status == 422 and "line" in text, f"HTTP {status}, {text}")


@check("S06")
async def several_problems(ctx: ScenarioContext) -> Outcome:
    """Every problem of a document is listed at once; nothing is embedded."""
    status, error = await post_document(
        "---\ndoc_id: nonsense\ntitle: T\ndomain: nowhere\nauthority: loud\n---\n\n"
    )
    details = [d for d in error.get("details") or [] if isinstance(d, dict)]
    return Outcome(
        status == 422 and len(details) >= 3,
        f"HTTP {status}, {len(details)} problems: {[d.get('field') for d in details]}",
    )


@check("S07")
async def document_too_large(ctx: ScenarioContext) -> Outcome:
    """A document over MAX_DOC_BYTES is a 413."""
    status, _ = await post_document(VALID_FRONT_MATTER + "x" * ctx.settings.max_doc_bytes)
    return Outcome(status == 413, f"HTTP {status} for more than {ctx.settings.max_doc_bytes} bytes")


@check("S08")
async def wrong_content_type(ctx: ScenarioContext) -> Outcome:
    """A document sent as text/plain is a 415."""
    async with api_client() as client:
        response = await client.post(
            "/documents", content=VALID_FRONT_MATTER, headers={"Content-Type": "text/plain"}
        )
    return Outcome(
        response.status_code == 415, f"HTTP {response.status_code} {error_of(response).get('code')}"
    )


@check("S09")
async def feedback_unknown_query(ctx: ScenarioContext) -> Outcome:
    """Feedback for a query that was never logged is a 404."""
    async with api_client() as client:
        response = await client.post(
            "/feedback", json={"query_id": f"{QUERY_ID_PREFIX}unknown", "rating": "up"}
        )
    return Outcome(
        response.status_code == 404, f"HTTP {response.status_code} {error_of(response).get('code')}"
    )


@check("S10")
async def feedback_that_does_not_fit(ctx: ScenarioContext) -> Outcome:
    """A flag for a source the answer lacks, or feedback on an unanswered query: 422, all listed."""
    answered = await ctx.ask(QUESTION_BUSINESS, key="business")
    out_of_scope = await ctx.ask(QUESTION_OUT_OF_SCOPE, key=WEATHER_KEY, **CAREFUL)
    absent = max((c.marker for c in answered.citations), default=0) + 1
    async with api_client() as client:
        wrong_marker = await client.post(
            "/feedback",
            json={
                "query_id": answered.query_id,
                "rating": "down",
                "flags": [
                    {"flag": "incorrect", "marker": absent},
                    {"flag": "not_relevant", "marker": absent},
                ],
            },
        )
        nothing_answered = await client.post(
            "/feedback",
            json={
                "query_id": out_of_scope.query_id,
                "rating": "down",
                "flags": [{"flag": "did_not_answer"}],
            },
        )
    fields = [d.get("field") for d in error_of(wrong_marker).get("details", [])]
    return Outcome(
        (wrong_marker.status_code, nothing_answered.status_code) == (422, 422)
        and fields == ["flags.0.marker", "flags.1.marker"],
        f"two flags on source [{absent}] that the answer does not have: "
        f"HTTP {wrong_marker.status_code}, problems listed for {fields}; "
        f"flag on an out-of-scope query: HTTP {nothing_answered.status_code}",
    )
