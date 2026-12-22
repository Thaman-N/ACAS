"""Permanent regressions for the no-text ingestion false-ready bug (Assignment F).

Contract mapping (plan review focus):
1. Empty/whitespace prepared content => failure, zero embedding calls, zero writes:
   test_embed_route_rejects_blank_pdf_without_writes,
   test_embed_route_rejects_whitespace_only_text,
   test_store_rejects_empty_preparation_directly,
   test_store_rejects_all_blank_prepared_content
2. Valid content with blank pages/chunks still succeeds, order/page metadata kept:
   test_valid_pdf_with_blank_page_preserves_metadata,
   test_valid_multipage_order_and_pages_preserved
3. /embed reports failure through the existing contract, no-text distinct from
   unknown file type:
   test_embed_route_rejects_blank_pdf_without_writes,
   test_no_text_distinct_from_unknown_file_type
4. Application boundary (failure cannot create an indexed File record): proven by
   the 5xx route responses here plus the app's owning cleanup suites
   (packages/api/src/files/{rag,operations,orphan}.spec.ts, provision/callback.spec.ts)
   run with the pinned toolchain — see README.md; the full live HTTP app boundary
   was NOT re-run (mock limitation, stated in the report).
5. Shared paths / no regressions for valid PDF/DOCX/TXT, ownership, normal errors:
   test_all_ingestion_routes_reject_blank_pdf,
   test_valid_docx_and_txt_still_ingest,
   test_batched_sync_path_guarded_and_positive,
   test_store_error_still_propagates_existing_contract,
   test_ownership_metadata_preserved

RED/GREEN protocol: against the UNMODIFIED pinned source the *_rejects_* tests fail
with assertion errors (the bug: HTTP 200 success receipts for no-text input); the
positive/preservation tests pass before and after. Environment/import failure is
not accepted as RED — the harness imports cleanly on the unmodified source.
"""

import pytest
from langchain_core.documents import Document

import app.routes.document_routes as dr
import fixture_docs
from conftest import run, TEST_USER_ID

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _post_embed(client, name, content, mime, file_id="file-1"):
    return client.post(
        "/embed",
        data={"file_id": file_id},
        files={"file": (name, content, mime)},
    )


# ---------------------------------------------------------------- contract 1/3

def test_embed_route_rejects_blank_pdf_without_writes(client, store, embeddings):
    response = _post_embed(client, "blank.pdf", fixture_docs.blank_pdf_bytes(), PDF_MIME)
    # fixed: HTTP failure through the existing route contract, never a 200 success
    assert response.status_code >= 500, (
        f"no-text PDF must not return a success receipt, got {response.status_code} "
        f"{response.text[:200]}"
    )
    assert store.add_calls == [], "no vector writes may happen for no-text input"
    assert embeddings.calls == [], "no embedding calls may happen for no-text input"


def test_embed_route_rejects_whitespace_only_text(client, store, embeddings):
    response = _post_embed(
        client, "whitespace.txt", fixture_docs.whitespace_txt_bytes(), "text/plain"
    )
    assert response.status_code >= 500, f"got {response.status_code} {response.text[:200]}"
    assert store.add_calls == []
    assert embeddings.calls == []


def test_store_rejects_empty_preparation_directly(store, embeddings, executor):
    for data in ([], [Document(page_content="", metadata={"page": 0})]):
        result = run(
            dr.store_data_in_vector_db(
                data, "file-empty", TEST_USER_ID, executor=executor, route_name="embed"
            )
        )
        assert not result, f"empty preparation must not return a success receipt: {result}"
    assert store.add_calls == []
    assert embeddings.calls == []


def test_store_rejects_all_blank_prepared_content(store, embeddings, executor, monkeypatch):
    """Guard-branch unit test: preparation is stubbed to emit blank chunks (a
    splitter variant that keeps whitespace), proving the all-blank check itself.
    Preparation stubbing is explicit; everything downstream is real code."""
    monkeypatch.setattr(
        dr,
        "_prepare_documents_sync",
        lambda data, file_id, user_id, clean: [
            Document(page_content="  \n\t ", metadata={"file_id": file_id})
        ],
    )
    result = run(
        dr.store_data_in_vector_db(
            [Document(page_content="x")], "file-blank", TEST_USER_ID, executor=executor
        )
    )
    assert not result, f"all-blank prepared content must fail: {result}"
    assert store.add_calls == [], "blank chunks must never reach the vector store"
    assert embeddings.calls == [], "blank chunks must never be embedded"


# ---------------------------------------------------------------- contract 5

def test_all_ingestion_routes_reject_blank_pdf(client, store, embeddings, upload_dir):
    blank = fixture_docs.blank_pdf_bytes()

    r_embed = _post_embed(client, "blank.pdf", blank, PDF_MIME, file_id="f-embed")
    assert r_embed.status_code >= 500, f"/embed: {r_embed.status_code} {r_embed.text[:200]}"

    # /local/embed reads from RAG_UPLOAD_DIR
    with open(f"{upload_dir}/blank-local.pdf", "wb") as fh:
        fh.write(blank)
    r_local = client.post(
        "/local/embed",
        json={
            "filepath": "blank-local.pdf",
            "filename": "blank-local.pdf",
            "file_content_type": PDF_MIME,
            "file_id": "f-local",
        },
    )
    assert r_local.status_code >= 500, f"/local/embed: {r_local.status_code} {r_local.text[:200]}"

    r_upload = client.post(
        "/embed-upload",
        data={"file_id": "f-upload"},
        files={"uploaded_file": ("blank-upload.pdf", blank, PDF_MIME)},
    )
    assert r_upload.status_code >= 500, f"/embed-upload: {r_upload.status_code} {r_upload.text[:200]}"

    assert store.add_calls == []
    assert embeddings.calls == []


def test_batched_sync_path_guarded_and_positive(client, store, embeddings, monkeypatch):
    """The guard sits before the store-mode branch, so the default batched mode
    (EMBEDDING_BATCH_SIZE > 0, sync-store fallback) is covered too."""
    monkeypatch.setattr(dr, "EMBEDDING_BATCH_SIZE", 2)

    r_blank = _post_embed(client, "blank.pdf", fixture_docs.blank_pdf_bytes(), PDF_MIME)
    assert r_blank.status_code >= 500, f"batched mode: {r_blank.status_code}"
    assert store.add_calls == []
    assert embeddings.calls == []

    r_ok = _post_embed(client, "text.pdf", fixture_docs.text_pdf_bytes(), PDF_MIME, "file-ok")
    assert r_ok.status_code == 200 and r_ok.json()["status"] is True
    assert len(store.add_calls) >= 1


# ---------------------------------------------------------------- contract 2

def test_valid_pdf_with_blank_page_preserves_metadata(client, store):
    response = _post_embed(client, "mixed.pdf", fixture_docs.mixed_pdf_bytes(), PDF_MIME, "file-mixed")
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert body["status"] is True and body["known_type"] is True

    assert len(store.add_calls) == 1
    docs = store.add_calls[0]["docs"]
    assert len(docs) == 1, "the blank page must not fabricate a chunk"
    assert fixture_docs.PAYMENT_CLAUSE in docs[0].page_content
    assert docs[0].metadata.get("page") == 0, "original page metadata must be preserved"


def test_valid_multipage_order_and_pages_preserved(client, store):
    content = fixture_docs.make_pdf(["First page alpha.", "Second page beta."])
    response = _post_embed(client, "two-pages.pdf", content, PDF_MIME, "file-two")
    assert response.status_code == 200, response.text[:300]

    docs = store.add_calls[0]["docs"]
    assert [d.metadata.get("page") for d in docs] == [0, 1], "source order must be preserved"
    assert "First page alpha." in docs[0].page_content
    assert "Second page beta." in docs[1].page_content


# ---------------------------------------------------------------- contract 5

def test_valid_docx_and_txt_still_ingest(client, store):
    r_docx = _post_embed(client, "terms.docx", fixture_docs.docx_bytes(), DOCX_MIME, "file-docx")
    assert r_docx.status_code == 200 and r_docx.json()["status"] is True, r_docx.text[:300]
    docx_docs = store.add_calls[-1]["docs"]
    assert any(fixture_docs.TERMINATION_CLAUSE in d.page_content for d in docx_docs)

    r_txt = _post_embed(client, "note.txt", fixture_docs.txt_bytes(), "text/plain", "file-txt")
    assert r_txt.status_code == 200 and r_txt.json()["status"] is True, r_txt.text[:300]
    txt_docs = store.add_calls[-1]["docs"]
    assert any("plain text clause" in d.page_content for d in txt_docs)


def test_ownership_metadata_preserved(client, store):
    response = _post_embed(client, "text.pdf", fixture_docs.text_pdf_bytes(), PDF_MIME, "file-owner")
    assert response.status_code == 200
    docs = store.add_calls[0]["docs"]
    assert docs, "valid input must store chunks"
    for d in docs:
        assert d.metadata.get("user_id") == TEST_USER_ID
        assert d.metadata.get("file_id") == "file-owner"


def test_store_error_still_propagates_existing_contract(client, store):
    """Normal error handling must not change: a store failure still travels the
    pre-existing error-dict path (/embed answers 200 with status false)."""
    store.raise_on_add = RuntimeError("boom")
    response = _post_embed(client, "text.pdf", fixture_docs.text_pdf_bytes(), PDF_MIME, "file-err")
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert body["status"] is False, f"store errors must keep failing honestly: {body}"
    assert "boom" in body.get("message", "")


# ---------------------------------------------------------------- contract 3

def test_no_text_distinct_from_unknown_file_type(client, store):
    # known type (PDF) with no text => HTTP failure, NOT a known_type receipt
    r_blank = _post_embed(client, "blank.pdf", fixture_docs.blank_pdf_bytes(), PDF_MIME, "f-a")
    assert r_blank.status_code >= 500, f"no-text must fail, got {r_blank.status_code}"

    # unknown extension WITH text => existing known_type:false receipt (unchanged)
    r_unknown = _post_embed(client, "data.xyz", b"some text content", "application/octet-stream", "f-b")
    assert r_unknown.status_code == 200, r_unknown.text[:300]
    assert r_unknown.json()["known_type"] is False
    assert r_unknown.json()["status"] is True

    # the two outcomes are different kinds: HTTP error vs 200 known_type receipt
    assert r_blank.status_code != r_unknown.status_code
    assert r_unknown.json()["known_type"] is False and r_blank.status_code >= 500
