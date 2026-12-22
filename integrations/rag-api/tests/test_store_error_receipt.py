"""Regressions for the store-error false-success receipt (follow-up to Assignment F).

Bug: when storage fails, store_data_in_vector_db returns a TRUTHY error dict
{"message": "An error occurred while adding documents.", "error": str(e)}.
/local/embed checked only `if result:` and /embed-upload checked only
`if not result:`, so a storage failure was acknowledged with an HTTP 200
success receipt (status: true) — callers could record a file as embedded
although no vector was ever written. /embed already inspected "error" in
result and was not affected. Fix: the two lagging callers now reject error
dicts exactly like /embed does; the shared function's contract is unchanged.

RED/GREEN protocol: against the UNMODIFIED pinned source the two
*_store_error_* tests fail with assertion errors (HTTP 200 success receipt
for a failed storage); the preservation tests pass before and after.
Environment/import failure is not accepted as RED — the harness imports
cleanly on the unmodified source.
"""

import fixture_docs

PDF_MIME = "application/pdf"


def _post_local_embed(client, upload_dir, name, content, file_id):
    with open(f"{upload_dir}/{name}", "wb") as fh:
        fh.write(content)
    return client.post(
        "/local/embed",
        json={
            "filepath": name,
            "filename": name,
            "file_content_type": PDF_MIME,
            "file_id": file_id,
        },
    )


def _post_embed_upload(client, name, content, file_id):
    return client.post(
        "/embed-upload",
        data={"file_id": file_id},
        files={"uploaded_file": (name, content, PDF_MIME)},
    )


# ------------------------------------------------------------- the bug (RED)

def test_local_embed_store_error_fails(client, store, upload_dir):
    """A storage failure must surface as HTTP failure, never a 200 receipt."""
    store.raise_on_add = RuntimeError("boom")
    r = _post_local_embed(client, upload_dir, "err-local.pdf", fixture_docs.text_pdf_bytes(), "f-le-err")
    assert r.status_code >= 500, (
        f"/local/embed false-succeeded on a store error: {r.status_code} {r.text[:200]}"
    )
    assert r.json().get("status") is not True


def test_embed_upload_store_error_fails(client, store):
    """Same contract for the multipart upload route."""
    store.raise_on_add = RuntimeError("boom")
    r = _post_embed_upload(client, "err-upload.pdf", fixture_docs.text_pdf_bytes(), "f-eu-err")
    assert r.status_code >= 500, (
        f"/embed-upload false-succeeded on a store error: {r.status_code} {r.text[:200]}"
    )
    assert r.json().get("status") is not True


# ------------------------------------------------- preservation (pass RED+GREEN)

def test_local_embed_success_receipt_preserved(client, store, upload_dir):
    r = _post_local_embed(client, upload_dir, "ok-local.pdf", fixture_docs.text_pdf_bytes(), "f-le-ok")
    assert r.status_code == 200, r.text[:300]
    assert r.json()["status"] is True
    assert len(store.add_calls) >= 1


def test_embed_upload_success_receipt_preserved(client, store):
    r = _post_embed_upload(client, "ok-upload.pdf", fixture_docs.text_pdf_bytes(), "f-eu-ok")
    assert r.status_code == 200, r.text[:300]
    assert r.json()["status"] is True
    assert len(store.add_calls) >= 1
