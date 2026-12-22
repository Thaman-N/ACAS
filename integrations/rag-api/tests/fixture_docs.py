"""Self-contained synthetic document generators for the rag-api ingestion tests.

No private caches, no network, no external files: every fixture is generated
from bytes here so the regressions run anywhere the pinned image runs.
"""

import io
import zipfile

PAYMENT_CLAUSE = (
    "Section 4.2: The recipient shall pay all invoiced amounts within thirty (30) days."
)
TERMINATION_CLAUSE = (
    "Section 7.1: Either party may terminate for material breach upon fourteen (14) days notice."
)


def make_pdf(pages):
    """Minimal valid one-object-per-page text PDF. `pages` is a list of strings;
    an empty string produces a genuinely blank (no-text) page."""
    objects = []

    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())

    content_ids = []
    for i, text in enumerate(pages):
        page_id = 4 + 2 * i
        content_id = page_id + 1
        content_ids.append(content_id)
        safe = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        stream = f"BT /F1 11 Tf 72 740 Td ({safe}) Tj ET".encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>".encode()
        )
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")

    # font object must exist before pages reference it; renumber: font is object 3
    objects.insert(2, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{i} 0 obj\n".encode())
        buf.write(body)
        buf.write(b"\nendobj\n")
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode())
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return buf.getvalue()


def make_docx(paragraphs):
    """Minimal valid DOCX (word/document.xml + package parts)."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{p}</w:t></w:r></w:p>' for p in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}<w:sectPr/></w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def blank_pdf_bytes():
    """A valid PDF whose only page has no text layer (the Assignment E counterexample)."""
    return make_pdf([""])


def text_pdf_bytes():
    return make_pdf(["ACAS synthetic fixture.", PAYMENT_CLAUSE])


def mixed_pdf_bytes():
    """Page 0 has text, page 1 is blank: valid partial-blank document."""
    return make_pdf([PAYMENT_CLAUSE, ""])


def docx_bytes():
    return make_docx(["ACAS synthetic fixture.", TERMINATION_CLAUSE])


def txt_bytes():
    return b"ACAS synthetic fixture. Section 9.9: plain text clause.\n"


def whitespace_txt_bytes():
    return b"   \n\t  \n"
