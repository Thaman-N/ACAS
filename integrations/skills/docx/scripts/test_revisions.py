#!/usr/bin/env python3
"""Self-contained tests for revisions.py — synthetic tracked-changes DOCX fixtures
built from raw XML (no external files, no network, stdlib only).

Run:  python3 -m unittest test_revisions -v   (from this directory)
"""

import os
import shutil
import tempfile
import unittest
import zipfile
import xml.etree.ElementTree as ET

import revisions

W = revisions.W
NS = f'xmlns:w="{W}"'

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '</Types>'
)
RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
    '</Relationships>'
)


def run(text, bold=False):
    rpr = '<w:rPr><w:b/></w:rPr>' if bold else ''
    return f'<w:r>{rpr}<w:t xml:space="preserve">{text}</w:t></w:r>'


def del_run(text):
    return f'<w:r><w:delText xml:space="preserve">{text}</w:delText></w:r>'


def build_document_xml():
    """Five paragraphs exercising every supported revision type."""
    p1 = ('<w:p>' + run('Hello ')
          + '<w:ins w:id="1" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          + run('beautiful ') + '</w:ins>' + run('world') + '</w:p>')
    p2 = ('<w:p>' + run('Old ')
          + '<w:del w:id="2" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          + del_run('stale ') + '</w:del>' + run('text') + '</w:p>')
    # property change: current rPr has no bold; the change record holds the OLD (bold) props
    p3 = ('<w:p><w:r><w:rPr><w:rPrChange w:id="3" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          '<w:rPr><w:b/></w:rPr></w:rPrChange></w:rPr>'
          '<w:t xml:space="preserve">Bold</w:t></w:r></w:p>')
    # deleted paragraph mark + fully deleted paragraph content
    p4 = ('<w:p><w:pPr><w:rPr><w:del w:id="4" w:author="Reviewer" w:date="2026-01-01T00:00:00Z"/>'
          '</w:rPr></w:pPr>'
          '<w:del w:id="5" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          + del_run('ghost') + '</w:del></w:p>')
    p5 = '<w:p>' + run('Tail') + '</w:p>'
    # move: moveFrom (source) + moveTo (destination)
    p6 = ('<w:p>'
          + '<w:moveFrom w:id="6" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          + del_run('moved away ') + '</w:moveFrom>'
          + '<w:moveTo w:id="7" w:author="Reviewer" w:date="2026-01-01T00:00:00Z">'
          + run('moved here') + '</w:moveTo>'
          + '<w:moveFromRangeStart w:id="6"/>'
          + '<w:moveFromRangeEnd w:id="6"/>'
          + '</w:p>')
    body = p1 + p2 + p3 + p4 + p5 + p6
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document {NS}><w:body>{body}</w:body></w:document>')


def build_docx(path):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', CONTENT_TYPES)
        zf.writestr('_rels/.rels', RELS)
        zf.writestr('word/document.xml', build_document_xml())
        zf.writestr('word/styles.xml', f'<?xml version="1.0"?><w:styles {NS}/>')


def read_document_xml(path):
    with zipfile.ZipFile(path) as zf:
        return zf.read('word/document.xml')


def all_text(path):
    root = ET.fromstring(read_document_xml(path))
    return ''.join(t.text or '' for t in root.iter(revisions._q('t')))


def count_tag(path, tag):
    root = ET.fromstring(read_document_xml(path))
    return sum(1 for _ in root.iter(revisions._q(tag)))


def para_texts(path):
    root = ET.fromstring(read_document_xml(path))
    out = []
    for p in root.iter(revisions._q('p')):
        out.append(''.join(t.text or '' for t in p.iter(revisions._q('t'))))
    return out


class RevisionsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='revisions-test-')
        self.src = os.path.join(self.dir, 'in.docx')
        build_docx(self.src)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def out(self, name):
        return os.path.join(self.dir, name)

    def test_list_reports_all_revision_types(self):
        revs = revisions.list_revisions(self.src)
        pairs = {(r['id'], r['type']) for r in revs}
        self.assertIn(('1', 'ins'), pairs)
        self.assertIn(('2', 'del'), pairs)
        self.assertIn(('3', 'rPrChange'), pairs)
        self.assertIn(('4', 'paragraphMarkDel'), pairs)
        self.assertIn(('5', 'del'), pairs)
        self.assertIn(('6', 'moveFrom'), pairs)
        self.assertIn(('6', 'moveFromRangeStart'), pairs)
        self.assertIn(('6', 'moveFromRangeEnd'), pairs)
        self.assertIn(('7', 'moveTo'), pairs)
        self.assertTrue(all(r['supported'] for r in revs))
        by_id = {}
        for r in revs:
            by_id.setdefault(r['id'], r)
        self.assertIn('beautiful', by_id['1']['text'])
        self.assertIn('stale', by_id['2']['text'])

    def test_accept_all(self):
        out = self.out('accepted.docx')
        resolved = revisions.resolve_revisions(self.src, out, 'accept')
        self.assertEqual(set(resolved), {'1', '2', '3', '4', '5', '6', '7'})
        for tag in ('ins', 'del', 'moveFrom', 'moveTo', 'rPrChange',
                    'moveFromRangeStart', 'moveFromRangeEnd'):
            self.assertEqual(count_tag(out, tag), 0, f'{tag} should be resolved')
        self.assertEqual(all_text(out), 'Hello beautiful worldOld textBoldTailmoved here')
        # deleted paragraph (id 4/5) accepted: its content is gone and the paragraph
        # mark merge leaves no stray empty paragraph before "Tail"
        texts = para_texts(out)
        self.assertNotIn('', texts)
        self.assertEqual(texts[-2:], ['Tail', 'moved here'])
        # property change accepted: current (non-bold) properties kept
        root = ET.fromstring(read_document_xml(out))
        bold_runs = [r for r in root.iter(revisions._q('r'))
                     if r.find(revisions._q('rPr')) is not None
                     and r.find(revisions._q('rPr')).find(revisions._q('b')) is not None]
        self.assertEqual(bold_runs, [])

    def test_reject_all(self):
        out = self.out('rejected.docx')
        revisions.resolve_revisions(self.src, out, 'reject')
        for tag in ('ins', 'del', 'moveFrom', 'moveTo', 'rPrChange',
                    'moveFromRangeStart', 'moveFromRangeEnd'):
            self.assertEqual(count_tag(out, tag), 0, f'{tag} should be resolved')
        # inserted content removed, deleted content restored as normal text
        self.assertEqual(all_text(out), 'Hello worldOld stale textBoldghostTailmoved away ')
        # no delText may remain after reject
        self.assertEqual(count_tag(out, 'delText'), 0)
        # property change rejected: the OLD (bold) properties are restored
        root = ET.fromstring(read_document_xml(out))
        bold_runs = [r for r in root.iter(revisions._q('r'))
                     if r.find(revisions._q('rPr')) is not None
                     and r.find(revisions._q('rPr')).find(revisions._q('b')) is not None]
        self.assertEqual(len(bold_runs), 1)
        # paragraph mark restored: the "ghost" paragraph is back
        self.assertIn('ghost', para_texts(out))

    def test_accept_by_ids_leaves_others_tracked(self):
        out = self.out('accept-one.docx')
        resolved = revisions.resolve_revisions(self.src, out, 'accept', ids=['1'])
        self.assertEqual(resolved, ['1'])
        self.assertEqual(count_tag(out, 'ins'), 0)
        self.assertEqual(count_tag(out, 'del'), 3)  # ids 2, 4 (para mark), 5 remain
        self.assertIn('beautiful', all_text(out))
        self.assertIn('stale', read_document_xml(out).decode('utf8'))

    def test_reject_by_ids_leaves_others_tracked(self):
        out = self.out('reject-one.docx')
        resolved = revisions.resolve_revisions(self.src, out, 'reject', ids=['2'])
        self.assertEqual(resolved, ['2'])
        self.assertEqual(count_tag(out, 'ins'), 1)  # id 1 still tracked
        self.assertIn('stale', all_text(out))       # id 2 restored as w:t
        self.assertEqual(count_tag(out, 'delText'), 2)  # ids 5, 6 still tracked

    def test_non_document_parts_byte_identical(self):
        out = self.out('parts.docx')
        revisions.resolve_revisions(self.src, out, 'accept')
        with zipfile.ZipFile(self.src) as a, zipfile.ZipFile(out) as b:
            for name in ('[Content_Types].xml', '_rels/.rels', 'word/styles.xml'):
                self.assertEqual(a.read(name), b.read(name), name)

    def test_output_is_valid_docx(self):
        out = self.out('valid.docx')
        revisions.resolve_revisions(self.src, out, 'accept')
        with zipfile.ZipFile(out) as zf:
            self.assertIsNone(zf.testzip())
            ET.fromstring(zf.read('word/document.xml'))  # parses
            self.assertIn('word/styles.xml', zf.namelist())

    def test_unknown_ids_resolve_nothing(self):
        out = self.out('none.docx')
        resolved = revisions.resolve_revisions(self.src, out, 'accept', ids=['999'])
        self.assertEqual(resolved, [])
        self.assertEqual(count_tag(out, 'ins'), 1)

    def test_cli_list_and_accept(self):
        out = self.out('cli.docx')
        rc = revisions.main(['list', self.src])
        self.assertEqual(rc, 0)
        rc = revisions.main(['accept', self.src, out, '--ids', '1,2'])
        self.assertEqual(rc, 0)
        self.assertEqual(count_tag(out, 'ins'), 0)
        self.assertEqual(count_tag(out, 'del'), 2)  # ids 4 (para mark) and 5 remain

    def test_cli_json_mode(self):
        import contextlib
        import io as _io
        import json as _json

        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = revisions.main(['list', self.src, '--json'])
        self.assertEqual(rc, 0)
        payload = _json.loads(buf.getvalue())
        ids = [r['id'] for r in payload['revisions']]
        self.assertIn('1', ids)
        self.assertIn('7', ids)
        self.assertTrue(all('type' in r and 'text' in r for r in payload['revisions']))

        out = self.out('json_accept.docx')
        buf = _io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = revisions.main(['accept', self.src, out, '--ids', '1', '--json'])
        self.assertEqual(rc, 0)
        payload = _json.loads(buf.getvalue())
        self.assertEqual(payload['action'], 'accept')
        self.assertEqual(payload['resolved'], ['1'])
        self.assertEqual(payload['output'], out)
        # id 1 resolved; the rest still tracked
        remaining = [r['id'] for r in revisions.list_revisions(out)]
        self.assertNotIn('1', remaining)
        self.assertIn('2', remaining)


if __name__ == '__main__':
    unittest.main()
