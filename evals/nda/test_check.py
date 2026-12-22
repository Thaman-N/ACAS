import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import check

NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NOTICE = 'Synthetic ACAS evaluation — fictional parties; not legal advice.'


def docx(path, content):
    with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('word/document.xml', f'<w:document xmlns:w="{NS}"><w:body><w:p>{content}</w:p></w:body></w:document>')
    return path


def run(text):
    return f'<w:r><w:t>{escape(text)}</w:t></w:r>'


class CheckerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.case = {'id': 'unit', 'title': 'NDA', 'clauses': {'C04': 'Use only for the Purpose.'}}
        self.key = {'issues': [], 'evidence': {f'R{i}': ['C04'] for i in range(1, 7)}}
        self.review = {'case_id': 'unit', 'checks': [
            {'rule': f'R{i}', 'verdict': 'pass', 'evidence': [{'clause': 'C04', 'quote': 'Use only for the Purpose.'}], 'reason': 'Within policy.', 'replacement': ''}
            for i in range(1, 7)
        ]}
        self.original = docx(self.root / 'original.docx', run('NDA ' + NOTICE + ' C04 Use only for the Purpose.'))

    def grade(self, redline=None, accepted=None):
        return check.grade(self.case, self.key, self.review, self.original, redline or self.original, accepted or self.original)

    def test_clean_control_counts_false_positives_instead_of_rewarding_extra_findings(self):
        self.assertEqual(self.grade()['tn'], 6)
        self.review['checks'][0]['verdict'] = 'issue'
        result = self.grade()
        self.assertEqual((result['tp'], result['fp'], result['tn']), (0, 1, 5))

    def test_missing_duplicate_and_unknown_rule_or_verdict_cannot_be_scored_as_passes(self):
        for mutate in ('missing', 'duplicate', 'unknown_rule', 'unknown_verdict'):
            with self.subTest(mutate=mutate):
                review = json.loads(json.dumps(self.review))
                if mutate == 'missing':
                    review['checks'].pop()
                elif mutate == 'duplicate':
                    review['checks'][0]['rule'] = 'R2'
                elif mutate == 'unknown_rule':
                    review['checks'][0]['rule'] = 'R7'
                else:
                    review['checks'][0]['verdict'] = 'probably fine'
                with self.assertRaises(ValueError):
                    check.grade(self.case, self.key, review, self.original, self.original, self.original)
        self.review['checks'][0]['verdict'] = 'uncertain'
        self.assertEqual(self.grade()['uncertain'], 1)
        self.assertEqual(self.grade()['tn'], 5)

    def test_invented_quote_and_missing_override_evidence_are_not_valid_citations(self):
        self.review['checks'][0]['evidence'][0]['quote'] = 'Competitive use is allowed.'
        self.assertTrue(self.grade()['evidence_errors'])
        self.review['checks'][0]['evidence'][0]['quote'] = 'Use only for the Purpose.'
        self.key['evidence']['R1'] = ['C04', 'C11']
        self.assertTrue(self.grade()['evidence_errors'])

    def test_revision_views_catch_untracked_edits_and_clean_copy_disagreement(self):
        self.key['issues'] = ['R1']
        self.review['checks'][0]['verdict'] = 'issue'
        prefix = run('NDA ' + NOTICE + ' C04 ')
        revision = '<w:del w:id="1" w:author="ACAS NDA Eval"><w:r><w:delText>Use only for the Purpose.</w:delText></w:r></w:del><w:ins w:id="2" w:author="ACAS NDA Eval">' + run('Use solely for the Purpose.') + '</w:ins>'
        revised = docx(self.root / 'redline.docx', prefix + revision)
        accepted = docx(self.root / 'accepted.docx', prefix + run('Use solely for the Purpose.'))
        self.assertEqual(self.grade(revised, accepted)['artifact_errors'], [])
        untracked = docx(self.root / 'untracked.docx', prefix + run('Use solely for the Purpose.'))
        self.assertTrue(self.grade(untracked, accepted)['artifact_errors'])
        self.assertTrue(self.grade(revised, self.original)['artifact_errors'])

    def test_no_change_control_requires_the_original_file_not_a_recreated_copy(self):
        recreated = docx(self.root / 'recreated.docx', run('NDA ' + NOTICE + ' C04 Use only for the Purpose.'))
        with ZipFile(recreated, 'a') as archive:
            archive.writestr('extra.txt', 'unnecessary rewrite')
        self.assertTrue(self.grade(recreated, recreated)['artifact_errors'])

    def test_bad_zip_duplicate_member_oversized_xml_and_wrong_source_fail_closed(self):
        bad = self.root / 'bad.docx'; bad.write_bytes(b'not a ZIP')
        with self.assertRaises(ValueError):
            check.read_docx(bad)
        big = docx(self.root / 'big.docx', run('x' * 2_000_001))
        with self.assertRaises(ValueError):
            check.read_docx(big)
        other = docx(self.root / 'other.docx', run('Not this contract'))
        with self.assertRaises(ValueError):
            check.grade(self.case, self.key, self.review, other, other, other)
        duplicate = docx(self.root / 'duplicate.docx', run('first'))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with ZipFile(duplicate, 'a') as archive:
                archive.writestr('word/document.xml', '<wrong/>')
        with self.assertRaises(ValueError):
            check.read_docx(duplicate)


if __name__ == '__main__':
    unittest.main()
