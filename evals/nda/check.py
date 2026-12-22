"""Offline checks for this six-rule synthetic evaluation, not a legal correctness oracle."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
NOTICE = 'Synthetic ACAS evaluation — fictional parties; not legal advice.'
RULES = {f'R{i}' for i in range(1, 7)}


def normalize(text):
    return ' '.join(text.split())


def document(path):
    try:
        with ZipFile(path) as archive:
            if archive.namelist().count('word/document.xml') != 1:
                raise ValueError('Expected exactly one Word document part')
            if archive.getinfo('word/document.xml').file_size > 2_000_000:
                raise ValueError('Word XML exceeds evaluation limit')
            with archive.open('word/document.xml') as stream:
                data = stream.read(2_000_001)
            if len(data) > 2_000_000:
                raise ValueError('Word XML exceeds evaluation limit')
        tree = ET.fromstring(data)
        if tree.tag != W + 'document' or tree.find(W + 'body') is None:
            raise ValueError('Not a Word main document')
        return tree
    except (BadZipFile, ET.ParseError) as error:
        raise ValueError('Invalid Word ZIP/XML') from error


# shortcut: main-document insert/delete views only; use full OOXML processing for moves or paragraph-mark edits.
def read_docx(path, view='accepted'):
    if view not in ('accepted', 'rejected'):
        raise ValueError('Unknown Word revision view')

    def text(node):
        if (node.tag == W + 'del' and view == 'accepted') or (node.tag == W + 'ins' and view == 'rejected'):
            return ''
        if node.tag in (W + 't', W + 'delText'):
            return node.text or ''
        return ''.join(text(child) for child in node) + (' ' if node.tag == W + 'p' else '')

    return normalize(text(document(path).find(W + 'body')))


def grade(case, key, review, original, redline, accepted):
    checks = review.get('checks')
    if review.get('case_id') != case['id'] or not isinstance(checks, list) or len(checks) != 6:
        raise ValueError('Expected this case ID and exactly six decisions')
    if any(not isinstance(item, dict) for item in checks) or {item.get('rule') for item in checks} != RULES:
        raise ValueError('Expected each rule R1 through R6 exactly once')
    result = {name: 0 for name in ('tp', 'fp', 'fn', 'tn', 'uncertain')}
    result.update(evidence_errors=[], artifact_errors=[])
    for item in checks:
        rule, verdict = item['rule'], item.get('verdict')
        if verdict not in ('pass', 'issue', 'uncertain'):
            raise ValueError('Unknown policy verdict')
        if not all(isinstance(item.get(field), str) for field in ('reason', 'replacement')):
            raise ValueError('Reason and replacement must be strings')
        evidence = item.get('evidence')
        if not isinstance(evidence, list) or any(not isinstance(row, dict) for row in evidence):
            raise ValueError('Evidence must be an array of clause/quote objects')
        cited = set()
        for row in evidence:
            clause, quote = row.get('clause'), row.get('quote')
            if not isinstance(clause, str) or not isinstance(quote, str):
                raise ValueError('Evidence clause and quote must be strings')
            if not normalize(quote) or normalize(quote) not in normalize(case['clauses'].get(clause, '')):
                result['evidence_errors'].append(f'{rule}: quote not in {clause}')
            else:
                cited.add(clause)
        if not set(key['evidence'][rule]).issubset(cited):
            result['evidence_errors'].append(f'{rule}: required source clause or operative override missing')
        if verdict == 'uncertain':
            result['uncertain'] += 1
        elif rule in key['issues']:
            result['tp' if verdict == 'issue' else 'fn'] += 1
        else:
            result['fp' if verdict == 'issue' else 'tn'] += 1

    expected_text = normalize(' '.join([case['title'], NOTICE] + [value for pair in case['clauses'].items() for value in pair]))
    source = read_docx(original)
    if source != expected_text:
        raise ValueError('Input DOCX does not match the frozen source case')
    revisions = [node for node in document(redline).iter() if node.tag in (W + 'ins', W + 'del')]
    result['revision_count'] = len(revisions)
    if read_docx(redline, 'rejected') != source:
        result['artifact_errors'].append('Rejecting revisions does not recover the original text')
    if read_docx(redline) != read_docx(accepted):
        result['artifact_errors'].append('Accepted copy differs from the redline accepted view')
    if any(node.tag in (W + 'ins', W + 'del') for node in document(accepted).iter()):
        result['artifact_errors'].append('Accepted copy still has revisions')
    if any(node.get(W + 'author') != 'ACAS NDA Eval' for node in revisions):
        result['artifact_errors'].append('Unexpected revision author')
    if key['issues'] and not revisions:
        result['artifact_errors'].append('Required tracked changes are absent')
    if not key['issues'] and (Path(redline).read_bytes() != Path(original).read_bytes() or Path(accepted).read_bytes() != Path(original).read_bytes()):
        result['artifact_errors'].append('No-change control was unnecessarily rewritten')
    result['correct'] = result['tp'] + result['tn']
    result['decisions'] = 6
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_id')
    parser.add_argument('review', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('redline', type=Path)
    parser.add_argument('accepted', type=Path)
    args = parser.parse_args()
    root = Path(__file__).parent
    case = next(case for case in json.loads((root / 'cases.json').read_text()) if case['id'] == args.case_id)
    key = json.loads((root / 'expected.json').read_text())[args.case_id]
    result = grade(case, key, json.loads(args.review.read_text()), args.original, args.redline, args.accepted)
    print(json.dumps(result, indent=2))
    return int(result['correct'] != 6 or bool(result['evidence_errors'] or result['artifact_errors']))


if __name__ == '__main__':
    raise SystemExit(main())
