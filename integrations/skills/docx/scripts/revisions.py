#!/usr/bin/env python3
"""List, accept, or reject tracked revisions in a .docx — pure stdlib, no LibreOffice.

Works inside the code-interpreter sandbox (zipfile + xml.etree only). Supports:
  - w:ins / w:moveTo          inserted content:  accept = keep, reject = remove
  - w:del / w:moveFrom        deleted content:   accept = remove, reject = restore as w:t
  - w:rPrChange / w:pPrChange property changes:  accept = keep current properties,
                                  reject = restore the old properties recorded inside
  - deleted paragraph marks (w:pPr/w:rPr/w:del): accept = merge the paragraph into the
                                  next one (Word semantics; a trailing paragraph just
                                  loses the mark), reject = restore the mark
  - move/custom range markers: stripped when their revision is resolved

Usage:
  python3 revisions.py list   in.docx
  python3 revisions.py accept in.docx out.docx [--ids 1,2,3]
  python3 revisions.py reject in.docx out.docx [--ids 1,2,3]

--ids omitted resolves ALL revisions. Unresolved revisions stay tracked. Revision
types outside the supported set (cell ins/del/merge, numbering changes, ...) are
left untouched and flagged by `list`.
"""

import argparse
import copy
import io
import json
import sys
import zipfile
import xml.etree.ElementTree as ET

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

INSERT_TAGS = {'ins', 'moveTo'}
DELETE_TAGS = {'del', 'moveFrom'}
PROP_CHANGE_TAGS = {'rPrChange', 'pPrChange', 'tblPrChange', 'trPrChange', 'tcPrChange',
                    'sectPrChange', 'numberingChange'}
RANGE_MARKER_TAGS = {'moveFromRangeStart', 'moveFromRangeEnd', 'moveToRangeStart',
                     'moveToRangeEnd', 'customMarkRangeStart', 'customMarkRangeEnd'}
SUPPORTED_TAGS = INSERT_TAGS | DELETE_TAGS | PROP_CHANGE_TAGS | RANGE_MARKER_TAGS


def _q(tag):
    return f'{{{W}}}{tag}'


def _local(tag):
    return tag.rsplit('}', 1)[-1]


def _register_namespaces(xml_bytes):
    """Preserve the document's namespace prefixes on re-serialization."""
    for _event, ns in ET.iterparse(io.BytesIO(xml_bytes), events=('start-ns',)):
        prefix, uri = ns
        try:
            ET.register_namespace(prefix or '', uri)
        except ValueError:
            pass  # reserved prefix patterns; ET will assign nsN


def _walk(root):
    """Yield (parent, node) for every element; root's parent is None."""
    stack = [(None, root)]
    while stack:
        parent, node = stack.pop()
        yield parent, node
        for child in list(node):
            stack.append((node, child))


def _paragraph_mark_dels(root):
    """Return [(paragraph, del_element)] for deleted paragraph marks."""
    found = []
    for p in root.iter(_q('p')):
        ppr = p.find(_q('pPr'))
        rpr = ppr.find(_q('rPr')) if ppr is not None else None
        dele = rpr.find(_q('del')) if rpr is not None else None
        if dele is not None and dele.get(_q('id')) is not None:
            found.append((p, dele))
    return found


def _unwrap(parent, element):
    """Replace element with its children, preserving order; returns the children."""
    children = list(element)
    idx = list(parent).index(element)
    parent.remove(element)
    for offset, child in enumerate(children):
        parent.insert(idx + offset, child)
    return children


def _text_of(element, limit=80):
    parts = []
    for node in element.iter():
        if _local(node.tag) in ('t', 'delText', 'instrText', 'delInstrText') and node.text:
            parts.append(node.text)
    text = ''.join(parts)
    return text if len(text) <= limit else text[: limit - 1] + '…'


def _all_revision_ids(root):
    ids = set()
    skip = {id(dele) for _p, dele in _paragraph_mark_dels(root)}
    for _parent, node in _walk(root):
        if id(node) in skip:
            continue
        if _local(node.tag) in SUPPORTED_TAGS:
            rev_id = node.get(_q('id'))
            if rev_id is not None:
                ids.add(rev_id)
    for _p, dele in _paragraph_mark_dels(root):
        ids.add(dele.get(_q('id')))
    return ids


def list_revisions(docx_path):
    """Return [{id, type, author, date, text, supported}] for every tracked revision."""
    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read('word/document.xml')
    _register_namespaces(xml_bytes)
    root = ET.fromstring(xml_bytes)

    para_marks = _paragraph_mark_dels(root)
    skip = {id(dele) for _p, dele in para_marks}
    revisions = []
    for _parent, node in _walk(root):
        if id(node) in skip:
            continue
        tag = _local(node.tag)
        if tag not in SUPPORTED_TAGS:
            continue
        rev_id = node.get(_q('id'))
        if rev_id is None:
            continue
        revisions.append({
            'id': rev_id,
            'type': tag,
            'author': node.get(_q('author'), ''),
            'date': node.get(_q('date'), ''),
            'text': _text_of(node),
            'supported': True,
        })
    for p, dele in para_marks:
        revisions.append({
            'id': dele.get(_q('id')),
            'type': 'paragraphMarkDel',
            'author': dele.get(_q('author'), ''),
            'date': dele.get(_q('date'), ''),
            'text': _text_of(p),
            'supported': True,
        })
    # flag revision elements we do not resolve (left tracked on purpose)
    known = INSERT_TAGS | DELETE_TAGS | PROP_CHANGE_TAGS | RANGE_MARKER_TAGS | {'paragraphMarkDel'}
    for _parent, node in _walk(root):
        tag = _local(node.tag)
        if tag.endswith('Change') and tag not in known and node.get(_q('id')) is not None:
            revisions.append({
                'id': node.get(_q('id')), 'type': tag,
                'author': node.get(_q('author'), ''), 'date': node.get(_q('date'), ''),
                'text': _text_of(node), 'supported': False,
            })
    revisions.sort(key=lambda r: (int(r['id']) if str(r['id']).isdigit() else 0, r['type']))
    return revisions


def _restore_old_properties(props_parent, change_node, tag):
    """Reject a property change: props_parent is the w:rPr/w:pPr holding the change;
    replace its current property children with the old ones recorded inside."""
    base = tag[:-len('Change')]  # rPrChange -> rPr, pPrChange -> pPr
    old_props = change_node.find(_q(base))
    props_parent.remove(change_node)
    if old_props is None:
        return
    for child in list(props_parent):
        props_parent.remove(child)
    for child in list(old_props):
        props_parent.append(copy.deepcopy(child))


def _merge_paragraph_into_next(root, paragraph):
    """Accept a deleted paragraph mark: join this paragraph into the next one.
    A trailing paragraph (no next sibling) simply loses the mark."""
    parent = None
    for candidate, node in _walk(root):
        if node is paragraph:
            parent = candidate
            break
    if parent is None:
        return
    siblings = list(parent)
    idx = siblings.index(paragraph)
    if idx + 1 >= len(siblings):
        ppr = paragraph.find(_q('pPr'))
        rpr = ppr.find(_q('rPr')) if ppr is not None else None
        dele = rpr.find(_q('del')) if rpr is not None else None
        if dele is not None:
            rpr.remove(dele)
        return
    nxt = siblings[idx + 1]
    remaining = [c for c in list(paragraph) if _local(c.tag) != 'pPr']
    insert_at = 1 if len(nxt) and _local(nxt[0].tag) == 'pPr' else 0
    for offset, child in enumerate(remaining):
        nxt.insert(insert_at + offset, child)
    parent.remove(paragraph)


def _resolve_tree(root, action, ids):
    """Resolve revisions in the parsed tree. action: 'accept' | 'reject'."""
    def selected(node):
        rev_id = node.get(_q('id'))
        return rev_id is not None and (ids is None or rev_id in ids)

    para_marks = _paragraph_mark_dels(root)
    skip = {id(dele) for _p, dele in para_marks}

    # 1) paragraph-mark deletions (they change paragraph structure)
    for paragraph, dele in para_marks:
        if not selected(dele):
            continue
        if action == 'reject':
            rpr = dele.getparent() if hasattr(dele, 'getparent') else None
            # ElementTree: find the rPr via the paragraph
            ppr = paragraph.find(_q('pPr'))
            rpr = ppr.find(_q('rPr')) if ppr is not None else None
            if rpr is not None:
                rpr.remove(dele)
        else:
            _merge_paragraph_into_next(root, paragraph)

    # 2) content and property revisions (paragraph-mark dels already handled)
    for parent, node in list(_walk(root)):
        if parent is None or id(node) in skip:
            continue
        tag = _local(node.tag)
        if tag in RANGE_MARKER_TAGS:
            if selected(node):
                parent.remove(node)
            continue
        if tag not in (INSERT_TAGS | DELETE_TAGS | PROP_CHANGE_TAGS):
            continue
        if not selected(node):
            continue
        if tag in INSERT_TAGS:
            if action == 'accept':
                _unwrap(parent, node)
            else:
                parent.remove(node)
        elif tag in DELETE_TAGS:
            if action == 'accept':
                parent.remove(node)
            else:
                for child in _unwrap(parent, node):
                    for desc in child.iter():
                        local = _local(desc.tag)
                        if local == 'delText':
                            desc.tag = _q('t')
                        elif local == 'delInstrText':
                            desc.tag = _q('instrText')
        else:  # property change: parent is the w:rPr / w:pPr holding the change
            if action == 'accept':
                parent.remove(node)
            else:
                _restore_old_properties(parent, node, tag)


def resolve_revisions(input_path, output_path, action, ids=None):
    """Accept or reject revisions; ids=None resolves all. Returns resolved id list."""
    if action not in ('accept', 'reject'):
        raise ValueError("action must be 'accept' or 'reject'")
    with zipfile.ZipFile(input_path) as zin:
        names = zin.namelist()
        xml_bytes = zin.read('word/document.xml')
        _register_namespaces(xml_bytes)
        root = ET.fromstring(xml_bytes)
        all_ids = _all_revision_ids(root)
        target = all_ids if ids is None else ({str(i) for i in ids} & all_ids)
        _resolve_tree(root, action, target)
        new_xml = (b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
                   + ET.tostring(root, encoding='utf-8'))
        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zout:
            for name in names:
                data = new_xml if name == 'word/document.xml' else zin.read(name)
                zout.writestr(name, data)
    return sorted(target, key=lambda x: (len(str(x)), str(x)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('command', choices=['list', 'accept', 'reject'])
    parser.add_argument('input')
    parser.add_argument('output', nargs='?')
    parser.add_argument('--ids', help='comma-separated revision ids (default: all)')
    parser.add_argument('--json', action='store_true',
                        help='machine-readable output (for API callers)')
    args = parser.parse_args(argv)

    if args.command == 'list':
        revisions = list_revisions(args.input)
        if args.json:
            print(json.dumps({'revisions': revisions}))
        else:
            for rev in revisions:
                flag = '' if rev['supported'] else '  [unsupported — left tracked]'
                print(f"id={rev['id']}  {rev['type']:<16} author={rev['author']!r} "
                      f"text={rev['text']!r}{flag}")
        return 0

    if not args.output:
        parser.error('accept/reject require an output path')
    ids = None
    if args.ids:
        ids = [part.strip() for part in args.ids.split(',') if part.strip()]
    resolved = resolve_revisions(args.input, args.output, args.command, ids)
    verb = 'accepted' if args.command == 'accept' else 'rejected'
    if args.json:
        print(json.dumps({'action': args.command, 'resolved': resolved,
                          'output': args.output}))
    else:
        print(f'{verb} revisions: {", ".join(resolved) if resolved else "(none matched)"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
