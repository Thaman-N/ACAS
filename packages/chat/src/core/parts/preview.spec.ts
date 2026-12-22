import { getPreviewKind, isRenderableOfficeFile } from './preview';

/**
 * Preview-kind contract. Regression: a bare `mime.includes('xml')` check matched
 * 'openxmlformats' inside OOXML mime types, routing binary docx/xlsx/pptx bytes
 * through the text preview (mojibake in the dialog). XML must match exactly or
 * via the RFC 3023 '+xml' suffix.
 */
describe('getPreviewKind', () => {
  const DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
  const XLSX = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet';
  const PPTX = 'application/vnd.openxmlformats-officedocument.presentationml.presentation';

  it('does not route OOXML binary formats through the text preview', () => {
    expect(getPreviewKind('doc.docx', DOCX, 'local')).toBe(false);
    expect(getPreviewKind('sheet.xlsx', XLSX, 'local')).toBe(false);
    expect(getPreviewKind('deck.pptx', PPTX, 'local')).toBe(false);
  });

  it('still previews real XML media types as text', () => {
    expect(getPreviewKind('data.xml', 'application/xml', 'local')).toBe('text');
    expect(getPreviewKind('data.xml', 'text/xml', 'local')).toBe('text');
    expect(getPreviewKind('icon.svg', 'image/svg+xml', 'local')).toBe('text');
  });

  it('keeps pdf, text, and extension fallbacks intact', () => {
    expect(getPreviewKind('a.pdf', 'application/pdf', 'local')).toBe('pdf');
    expect(getPreviewKind('a.txt', 'text/plain', 'local')).toBe('text');
    expect(getPreviewKind('a.md', undefined, 'local')).toBe('text');
    expect(getPreviewKind('a.docx', undefined, 'local')).toBe(false);
    expect(getPreviewKind('a.bin', 'application/octet-stream', 'local')).toBe(false);
  });
});

describe('isRenderableOfficeFile', () => {
  const DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document';
  const PPTX = 'application/vnd.openxmlformats-officedocument.presentationml.presentation';
  const XLSX = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet';

  it('accepts docx and pptx with their exact mime types', () => {
    expect(isRenderableOfficeFile('a.docx', DOCX)).toBe(true);
    expect(isRenderableOfficeFile('deck.pptx', PPTX)).toBe(true);
    expect(isRenderableOfficeFile('a.docx', `${DOCX}; charset=binary`)).toBe(true);
  });

  it('rejects mismatched mime, unsupported office formats, and non-office files', () => {
    expect(isRenderableOfficeFile('a.docx', PPTX)).toBe(false);
    expect(isRenderableOfficeFile('a.pptx', DOCX)).toBe(false);
    expect(isRenderableOfficeFile('sheet.xlsx', XLSX)).toBe(false);
    expect(isRenderableOfficeFile('a.docx')).toBe(false);
    expect(isRenderableOfficeFile('a.docx', 'application/octet-stream')).toBe(false);
    expect(isRenderableOfficeFile('notes.txt', 'text/plain')).toBe(false);
    expect(isRenderableOfficeFile('a.pdf', 'application/pdf')).toBe(false);
  });
});
