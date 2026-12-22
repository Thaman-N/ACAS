// Run with the already-installed sandbox docx library; no npm installation.
const fs = require('node:fs');
const path = require('node:path');
const { Document, Packer, Paragraph, HeadingLevel } = require('docx');

async function main() {
  const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const output = process.argv[3];
  if (!output) throw new Error('Usage: node build.js cases.json output-directory');
  fs.mkdirSync(output, { recursive: true });
  for (const fixture of cases) {
    if (!/^nda-0[123]$/.test(fixture.id)) throw new Error('Unexpected fixture ID');
    const children = [
      new Paragraph({ text: fixture.title, heading: HeadingLevel.TITLE }),
      new Paragraph('Synthetic ACAS evaluation — fictional parties; not legal advice.'),
      ...Object.entries(fixture.clauses).flatMap(([id, text]) => [
        new Paragraph({ text: id, heading: HeadingLevel.HEADING_2 }),
        new Paragraph(text),
      ]),
    ];
    const document = new Document({
      creator: 'ACAS',
      title: fixture.title,
      styles: {
        default: {
          document: { run: { font: 'Arial', size: 22 }, paragraph: { spacing: { after: 100 } } },
          title: { run: { font: 'Arial', size: 30, bold: true }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
          heading2: { run: { font: 'Arial', size: 22, bold: true }, paragraph: { spacing: { before: 140, after: 40 }, keepNext: true } },
        },
      },
      sections: [{
        properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 } } },
        children,
      }],
    });
    fs.writeFileSync(path.join(output, `${fixture.id}.docx`), await Packer.toBuffer(document), { flag: 'wx' });
    console.log(`Created ${fixture.id}.docx`);
  }
}
main().catch((error) => { console.error(error.message); process.exitCode = 1; });
