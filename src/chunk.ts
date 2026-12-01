export type Chunk = { section: string; text: string };

const MAX_CHARS = 1400;   // ≈ 350 tokens (≈ 4 characters per token)

// `onTruncate` is told how many characters were dropped from each oversized paragraph.
export function chunkText(raw: string, docTitle: string, onTruncate?: (dropped: number) => void): Chunk[] {
  const lines = raw.replace(/\r\n/g, '\n').split('\n');
  const sections: { heading: string; body: string[] }[] = [{ heading: '', body: [] }];
  const path: string[] = [];

  // 1. Split by markdown headings, tracking the heading path ("Experience > Squad").
  for (const line of lines) {
    const h = line.match(/^(#{1,6})\s+(.*)/);
    if (h) {
      path.length = h[1].length - 1;
      path[h[1].length - 1] = h[2].trim();
      sections.push({ heading: path.filter(Boolean).join(' > '), body: [] });
    } else {
      sections.at(-1)!.body.push(line);
    }
  }

  // 2. Within each section, pack paragraphs up to MAX_CHARS, carrying the last paragraph forward as overlap.
  const chunks: Chunk[] = [];
  for (const s of sections) {
    const paras = s.body.join('\n').split(/\n{2,}/).map(p => p.trim()).filter(Boolean);
    const section = [docTitle, s.heading].filter(Boolean).join(' > ');
    let buf: string[] = [];

    const flush = () => {
      if (buf.length) chunks.push({ section, text: buf.join('\n\n') });
      buf = buf.length > 1 ? [buf.at(-1)!] : [];   // overlap: keep the last paragraph
    };

    for (const p of paras) {
      if (p.length > MAX_CHARS) onTruncate?.(p.length - MAX_CHARS);
      const piece = p.length > MAX_CHARS ? p.slice(0, MAX_CHARS) : p;  // guard against huge paragraphs
      if (buf.join('\n\n').length + piece.length > MAX_CHARS) flush();
      buf.push(piece);
    }
    if (buf.length) chunks.push({ section, text: buf.join('\n\n') });
  }

  // Drop duplicates the overlap can create in tiny sections.
  return chunks.filter((c, i) => i === 0 || c.text !== chunks[i - 1].text);
}