import { MarkdownTextSplitter, RecursiveCharacterTextSplitter } from '@langchain/textsplitters';

export type Chunk = { section: string; text: string };
export type ChunkFormat = 'markdown' | 'text';

// Small chunks keep each vector about one thing (a role, a project, a skill set), so a question matches the
// passage that answers it instead of a long chunk where the answer is diluted by everything around it.
export const CHUNK_SIZE = 600;     // ≈ 150 tokens (≈ 4 characters per token)
export const CHUNK_OVERLAP = 100;  // carried into the next chunk so a sentence cut at a boundary is still found whole

const splitters = {
	// Splits on headings, code fences, horizontal rules, then paragraphs, lines, words.
	markdown: new MarkdownTextSplitter({ chunkSize: CHUNK_SIZE, chunkOverlap: CHUNK_OVERLAP }),
	// Splits on paragraphs, then lines, then words.
	text: new RecursiveCharacterTextSplitter({ chunkSize: CHUNK_SIZE, chunkOverlap: CHUNK_OVERLAP }),
};

/**
 * Splits a document into chunks no longer than CHUNK_SIZE. Markdown is first cut at its headings, so every chunk
 * stays inside one section and carries that section's heading path ("CV > Experience > Squad"); LangChain's
 * splitter then cuts long sections at the most natural boundary it can find. Nothing is truncated.
 */
export async function chunkText(raw: string, docTitle: string, format: ChunkFormat = 'markdown'): Promise<Chunk[]> {
	const text = raw.replace(/\r\n/g, '\n');
	const sections = format === 'markdown' ? splitByHeadings(text) : [{ heading: '', body: text }];
	const chunks: Chunk[] = [];
	for (const s of sections) {
		if (!s.body.trim()) continue;
		const section = [docTitle, s.heading].filter(Boolean).join(' > ');
		for (const piece of await splitters[format].splitText(s.body)) {
			const t = piece.trim();
			if (t) chunks.push({ section, text: t });
		}
	}
	return chunks;
}

/** Cuts Markdown at its headings, tracking the heading path. Lines inside ``` or ~~~ fences are never headings. */
function splitByHeadings(text: string): { heading: string; body: string }[] {
	const sections: { heading: string; body: string[] }[] = [{ heading: '', body: [] }];
	const path: string[] = [];
	let fence: string | null = null;

	for (const line of text.split('\n')) {
		const f = line.match(/^\s{0,3}(`{3,}|~{3,})/);
		if (f) {
			if (!fence) fence = f[1][0];
			else if (f[1][0] === fence) fence = null;
		}
		const h = !fence && !f ? line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/) : null;
		if (h) {
			const level = h[1].length;
			path.length = level - 1;
			path[level - 1] = h[2].trim();
			sections.push({ heading: path.filter(Boolean).join(' > '), body: [] });
		} else {
			sections.at(-1)!.body.push(line);
		}
	}
	return sections.map((s) => ({ heading: s.heading, body: s.body.join('\n') }));
}
