import { describe, it, expect } from 'vitest';
import { chunkText, CHUNK_SIZE } from '../src/chunk';

describe('chunkText', () => {
	it('keeps the heading path and ignores # lines inside code fences', async () => {
		const md = '# CV\n\nIntro.\n\n## Experience\n\n### Squad\n\nBuilt things.\n\n```sh\n# not a heading\nnpm i\n```\n\n## Skills\n\nTypeScript.';
		const chunks = await chunkText(md, 'Doc');
		expect(chunks.map((c) => c.section)).toEqual(['Doc > CV', 'Doc > CV > Experience > Squad', 'Doc > CV > Skills']);
		expect(chunks[1].text).toContain('# not a heading');
	});

	it('splits long sections without dropping text, at word boundaries, with overlap', async () => {
		const words = Array.from({ length: 1200 }, (_, i) => `word${i}`);
		const chunks = await chunkText(`# Long\n\n${words.join(' ')}`, 'Doc');
		expect(chunks.length).toBeGreaterThan(1);
		for (const c of chunks) expect(c.text.length).toBeLessThanOrEqual(CHUNK_SIZE);
		const all = chunks.map((c) => c.text).join(' ');
		for (const w of words) expect(all).toMatch(new RegExp(`\\b${w}\\b`));
		const lastOfFirst = chunks[0].text.split(' ').at(-1)!;
		expect(chunks[1].text).toContain(lastOfFirst);   // overlap
	});

	it('treats plain text as one untitled section', async () => {
		const chunks = await chunkText('# just a line\n\nmore', 'Notes', 'text');
		expect(chunks).toEqual([{ section: 'Notes', text: '# just a line\n\nmore' }]);
	});
});
