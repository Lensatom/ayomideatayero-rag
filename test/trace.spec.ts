import { describe, it, expect } from 'vitest';
import worker from '../src/index';

const DOC = `# About\n\n${'Intro paragraph long enough to pass the check. '.repeat(3)}\n\n# Long\n\n${'x'.repeat(2000)}`;

type Stored = { body: string | ArrayBuffer; customMetadata?: Record<string, string>; httpMetadata?: { contentType?: string } };

/** An in-memory R2 bucket: enough of get/head/put/delete for ingest, unindex and delete. */
function fakeBucket(initial: Record<string, Stored>) {
	const objects = new Map(Object.entries(initial));
	const view = (key: string, o: Stored) => {
		const size = typeof o.body === 'string' ? o.body.length : o.body.byteLength;
		return {
			key, size, uploaded: new Date(0), customMetadata: o.customMetadata ?? {}, httpMetadata: o.httpMetadata ?? {},
			text: async () => (typeof o.body === 'string' ? o.body : new TextDecoder().decode(o.body)),
			arrayBuffer: async () => (typeof o.body === 'string' ? new TextEncoder().encode(o.body).buffer : o.body),
		};
	};
	return {
		objects,
		get: async (k: string) => (objects.has(k) ? view(k, objects.get(k)!) : null),
		head: async (k: string) => (objects.has(k) ? view(k, objects.get(k)!) : null),
		put: async (k: string, body: string, opts: Omit<Stored, 'body'> = {}) => void objects.set(k, { body, ...opts }),
		delete: async (keys: string | string[]) => [keys].flat().forEach((k) => objects.delete(k)),
	};
}

/** Records every upserted and deleted ID; deleteByIds rejects more than 100 IDs, as Vectorize does. */
function fakeVectorize() {
	const upserted: string[] = [];
	const deleted: string[][] = [];
	return {
		upserted,
		deleted,
		upsert: async (v: { id: string }[]) => (upserted.push(...v.map((x) => x.id)), { mutationId: 'up-1' }),
		deleteByIds: async (ids: string[]) => {
			if (ids.length > 100) throw new Error('VECTOR_DELETE_ERROR (code = 40007)');
			deleted.push(ids);
			return { mutationId: `del-${deleted.length}` };
		},
		getByIds: async () => [],
		query: async () => ({ count: 1, matches: [{ id: 'a-0', score: 0.87654, metadata: { source: 'rag/cv.md', section: 'CV', text: 'hi' } }] }),
	};
}

function fakeEnv(overrides: Record<string, unknown> = {}) {
	return {
		ADMIN_TOKEN: 'test-token',
		AI: { run: async (_m: string, { text }: { text: string[] }) => ({ data: text.map(() => new Array(1024).fill(0.1)) }) },
		DOCS: fakeBucket({ 'rag/cv.md': { body: DOC } }),
		VECTORIZE: fakeVectorize(),
		...overrides,
	} as unknown as Env & { DOCS: ReturnType<typeof fakeBucket>; VECTORIZE: ReturnType<typeof fakeVectorize> };
}

const send = (method: string, path: string, body: unknown, env: Env) =>
	worker.fetch(
		new Request(`http://x${path}`, { method, headers: { Authorization: 'Bearer test-token' }, body: body === undefined ? undefined : JSON.stringify(body) }) as any,
		env,
	);
const post = (path: string, body: unknown, env: Env = fakeEnv()) => send('POST', path, body, env);
const docPath = (key: string) => `/documents/${encodeURIComponent(key)}`;
const indexIds = (ids: string[]) => ids.map((id) => Number(id.split('-').pop())).sort((a, b) => a - b);
const range = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => from + i);

const names = (trace: any) => trace.stages.map((s: any) => s.stage);

describe('stage tracing', () => {
	it('reports every ingest stage', async () => {
		const res = await post('/ingest?trace=1', { key: 'rag/cv.md' });
		const { trace, chunks } = await res.json<any>();
		expect(names(trace)).toEqual([
			'parse_request', 'fetch_object', 'extract_text', 'chunk', 'embed.batch', 'embed', 'previous_chunks', 'upsert', 'delete_stale', 'store_text',
		]);
		expect(trace.stages.find((s: any) => s.stage === 'chunk').info).toMatchObject({ count: chunks, format: 'markdown' });
		expect(trace.stages.find((s: any) => s.stage === 'upsert').info.mutationIds).toEqual(['up-1']);
		expect(res.headers.get('X-Trace-Id')).toBe(trace.id);
	});

	it('reports every search stage', async () => {
		const { results, trace } = await (await post('/search?trace=1', { question: 'who?' })).json<any>();
		expect(names(trace)).toEqual(['parse_request', 'embed.batch', 'embed', 'vector_query']);
		expect(results[0].score).toBe(0.877);
	});

	it('leaves default response shapes unchanged', async () => {
		expect(await (await post('/search', { question: 'who?' })).json()).toBeInstanceOf(Array);
		expect(await (await post('/ingest', { key: 'rag/cv.md' })).json()).not.toHaveProperty('trace');
	});

	it('shows which stage failed', async () => {
		const env = fakeEnv({ VECTORIZE: { query: async () => { throw new Error('index down'); } } });
		const res = await post('/search?trace=1', { question: 'who?' }, env);
		expect(res.status).toBe(500);
		const { trace } = await res.json<any>();
		expect(trace.stages.at(-1)).toMatchObject({ stage: 'vector_query', status: 'error', error: 'Error: index down' });
	});

	it('sends the content type to toMarkdown', async () => {
		let sent: string | undefined;
		const env = fakeEnv();
		Object.assign(env.AI, { toMarkdown: async (d: { blob: Blob }) => ((sent = d.blob.type), { format: 'markdown', data: DOC }) });
		(env as any).DOCS = fakeBucket({ 'rag/cv.pdf': { body: new ArrayBuffer(3), httpMetadata: { contentType: 'application/pdf' } } });
		expect((await post('/ingest', { key: 'rag/cv.pdf' }, env)).status).toBe(200);
		expect(sent).toBe('application/pdf');
	});

	it('without a recorded count, cleans up to the old cap of 300, in batches Vectorize accepts', async () => {
		const env = fakeEnv();
		const res = await post('/ingest?trace=1', { key: 'rag/cv.md' }, env);
		expect(res.status).toBe(200);
		const { upserted, deleted } = env.VECTORIZE;
		// Together, the written and deleted IDs cover all 300 slots exactly once.
		expect(indexIds([...upserted, ...deleted.flat()])).toEqual(range(0, 300));
		const { trace } = await res.json<any>();
		expect(trace.stages.find((s: any) => s.stage === 'delete_stale').info.mutationIds).toEqual(['del-1', 'del-2', 'del-3']);
		expect(env.DOCS.objects.get('_extracted/rag/cv.md')!.customMetadata).toMatchObject({ chunks: String(upserted.length) });
	});

	it('with a recorded count, deletes exactly the chunks past the new end', async () => {
		const env = fakeEnv();
		env.DOCS.objects.set('_extracted/rag/cv.md', { body: DOC, customMetadata: { chunks: '40', ingestedAt: 'then' } });
		await post('/ingest', { key: 'rag/cv.md' }, env);
		const n = env.VECTORIZE.upserted.length;
		expect(indexIds(env.VECTORIZE.deleted.flat())).toEqual(range(n, 40));
	});

	it('deletes nothing when the file grew', async () => {
		const env = fakeEnv();
		env.DOCS.objects.set('_extracted/rag/cv.md', { body: DOC, customMetadata: { chunks: '1', ingestedAt: 'then' } });
		const { trace } = await (await post('/ingest?trace=1', { key: 'rag/cv.md' }, env)).json<any>();
		expect(names(trace)).not.toContain('delete_stale');
		expect(env.VECTORIZE.deleted).toEqual([]);
	});

	it('a failed ingest leaves a record that covers what it may have written', async () => {
		const env = fakeEnv();
		env.DOCS.objects.set('_extracted/rag/cv.md', { body: DOC, customMetadata: { chunks: '2', ingestedAt: 'then' } });
		env.VECTORIZE.upsert = async () => { throw new Error('index down'); };
		expect((await post('/ingest', { key: 'rag/cv.md' }, env)).status).toBe(500);
		const written = Number(env.DOCS.objects.get('_extracted/rag/cv.md')!.customMetadata!.written);
		expect(written).toBeGreaterThan(2);   // the new version has more chunks than the old one

		// Deleting the document then removes all of them.
		expect((await send('DELETE', docPath('rag/cv.md'), undefined, env)).status).toBeLessThan(300);
		expect(indexIds(env.VECTORIZE.deleted.flat())).toEqual(range(0, written));
		expect(env.DOCS.objects.has('rag/cv.md')).toBe(false);
	});

	it('unindex deletes exactly the recorded chunks, and a later ingest deletes none', async () => {
		const env = fakeEnv();
		env.DOCS.objects.set('_extracted/rag/cv.md', { body: DOC, customMetadata: { chunks: '7', ingestedAt: 'then' } });
		expect((await send('DELETE', `${docPath('rag/cv.md')}/index`, undefined, env)).status).toBe(200);
		expect(indexIds(env.VECTORIZE.deleted.flat())).toEqual(range(0, 7));
		env.VECTORIZE.deleted.length = 0;
		await post('/ingest', { key: 'rag/cv.md' }, env);
		expect(env.VECTORIZE.deleted).toEqual([]);
	});

	it('keeps 404 for a missing object', async () => {
		const res = await post('/ingest?trace=1', { key: 'rag/nope.md' });
		expect(res.status).toBe(404);
		expect(names((await res.json<any>()).trace)).toEqual(['parse_request', 'fetch_object']);
	});
});
