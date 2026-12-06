import { describe, it, expect } from 'vitest';
import worker from '../src/index';

const DOC = `# About\n\n${'Intro paragraph long enough to pass the check. '.repeat(3)}\n\n# Long\n\n${'x'.repeat(2000)}`;

function fakeEnv(overrides: Record<string, unknown> = {}) {
	return {
		AI: { run: async (_m: string, { text }: { text: string[] }) => ({ data: text.map(() => new Array(1024).fill(0.1)) }) },
		DOCS: { get: async (k: string) => (k === 'cv.md' ? { size: DOC.length, text: async () => DOC } : null) },
		VECTORIZE: {
			upsert: async () => ({ mutationId: 'up-1' }),
			deleteByIds: async () => ({ mutationId: 'del-1' }),
			query: async () => ({ count: 1, matches: [{ id: 'a-0', score: 0.87654, metadata: { source: 'cv.md', section: 'CV', text: 'hi' } }] }),
		},
		ADMIN_TOKEN: 'test-token',
		...overrides,
	} as unknown as Env;
}

const post = (path: string, body: unknown, env = fakeEnv()) =>
	worker.fetch(new Request(`http://x${path}`, { method: 'POST', headers: { Authorization: 'Bearer test-token' }, body: JSON.stringify(body) }) as any, env);

const names = (trace: any) => trace.stages.map((s: any) => s.stage);

describe('stage tracing', () => {
	it('reports every ingest stage', async () => {
		const res = await post('/ingest?trace=1', { key: 'cv.md' });
		const { trace, chunks } = await res.json<any>();
		expect(names(trace)).toEqual(['parse_request', 'fetch_object', 'extract_text', 'chunk', 'embed.batch', 'embed', 'upsert', 'delete_stale']);
		expect(trace.stages.find((s: any) => s.stage === 'chunk').info).toMatchObject({ count: chunks, format: 'markdown' });
		expect(trace.stages.find((s: any) => s.stage === 'upsert').info.mutationId).toBe('up-1');
		expect(res.headers.get('X-Trace-Id')).toBe(trace.id);
	});

	it('reports every search stage', async () => {
		const { results, trace } = await (await post('/search?trace=1', { question: 'who?' })).json<any>();
		expect(names(trace)).toEqual(['parse_request', 'embed.batch', 'embed', 'vector_query']);
		expect(results[0].score).toBe(0.877);
	});

	it('leaves default response shapes unchanged', async () => {
		expect(await (await post('/search', { question: 'who?' })).json()).toBeInstanceOf(Array);
		expect(await (await post('/ingest', { key: 'cv.md' })).json()).not.toHaveProperty('trace');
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
		(env as any).DOCS = { get: async () => ({ size: 3, httpMetadata: { contentType: 'application/pdf' }, arrayBuffer: async () => new ArrayBuffer(3) }) };
		expect((await post('/ingest', { key: 'cv.pdf' }, env)).status).toBe(200);
		expect(sent).toBe('application/pdf');
	});

	it('deletes stale chunk IDs in batches Vectorize accepts', async () => {
		const batches: string[][] = [];
		let upserted: string[] = [];
		const env = fakeEnv({
			VECTORIZE: {
				upsert: async (v: { id: string }[]) => ((upserted = v.map((x) => x.id)), { mutationId: 'up-1' }),
				deleteByIds: async (ids: string[]) => {
					if (ids.length > 100) throw new Error('VECTOR_DELETE_ERROR (code = 40007)');
					batches.push(ids);
					return { mutationId: `del-${batches.length}` };
				},
			},
		});
		const res = await post('/ingest?trace=1', { key: 'cv.md' }, env);
		expect(res.status).toBe(200);
		// Together, the written and deleted IDs cover all 300 slots exactly once.
		expect(new Set([...upserted, ...batches.flat()]).size).toBe(300);
		expect(upserted.length + batches.flat().length).toBe(300);
		const { trace } = await res.json<any>();
		expect(trace.stages.at(-1).info.mutationIds).toEqual(['del-1', 'del-2', 'del-3']);
	});

	it('keeps 404 for a missing object', async () => {
		const res = await post('/ingest?trace=1', { key: 'nope.md' });
		expect(res.status).toBe(404);
		expect(names((await res.json<any>()).trace)).toEqual(['parse_request', 'fetch_object']);
	});
});
