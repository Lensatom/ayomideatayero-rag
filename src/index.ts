import { chunkText } from './chunk';
import { embed } from './embed';
import { Trace, preview } from './trace';

const MAX_CHUNKS_PER_FILE = 300;
const DELETE_BATCH = 100;   // Vectorize rejects deleteByIds calls with more IDs than this (error 40007)

export default {
	async fetch(req, env): Promise<Response> {
		// if (req.headers.get('Authorization') !== `Bearer ${env.ADMIN_TOKEN}`)
		// 	return new Response('Unauthorized', { status: 401 });

		const { pathname, searchParams } = new URL(req.url);
		const handler = req.method === 'POST' ? { '/ingest': ingest, '/search': search }[pathname] : undefined;
		if (!handler) return new Response('Not found', { status: 404 });

		const trace = new Trace(pathname.slice(1));
		const wantTrace = searchParams.get('trace') === '1';   // ?trace=1 → include every stage in the response
		let res: Response;
		try {
			res = await handler(req, env, trace, wantTrace);
		} catch (e) {
			console.error(e);
			res = Response.json({ error: String(e), ...(wantTrace && { trace }) }, { status: 500 });
		}
		res.headers.set('X-Trace-Id', trace.id);   // search the logs for this ID to find the request
		return res;
	},
} satisfies ExportedHandler<Env>;

// ---------- INGEST: R2 file → text → chunks → embeddings → Vectorize ----------
async function ingest(req: Request, env: Env, trace: Trace, wantTrace: boolean) {
	const { key, title } = await trace.stage('parse_request', async (info) => {
		const body = await req.json<{ key: string; title?: string }>();
		Object.assign(info, { key: body.key, title: body.title });
		return body;
	});

	const obj = await trace.stage('fetch_object', async (info) => {
		const o = await env.DOCS.get(key);
		Object.assign(info, { found: !!o, bytes: o?.size, contentType: o?.httpMetadata?.contentType });
		return o;
	});
	if (!obj) return Response.json({ error: `No object at key "${key}"`, ...(wantTrace && { trace }) }, { status: 404 });

	const text = await trace.stage('extract_text', async (info) => {
		const t = await extractText(env, key, obj, info);
		Object.assign(info, { chars: t.length, preview: preview(t, 300) });
		if (t.trim().length < 50) throw new Error('Almost no text extracted. Is this a scanned PDF?');
		return t;
	});

	const chunks = await trace.stage('chunk', (info) => {
		let truncatedParagraphs = 0;
		let droppedChars = 0;
		const out = chunkText(text, title ?? key, (dropped) => {
			truncatedParagraphs++;
			droppedChars += dropped;
		});
		Object.assign(info, {
			count: out.length,
			truncatedParagraphs,
			droppedChars,
			chunks: out.map((c, i) => ({ i, section: preview(c.section), chars: c.text.length, preview: preview(c.text) })),
		});
		if (out.length > MAX_CHUNKS_PER_FILE) throw new Error(`Too many chunks (${out.length})`);
		return out;
	});

	// What gets embedded = section path + text. The heading context makes "Squad" findable.
	const vectors = await trace.stage('embed', async (info) => {
		const v = await embed(env, chunks.map(c => `${c.section}\n\n${c.text}`), trace);
		Object.assign(info, { vectors: v.length, dims: v[0]?.length });
		return v;
	});

	// Deterministic IDs (file hash + position): re-ingesting the same file overwrites instead of duplicating.
	const prefix = await idPrefix(key);
	await trace.stage('upsert', async (info) => {
		Object.assign(info, { idPrefix: prefix, vectors: chunks.length });
		const res: any = await env.VECTORIZE.upsert(chunks.map((c, i) => ({
			id: `${prefix}-${i}`,
			values: vectors[i],
			metadata: { source: key, section: c.section, text: c.text },
		})));
		info.mutationId = res?.mutationId;   // Vectorize applies writes asynchronously; this identifies the write
	});

	// If the file got shorter, remove the leftover chunk IDs from the previous version.
	const stale = Array.from({ length: MAX_CHUNKS_PER_FILE - chunks.length }, (_, i) => `${prefix}-${chunks.length + i}`);
	if (stale.length) {
		await trace.stage('delete_stale', async (info) => {
			Object.assign(info, { candidateIds: stale.length, first: stale[0], last: stale.at(-1) });
			const mutationIds: string[] = [];
			info.mutationIds = mutationIds;   // set up front, so batches that succeeded are traced even if a later one throws
			for (let i = 0; i < stale.length; i += DELETE_BATCH) {
				const res: any = await env.VECTORIZE.deleteByIds(stale.slice(i, i + DELETE_BATCH));
				mutationIds.push(res?.mutationId);
			}
		});
	}

	return Response.json({ key, chunks: chunks.length, preview: chunks.slice(0, 3), ...(wantTrace && { trace }) });
}

async function extractText(env: Env, key: string, obj: R2ObjectBody, info: Record<string, unknown>): Promise<string> {
	if (/\.(md|markdown|txt)$/i.test(key)) {
		info.method = 'plain_text';
		return obj.text();
	}
	// PDF, DOCX, HTML, etc. → Markdown, converted on Cloudflare's side.
	info.method = 'toMarkdown';
	// The Blob must carry a MIME type: without one, toMarkdown throws "Too small: expected string to have >=1 characters".
	const type = obj.httpMetadata?.contentType;
	info.sentType = type;
	if (!type) throw new Error(`R2 object "${key}" has no content type; re-upload it with one (e.g. application/pdf)`);
	const result: any = await env.AI.toMarkdown({ name: key.split('/').pop()!, blob: new Blob([await obj.arrayBuffer()], { type }) });
	const doc = Array.isArray(result) ? result[0] : result;
	Object.assign(info, { format: doc?.format, mimeType: doc?.mimeType, tokens: doc?.tokens });
	if (doc?.format === 'error') throw new Error(`Conversion failed: ${doc.error ?? 'unknown'}`);
	return doc?.data ?? '';
}

async function idPrefix(key: string) {
	const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key));
	return [...new Uint8Array(hash)].slice(0, 6).map(b => b.toString(16).padStart(2, '0')).join('');  // IDs must stay short
}

// ---------- SEARCH: question → embedding → nearest chunks ----------
async function search(req: Request, env: Env, trace: Trace, wantTrace: boolean) {
	const { question, topK = 5 } = await trace.stage('parse_request', async (info) => {
		const body = await req.json<{ question: string; topK?: number }>();
		Object.assign(info, { question: body.question, topK: body.topK });
		return body;
	});
	if (!question?.trim())
		return Response.json({ error: 'question is required', ...(wantTrace && { trace }) }, { status: 400 });

	const [qVec] = await trace.stage('embed', async (info) => {
		const v = await embed(env, [question], trace);
		Object.assign(info, { vectors: v.length, dims: v[0]?.length });
		return v;
	});

	const res = await trace.stage('vector_query', async (info) => {
		const k = Math.min(topK, 20);          // returning full metadata caps topK at 20
		info.topK = k;
		const r = await env.VECTORIZE.query(qVec, { topK: k, returnMetadata: 'all' });
		Object.assign(info, {
			matches: r.matches.length,
			topScore: r.matches[0]?.score,
			hits: r.matches.map(m => ({
				id: m.id,
				score: Number(m.score.toFixed(3)),
				source: m.metadata?.source,
				section: preview(String(m.metadata?.section ?? '')),
				preview: preview(String(m.metadata?.text ?? '')),
			})),
		});
		return r;
	});

	const results = res.matches.map(m => ({
		id: m.id,
		score: Number(m.score.toFixed(3)),
		section: m.metadata?.section,
		text: m.metadata?.text,
	}));
	// Without ?trace=1 the response stays a plain array, as before.
	return Response.json(wantTrace ? { results, trace } : results);
}
