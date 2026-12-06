import {
	HttpError,
	getDocument,
	getDocumentFile,
	indexDocument,
	ingestObject,
	listDocuments,
	removeDocument,
	unindexDocument,
	uploadDocument,
} from './documents';
import { embed } from './embed';
import { Trace, preview } from './trace';

type Handler = (req: Request, env: Env, trace: Trace, wantTrace: boolean) => Promise<Response>;

// Routes:
//   POST   /search                       question → nearest chunks        (ADMIN_TOKEN or SEARCH_TOKEN)
//   POST   /ingest                       { key, title? } → re-index a file already in R2
//   GET    /documents                    every document, newest first
//   POST   /documents                    multipart { file, title?, ingest? } → store in R2 and index it (ingest=0: don't)
//   GET    /documents/<encoded key>      metadata, extracted text and storedChunks (?raw=1 → the original file)
//   DELETE /documents/<encoded key>      remove the file, its text and its chunks
//   POST   /documents/<encoded key>/index   { title? } → (re-)ingest the stored file into the index
//   DELETE /documents/<encoded key>/index   take its chunks out of the index; the file and its text stay
export default {
	async fetch(req, env): Promise<Response> {
		const { pathname, searchParams } = new URL(req.url);
		const isSearch = req.method === 'POST' && pathname === '/search';
		if (!(await authorized(req, env, isSearch))) return new Response('Unauthorized', { status: 401 });

		const route = resolve(req.method, pathname, searchParams);
		if (!route) return new Response('Not found', { status: 404 });

		const trace = new Trace(route.op);
		const wantTrace = searchParams.get('trace') === '1';   // ?trace=1 → include every stage in the response
		let res: Response;
		try {
			res = await route.handler(req, env, trace, wantTrace);
		} catch (e) {
			const status = e instanceof HttpError ? e.status : 500;
			if (status >= 500) console.error(e);
			res = Response.json({ error: e instanceof HttpError ? e.message : String(e), ...(wantTrace && { trace }) }, { status });
		}
		res = new Response(res.body, res);   // copy, so the headers are mutable even for a streamed R2 body
		res.headers.set('X-Trace-Id', trace.id);   // search the logs for this ID to find the request
		return res;
	},
} satisfies ExportedHandler<Env>;

/**
 * ADMIN_TOKEN can do everything. SEARCH_TOKEN, if set, can only search: give that one to the public portfolio,
 * so a leak there can't delete or replace documents.
 */
async function authorized(req: Request, env: Env, searchOnly: boolean) {
	const given = req.headers.get('Authorization') ?? '';
	const tokens = [env.ADMIN_TOKEN, searchOnly ? (env as Env & { SEARCH_TOKEN?: string }).SEARCH_TOKEN : undefined];
	for (const token of tokens) if (token && (await sameText(given, `Bearer ${token}`))) return true;
	return false;
}

/** Constant-time comparison (hashing first makes the lengths equal). */
async function sameText(a: string, b: string) {
	const enc = new TextEncoder();
	const [x, y] = await Promise.all([crypto.subtle.digest('SHA-256', enc.encode(a)), crypto.subtle.digest('SHA-256', enc.encode(b))]);
	return crypto.subtle.timingSafeEqual(x, y);
}

function resolve(method: string, pathname: string, params: URLSearchParams): { op: string; handler: Handler } | undefined {
	if (method === 'POST' && pathname === '/ingest') return { op: 'ingest', handler: ingest };
	if (method === 'POST' && pathname === '/search') return { op: 'search', handler: search };

	if (pathname === '/documents') {
		if (method === 'GET')
			return { op: 'documents.list', handler: async (_req, env, trace) => Response.json(await listDocuments(env, trace)) };
		if (method === 'POST')
			return {
				op: 'documents.upload',
				handler: async (req, env, trace, wantTrace) =>
					Response.json({ ...(await uploadDocument(req, env, trace)), ...(wantTrace && { trace }) }, { status: 201 }),
			};
	}

	if (pathname.startsWith('/documents/')) {
		// The key is one encoded segment (its slashes are %2F), so a literal "/index" after it is the sub-resource.
		let rest = pathname.slice('/documents/'.length);
		const isIndex = rest.endsWith('/index');
		if (isIndex) rest = rest.slice(0, -'/index'.length);
		let key: string;
		try {
			key = decodeURIComponent(rest);
		} catch {
			return undefined;
		}
		if (isIndex && method === 'POST')
			return {
				op: 'documents.index',
				handler: async (req, env, trace, wantTrace) => {
					const body = await req.json<{ title?: string }>().catch(() => ({}) as { title?: string });
					return Response.json({ ...(await indexDocument(env, key, body.title, trace)), ...(wantTrace && { trace }) });
				},
			};
		if (isIndex && method === 'DELETE')
			return {
				op: 'documents.unindex',
				handler: async (_req, env, trace, wantTrace) =>
					Response.json({ document: await unindexDocument(env, key, trace), ...(wantTrace && { trace }) }),
			};
		if (isIndex) return undefined;
		if (method === 'GET' && params.get('raw') === '1')
			return { op: 'documents.file', handler: async (_req, env) => getDocumentFile(env, key) };
		if (method === 'GET')
			return {
				op: 'documents.get',
				handler: async (_req, env, trace, wantTrace) =>
					Response.json({ ...(await getDocument(env, key, trace)), ...(wantTrace && { trace }) }),
			};
		if (method === 'DELETE')
			return {
				op: 'documents.delete',
				handler: async (_req, env, trace, wantTrace) => {
					await removeDocument(env, key, trace);
					return Response.json({ key, deleted: true, ...(wantTrace && { trace }) });
				},
			};
	}
	return undefined;
}

// ---------- INGEST: re-index a file that is already in R2 ----------
async function ingest(req: Request, env: Env, trace: Trace, wantTrace: boolean) {
	const { key, title } = await trace.stage('parse_request', async (info) => {
		const body = await req.json<{ key: string; title?: string }>();
		Object.assign(info, { key: body.key, title: body.title });
		return body;
	});
	const { chunks } = await ingestObject(env, key, title, trace);
	return Response.json({ key, chunks: chunks.length, preview: chunks.slice(0, 3), ...(wantTrace && { trace }) });
}

// ---------- SEARCH: question → embedding → nearest chunks ----------
async function search(req: Request, env: Env, trace: Trace, wantTrace: boolean) {
	const { question, topK = 5 } = await trace.stage('parse_request', async (info) => {
		const body = await req.json<{ question: string; topK?: number }>();
		Object.assign(info, { question: body.question, topK: body.topK });
		return body;
	});
	if (!question?.trim()) throw new HttpError(400, 'question is required');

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
			hits: r.matches.map((m) => ({
				id: m.id,
				score: Number(m.score.toFixed(3)),
				source: m.metadata?.source,
				section: preview(String(m.metadata?.section ?? '')),
				preview: preview(String(m.metadata?.text ?? '')),
			})),
		});
		return r;
	});

	const results = res.matches.map((m) => ({
		id: m.id,
		score: Number(m.score.toFixed(3)),
		section: m.metadata?.section,
		text: m.metadata?.text,
	}));
	// Without ?trace=1 the response stays a plain array, as before.
	return Response.json(wantTrace ? { results, trace } : results);
}
