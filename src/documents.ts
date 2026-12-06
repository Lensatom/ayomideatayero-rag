// ---------- DOCUMENTS: list, upload, read, index, unindex and delete the files the RAG answers from ----------
// The R2 bucket is the source of truth: every object under DOCS_PREFIX is a document (the bucket holds other things,
// like blogs/, which this API never touches). A document need not be in the index: it can be uploaded without
// ingesting it, ingested (again) at any time, and taken out of the index while the file stays.
// For each one, under EXTRACTED_PREFIX, we keep the text extracted from it, with its index state in the custom
// metadata: { chunks, ingestedAt } after an ingest, { indexed: '0', unindexedAt } after it was taken out.
// While an ingest is writing, `written` holds the most chunk IDs the file can have in Vectorize, so a failed ingest
// still leaves an exact record of what to delete. A file's chunk IDs are always 0…n-1 (see idPrefix).

import { chunkText } from './chunk';
import { embed } from './embed';
import { Trace, preview } from './trace';

export const MAX_CHUNKS_PER_FILE = 1000;
/** The old cap. Files ingested before chunk counts were recorded have at most this many, so it bounds their cleanup. */
const LEGACY_MAX_CHUNKS = 300;
const UPSERT_BATCH = 1000;  // Vectorize's per-call upsert limit from a Worker
const DELETE_BATCH = 100;   // Vectorize rejects deleteByIds calls with more IDs than this (error 40007)
const GET_BATCH = 20;       // getByIds has no documented cap; stay small, since every vector comes back with its values
export const DOCS_PREFIX = 'rag/';
export const EXTRACTED_PREFIX = '_extracted/';   // + the document's key, e.g. _extracted/rag/cv.pdf
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

/** File types we accept for upload, by extension, with the MIME type toMarkdown needs. */
const UPLOAD_TYPES: Record<string, string> = {
	pdf: 'application/pdf',
	docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
	md: 'text/markdown',
	markdown: 'text/markdown',
	txt: 'text/plain',
	html: 'text/html',
	htm: 'text/html',
};

/** Thrown for a request we refuse; the router turns it into a JSON error with this status. */
export class HttpError extends Error {
	constructor(readonly status: number, message: string) {
		super(message);
	}
}

export type DocumentInfo = {
	key: string;
	title: string;
	contentType: string | null;
	size: number;
	uploadedAt: string;
	/** Whether the file's chunks are in the Vectorize index, i.e. whether the chatbot can answer from it. */
	indexed: boolean;
	/** Chunks written at the last ingest; null when not indexed, or ingested before this was recorded. */
	chunks: number | null;
	ingestedAt: string | null;
};

export type StoredChunk = { id: string; index: number; section: string; text: string };

const defaultTitle = (key: string) => key.split('/').pop()!.replace(/\.[^.]+$/, '');

function toInfo(obj: R2Object, extracted: R2Object | undefined, indexed: boolean): DocumentInfo {
	const chunks = Number(extracted?.customMetadata?.chunks);
	return {
		key: obj.key,
		title: obj.customMetadata?.title || defaultTitle(obj.key),
		contentType: obj.httpMetadata?.contentType ?? null,
		size: obj.size,
		uploadedAt: obj.uploaded.toISOString(),
		indexed,
		chunks: indexed && Number.isInteger(chunks) ? chunks : null,
		ingestedAt: (indexed && extracted?.customMetadata?.ingestedAt) || null,
	};
}

/**
 * Whether a document's chunks are in Vectorize. An ingest or an unindex records it on the extracted text; a file
 * without that record (put into R2 directly, or ingested before the text was kept) is indexed if its first chunk is.
 */
async function isIndexed(env: Env, key: string, extracted: R2Object | undefined | null): Promise<boolean> {
	const meta = extracted?.customMetadata;
	if (meta?.ingestedAt) return true;
	if (meta?.indexed === '0') return false;
	const prefix = await idPrefix(key);
	return (await env.VECTORIZE.getByIds([`${prefix}-0`])).length > 0;
}

async function headDocument(env: Env, key: string) {
	assertDocumentKey(key);
	const obj = await env.DOCS.head(key);
	if (!obj) throw new HttpError(404, `No document at key "${key}"`);
	return obj;
}

/** A document is a file under DOCS_PREFIX; "rag/" itself (a folder marker) and anything elsewhere are not. */
const isDocumentKey = (key: string) => key.startsWith(DOCS_PREFIX) && key.length > DOCS_PREFIX.length && !key.endsWith('/');

export function assertDocumentKey(key: string) {
	if (!isDocumentKey(key)) throw new HttpError(400, `"${key}" is not a document key (documents live under ${DOCS_PREFIX})`);
}

// ---------- ingest: R2 file → text → chunks → embeddings → Vectorize ----------

export async function ingestObject(env: Env, key: string, title: string | undefined, trace: Trace) {
	assertDocumentKey(key);
	const obj = await trace.stage('fetch_object', async (info) => {
		const o = await env.DOCS.get(key);
		Object.assign(info, { found: !!o, bytes: o?.size, contentType: o?.httpMetadata?.contentType });
		return o;
	});
	if (!obj) throw new HttpError(404, `No object at key "${key}"`);

	const text = await trace.stage('extract_text', async (info) => {
		const t = await extractText(env, key, obj, info);
		Object.assign(info, { chars: t.length, preview: preview(t, 300) });
		if (t.trim().length < 50) throw new HttpError(422, 'Almost no text could be extracted. Is this a scanned PDF?');
		return t;
	});

	const chunks = await trace.stage('chunk', async (info) => {
		const format = /\.txt$/i.test(key) ? 'text' : 'markdown';   // everything else is Markdown, as written or from toMarkdown
		const out = await chunkText(text, title || obj.customMetadata?.title || key, format);
		Object.assign(info, {
			format,
			count: out.length,
			chunks: out.map((c, i) => ({ i, section: preview(c.section), chars: c.text.length, preview: preview(c.text) })),
		});
		if (out.length > MAX_CHUNKS_PER_FILE) throw new HttpError(422, `Too many chunks (${out.length}, max ${MAX_CHUNKS_PER_FILE})`);
		return out;
	});

	// What gets embedded = section path + text. The heading context makes "Squad" findable.
	const vectors = await trace.stage('embed', async (info) => {
		const v = await embed(env, chunks.map((c) => `${c.section}\n\n${c.text}`), trace);
		Object.assign(info, { vectors: v.length, dims: v[0]?.length });
		return v;
	});

	// Before writing, record the most chunk IDs the file may have once this write lands (old or new, whichever is
	// more), so that if anything below fails, the next ingest or delete still knows exactly what to remove.
	const previous = await trace.stage('previous_chunks', async (info) => {
		const extracted = await env.DOCS.head(EXTRACTED_PREFIX + key);
		const n = writtenChunks(extracted);
		Object.assign(info, { count: n, recorded: extracted?.customMetadata ?? null });
		const written = Math.max(n, chunks.length);
		await env.DOCS.put(EXTRACTED_PREFIX + key, text, {
			httpMetadata: { contentType: 'text/markdown; charset=utf-8' },
			customMetadata: { ...extracted?.customMetadata, written: String(written) },
		});
		return n;
	});

	// Deterministic IDs (file hash + position): re-ingesting the same file overwrites instead of duplicating.
	const prefix = await idPrefix(key);
	await trace.stage('upsert', async (info) => {
		const mutationIds: string[] = [];
		Object.assign(info, { idPrefix: prefix, vectors: chunks.length, mutationIds });
		for (let i = 0; i < chunks.length; i += UPSERT_BATCH) {
			const res: any = await env.VECTORIZE.upsert(
				chunks.slice(i, i + UPSERT_BATCH).map((c, j) => ({
					id: `${prefix}-${i + j}`,
					values: vectors[i + j],
					metadata: { source: key, section: c.section, text: c.text },
				})),
			);
			mutationIds.push(res?.mutationId);   // Vectorize applies writes asynchronously; this identifies the write
		}
	});

	// If the file got shorter, remove exactly the chunk IDs the previous version had beyond the new end.
	if (previous > chunks.length) {
		await trace.stage('delete_stale', async (info) => {
			Object.assign(info, { from: chunks.length, to: previous, mutationIds: await deleteVectors(env, prefix, chunks.length, previous) });
		});
	}

	// Keep the extracted text, so the admin can show it without converting the file again.
	await trace.stage('store_text', async (info) => {
		info.key = EXTRACTED_PREFIX + key;
		await env.DOCS.put(EXTRACTED_PREFIX + key, text, {
			httpMetadata: { contentType: 'text/markdown; charset=utf-8' },
			customMetadata: { chunks: String(chunks.length), ingestedAt: new Date().toISOString() },
		});
	});

	return { key, chunks };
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
	if (!type) throw new HttpError(422, `R2 object "${key}" has no content type; re-upload it with one (e.g. application/pdf)`);
	const result: any = await env.AI.toMarkdown({ name: key.split('/').pop()!, blob: new Blob([await obj.arrayBuffer()], { type }) });
	const doc = Array.isArray(result) ? result[0] : result;
	Object.assign(info, { format: doc?.format, mimeType: doc?.mimeType, tokens: doc?.tokens });
	if (doc?.format === 'error') throw new HttpError(422, `Conversion failed: ${doc.error ?? 'unknown'}`);
	return doc?.data ?? '';
}

export async function idPrefix(key: string) {
	const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key));
	return [...new Uint8Array(hash)].slice(0, 6).map((b) => b.toString(16).padStart(2, '0')).join('');   // IDs must stay short
}

/**
 * How many chunk IDs (0…n-1) a file may have in Vectorize, from what the extracted text records: the bound an
 * unfinished ingest left, else the last ingest's count, else 0 after an unindex. A file with no record (put into R2
 * directly, or ingested before counts were kept) may have up to the old cap.
 */
function writtenChunks(extracted: R2Object | null | undefined): number {
	const meta = extracted?.customMetadata;
	for (const v of [meta?.written, meta?.chunks]) {
		const n = Number(v);
		if (v !== undefined && Number.isInteger(n) && n >= 0) return n;
	}
	if (meta?.indexed === '0') return 0;
	return LEGACY_MAX_CHUNKS;
}

/** Deletes chunk IDs `from`…`to`-1 of a file. Returns the mutation IDs. */
async function deleteVectors(env: Env, prefix: string, from: number, to: number): Promise<string[]> {
	const ids = Array.from({ length: Math.max(0, to - from) }, (_, i) => `${prefix}-${from + i}`);
	const mutationIds: string[] = [];
	for (let i = 0; i < ids.length; i += DELETE_BATCH) {
		const res: any = await env.VECTORIZE.deleteByIds(ids.slice(i, i + DELETE_BATCH));
		mutationIds.push(res?.mutationId);
	}
	return mutationIds;
}

// ---------- list ----------

async function listAll(env: Env, prefix?: string): Promise<R2Object[]> {
	const out: R2Object[] = [];
	let cursor: string | undefined;
	do {
		// With `include`, a page can hold fewer than `limit` objects, so follow the cursor rather than count.
		const page = await env.DOCS.list({ prefix, cursor, include: ['httpMetadata', 'customMetadata'] });
		out.push(...page.objects);
		cursor = page.truncated ? page.cursor : undefined;
	} while (cursor);
	return out;
}

export async function listDocuments(env: Env, trace: Trace): Promise<DocumentInfo[]> {
	return trace.stage('list', async (info) => {
		const [files, extracted] = await Promise.all([listAll(env, DOCS_PREFIX), listAll(env, EXTRACTED_PREFIX + DOCS_PREFIX)]);
		const byKey = new Map(extracted.map((o) => [o.key.slice(EXTRACTED_PREFIX.length), o]));
		const docs = await Promise.all(
			files
				.filter((o) => isDocumentKey(o.key))
				.map(async (o) => {
					const extracted = byKey.get(o.key);
					return toInfo(o, extracted, await isIndexed(env, o.key, extracted));
				}),
		);
		Object.assign(info, { count: docs.length, indexed: docs.filter((d) => d.indexed).length });
		return docs.sort((a, b) => b.uploadedAt.localeCompare(a.uploadedAt));
	});
}

// ---------- upload: multipart file → R2 → ingest (unless ingest=0) ----------

/** A document key from a file name: "My CV (2026).PDF" → "rag/My-CV-2026.pdf". */
function safeFileName(name: string): { key: string; ext: string } | null {
	const dot = name.lastIndexOf('.');
	if (dot <= 0) return null;
	const ext = name.slice(dot + 1).toLowerCase();
	const base = name
		.slice(0, dot)
		.normalize('NFKD')
		.replace(/[̀-ͯ]/g, '')
		.replace(/[^\w.-]+/g, '-')
		.replace(/^[-.]+|-+$/g, '')
		.slice(0, 100);
	return base ? { key: `${DOCS_PREFIX}${base}.${ext}`, ext } : null;
}

export async function uploadDocument(req: Request, env: Env, trace: Trace) {
	const { file, title, key, contentType, ingest } = await trace.stage('parse_request', async (info) => {
		const form = await req.formData().catch(() => {
			throw new HttpError(400, 'Expected a multipart form with a file.');
		});
		const file = form.get('file');
		if (!(file instanceof File)) throw new HttpError(400, 'No file was sent.');
		const title = String(form.get('title') ?? '').trim().slice(0, 200);
		const ingest = form.get('ingest') !== '0';   // default: index it straight away
		Object.assign(info, { name: file.name, bytes: file.size, title, ingest });

		const name = safeFileName(file.name);
		const contentType = name && UPLOAD_TYPES[name.ext];
		if (!name || !contentType)
			throw new HttpError(415, `Unsupported file type. Use one of: ${Object.keys(UPLOAD_TYPES).map((e) => `.${e}`).join(', ')}.`);
		if (file.size > MAX_UPLOAD_BYTES) throw new HttpError(413, 'Files must be 10 MB or smaller.');
		return { file, title: title || defaultTitle(name.key), key: name.key, contentType, ingest };
	});

	if (await env.DOCS.head(key))
		throw new HttpError(409, `A document named "${key}" already exists. Delete it first, or rename the file.`);

	await trace.stage('put_object', async (info) => {
		Object.assign(info, { key, contentType });
		await env.DOCS.put(key, await file.arrayBuffer(), {
			httpMetadata: { contentType },
			customMetadata: { title, originalName: file.name },
		});
	});

	// A failed ingest keeps the file: it stays out of the index, and can be ingested again (or deleted) later.
	let ingestError: string | undefined;
	if (ingest) {
		try {
			await ingestObject(env, key, title, trace);
		} catch (e) {
			if (!(e instanceof HttpError)) console.error({ trace: trace.id, ingestError: String(e) });
			ingestError = e instanceof Error ? e.message : String(e);
		}
	}

	return { document: await documentInfo(env, key, ingest && !ingestError), ingestError };
}

/** A document's info, when we already know whether it's indexed. */
async function documentInfo(env: Env, key: string, indexed: boolean) {
	const [obj, extracted] = await Promise.all([env.DOCS.head(key), env.DOCS.head(EXTRACTED_PREFIX + key)]);
	if (!obj) throw new HttpError(404, `No document at key "${key}"`);
	return toInfo(obj, extracted ?? undefined, indexed);
}

// ---------- index / unindex: put a stored file into the index (again), or take it out and keep the file ----------

export async function indexDocument(env: Env, key: string, title: string | undefined, trace: Trace) {
	await headDocument(env, key);
	const { chunks } = await ingestObject(env, key, title, trace);
	return { document: await documentInfo(env, key, true), chunks: chunks.length };
}

export async function unindexDocument(env: Env, key: string, trace: Trace) {
	await headDocument(env, key);
	await trace.stage('delete_vectors', async (info) => {
		const prefix = await idPrefix(key);
		const count = writtenChunks(await env.DOCS.head(EXTRACTED_PREFIX + key));
		Object.assign(info, { idPrefix: prefix, count, mutationIds: await deleteVectors(env, prefix, 0, count) });
	});
	// Keep the extracted text (the admin still shows it), but record that the file is out of the index.
	await trace.stage('mark_unindexed', async (info) => {
		const extracted = await env.DOCS.get(EXTRACTED_PREFIX + key);
		const text = extracted ? await extracted.text() : '';   // empty: getDocument extracts it again when asked
		info.keptText = text.length;
		await env.DOCS.put(EXTRACTED_PREFIX + key, text, {
			httpMetadata: { contentType: 'text/markdown; charset=utf-8' },
			customMetadata: { indexed: '0', unindexedAt: new Date().toISOString() },
		});
	});
	return documentInfo(env, key, false);
}

// ---------- read one: metadata + extracted text + stored chunks ----------

export async function getDocument(env: Env, key: string, trace: Trace) {
	const obj = await headDocument(env, key);

	const extracted = await env.DOCS.get(EXTRACTED_PREFIX + key);
	let text = extracted ? await extracted.text() : '';
	let textError: string | undefined;
	if (!text) {
		// Never ingested, ingested before the text was kept, or unindexed before it was: extract it now and keep it,
		// with whatever index state was recorded (none, when there was no text at all). A file we can't convert
		// still has a page: it's the ingest that will refuse it.
		try {
			text = await trace.stage('extract_text', async (info) => {
				const body = await env.DOCS.get(key);
				const t = await extractText(env, key, body!, info);
				await env.DOCS.put(EXTRACTED_PREFIX + key, t, {
					httpMetadata: { contentType: 'text/markdown; charset=utf-8' },
					customMetadata: extracted?.customMetadata,
				});
				return t;
			});
		} catch (e) {
			if (!(e instanceof HttpError)) console.error({ trace: trace.id, extractError: String(e) });
			textError = e instanceof Error ? e.message : String(e);
		}
	}

	const doc = toInfo(obj, extracted ?? undefined, await isIndexed(env, key, extracted));
	// Not indexed: still read, until the first gap, so chunks Vectorize hasn't finished deleting yet show up.
	const storedChunks = await readChunks(env, key, doc.chunks, trace);
	return { ...doc, text, textError, storedChunks };
}

/** The file's chunks as stored in Vectorize, in order. Without a known count, reads until the first gap. */
async function readChunks(env: Env, key: string, expected: number | null, trace: Trace): Promise<StoredChunk[]> {
	return trace.stage('read_chunks', async (info) => {
		const prefix = await idPrefix(key);
		const limit = expected ?? MAX_CHUNKS_PER_FILE;
		const out: StoredChunk[] = [];
		for (let start = 0; start < limit; start += GET_BATCH) {
			const ids = Array.from({ length: Math.min(GET_BATCH, limit - start) }, (_, i) => `${prefix}-${start + i}`);
			const vectors = await env.VECTORIZE.getByIds(ids);
			for (const v of vectors) {
				out.push({
					id: v.id,
					index: Number(v.id.slice(prefix.length + 1)),
					section: String(v.metadata?.section ?? ''),
					text: String(v.metadata?.text ?? ''),
				});
			}
			if (expected === null && vectors.length < ids.length) break;
		}
		Object.assign(info, { idPrefix: prefix, expected, found: out.length });
		return out.sort((a, b) => a.index - b.index);   // response order isn't documented
	});
}

export async function getDocumentFile(env: Env, key: string) {
	assertDocumentKey(key);
	const obj = await env.DOCS.get(key);
	if (!obj) throw new HttpError(404, `No document at key "${key}"`);
	const name = obj.customMetadata?.originalName || key.split('/').pop()!;
	return new Response(obj.body, {
		headers: {
			'Content-Type': obj.httpMetadata?.contentType ?? 'application/octet-stream',
			'Content-Length': String(obj.size),
			'Content-Disposition': `inline; filename*=UTF-8''${encodeURIComponent(name)}`,
		},
	});
}

// ---------- delete: R2 file + extracted text + every chunk ----------

export async function removeDocument(env: Env, key: string, trace: Trace) {
	assertDocumentKey(key);
	await trace.stage('delete', async (info) => {
		const prefix = await idPrefix(key);
		// Vectors first: the extracted text holds the only record of how many there are.
		const count = writtenChunks(await env.DOCS.head(EXTRACTED_PREFIX + key));
		Object.assign(info, { key, idPrefix: prefix, count, mutationIds: await deleteVectors(env, prefix, 0, count) });
		await env.DOCS.delete([key, EXTRACTED_PREFIX + key]);
	});
}
