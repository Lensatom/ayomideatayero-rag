import { tracing } from 'cloudflare:workers';

type Info = Record<string, unknown>;
export type StageRecord = { stage: string; status: 'ok' | 'error'; startMs: number; ms: number; info: Info; error?: string };

// Follows one request through its stages. Every stage is reported to:
//   1. the console / Workers Logs, live: a "start" line, then an "ok" or "error" line
//   2. Cloudflare traces, as a span
//   3. `stages`, which is returned to the caller for ?trace=1
export class Trace {
	readonly id = crypto.randomUUID().slice(0, 8);
	readonly stages: StageRecord[] = [];
	private readonly t0 = Date.now();

	constructor(readonly op: string) {}

	// Runs `fn` as a named stage. Put anything worth seeing on `info`; it is kept even if `fn` throws.
	// Workers only advance the clock on I/O, so CPU-only stages (like chunking) report about 0 ms once deployed.
	stage<T>(stage: string, fn: (info: Info) => T | Promise<T>): Promise<T> {
		return tracing.enterSpan(`${this.op}.${stage}`, async (span) => {
			const info: Info = {};
			const start = Date.now();
			console.log({ trace: this.id, op: this.op, stage, status: 'start' });

			const finish = (status: 'ok' | 'error', error?: string) => {
				const ms = Date.now() - start;
				const record = { stage, status, startMs: start - this.t0, ms, info, ...(error !== undefined && { error }) };
				this.stages.push(record);
				for (const [k, v] of Object.entries(info)) {
					if (['string', 'number', 'boolean'].includes(typeof v)) span.setAttribute(k, v as string | number | boolean);
				}
				span.setAttribute('trace.id', this.id);
				const line = { trace: this.id, op: this.op, stage, status, ms, ...(error !== undefined && { error }), info: printable(info) };
				if (status === 'error') console.error(line);
				else console.log(line);
			};

			try {
				const result = await fn(info);
				finish('ok');
				return result;
			} catch (e) {
				finish('error', String(e));
				span.setStatus({ code: 'error', message: String(e) });
				throw e;
			}
		});
	}

	toJSON() {
		return { id: this.id, op: this.op, totalMs: Date.now() - this.t0, stages: this.stages };
	}
}

// The terminal prints objects this deep as "[Object]", so list items are logged as JSON strings instead.
const printable = (info: Info): Info =>
	Object.fromEntries(
		Object.entries(info).map(([k, v]) => [k, Array.isArray(v) ? v.map((x) => (typeof x === 'object' ? JSON.stringify(x) : x)) : v]),
	);

// Short single-line excerpt, so logs stay readable and well under the 256 KB log limit.
export const preview = (s: string, max = 100) => {
	const line = s.replace(/\s+/g, ' ').trim();
	return line.length > max ? line.slice(0, max) + '…' : line;
};
