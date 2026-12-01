import type { Trace } from './trace';

const MODEL = '@cf/baai/bge-m3';
const DIMS = 1024;

export async function embed(env: Env, texts: string[], trace: Trace): Promise<number[][]> {
  const out: number[][] = [];
  for (let i = 0; i < texts.length; i += 20) {          // small batches: fewer timeouts, easy retries
    const batch = texts.slice(i, i + 20);
    const vectors = await trace.stage('embed.batch', async info => {
      Object.assign(info, { model: MODEL, offset: i, texts: batch.length, of: texts.length, chars: batch.reduce((n, t) => n + t.length, 0) });
      const res: any = await env.AI.run(MODEL as any, { text: batch } as any);
      const vecs = toVectors(res);
      Object.assign(info, { vectors: vecs.length, dims: vecs[0]?.length });
      return vecs;
    });
    out.push(...vectors);
  }
  if (out.some(v => v.length !== DIMS)) throw new Error(`Expected ${DIMS}-dim vectors, got ${out[0]?.length}`);
  return out;
}

// bge-m3's docs aren't precise about its output shape, so accept the known variants
// and fail loudly (showing the real shape) if it's something else.
function toVectors(res: any): number[][] {
  const raw = res?.data ?? res?.response;
  if (!Array.isArray(raw)) throw new Error('Unexpected embedding output: ' + JSON.stringify(res).slice(0, 300));
  return raw.map((r: any) => (Array.isArray(r) ? r : r.embedding));
}