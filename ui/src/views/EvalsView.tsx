import { useEffect, useMemo, useState } from "react";
import { api, toolCall, type Session } from "../api";

type Compare = {
  delta: number;
  ci: [number, number];
  fixed: number;
  broken: number;
  n: number;
  categories: Record<string, { n: number; here: number; there: number; fixed: number; broken: number }>;
  null?: { low: number; high: number; deltas: number[]; kl: number };
  outside_null?: boolean;
};

type Run = {
  tree: string;
  commits: string[];
  staged: boolean;
  source: string;
  suite: string;
  split: string;
  n: number;
  passed: number;
  pass_rate: number | null;
  mean: number | null;
  checks: any[];
  when?: number;
  size?: string;
  samples?: number;
  pending?: number;
  engine?: string;
  served?: boolean | null;
  vs_parent?: Compare;
  parent?: string;
};

const pct = (v: number | null | undefined) => (v == null ? "–" : `${(100 * v).toFixed(1)}%`);
const signed = (v: number) => `${v >= 0 ? "+" : ""}${(100 * v).toFixed(1)}`;

/** Every eval of the session: each suite's runs newest first, with the change from the
 *  parent's weights (95% CI, items fixed and broken, per category) against the null band. */
export function EvalsView({ session }: { session: Session }) {
  const [data, setData] = useState<any>(null);
  const [open, setOpen] = useState<Run | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    api(`/api/sessions/${session.id}/runs`).then(setData).catch((e) => setData({ error: String(e) }));
  }, [session.id, tick]);

  const bySuite = useMemo(() => {
    const out = new Map<string, Run[]>();
    for (const r of (data?.runs ?? []) as Run[]) {
      if (!out.has(r.suite)) out.set(r.suite, []);
      out.get(r.suite)!.push(r);
    }
    for (const rows of out.values()) rows.sort((a, b) => (b.when ?? 0) - (a.when ?? 0));
    return out;
  }, [data]);

  if (!data) return <p className="muted">Loading…</p>;
  if (data.error) return <div className="error">{data.error}</div>;

  return (
    <div className="evals">
      <RunForm session={session} suites={[...bySuite.keys()]} onDone={() => setTick((t) => t + 1)} />
      {bySuite.size === 0 && <p className="muted">No evals yet. Run <code>wspx test</code>, or post a scorer's results.</p>}
      <p className="muted small">
        Each run against its parent's weights: Δ with its 95% CI, items fixed/broken, and the null band (how far
        placebo edits move the score) when one was run. Held-out and blind suites show per-item results here only.
        {data.heldout_queries > 0 && <> Held-out queries so far: <strong>{data.heldout_queries}</strong>.</>}
      </p>
      {[...bySuite.entries()].map(([suite, rows]) => (
        <div key={suite} className="suite-block">
          <h3>{suite}</h3>
          <table className="matrix">
            <thead>
              <tr>
                <th>weights</th>
                <th>score</th>
                <th>Δ vs parent</th>
                <th>fixed / broken</th>
                <th>null band</th>
                <th>run</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                const c = r.vs_parent;
                const noise = c?.null;
                return (
                  <tr key={`${r.tree}-${i}`} className="cell-row" onClick={() => setOpen(r)}>
                    <td>
                      <code>{r.commits.join(", ")}</code>
                      {r.staged && <span className="badge">staged</span>}
                      {r.source === "posted" && <span className="badge">posted</span>}
                      {r.split !== "dev" && <span className="badge">{r.split}</span>}
                      {r.served === false && <span className="badge danger">not served</span>}
                    </td>
                    <td>
                      {pct(r.pass_rate)} <span className="muted small">({r.passed}/{r.n})</span>
                      {r.pending ? <span className="badge">{r.pending} grading</span> : null}
                    </td>
                    <td>
                      {c ? (
                        <>
                          {signed(c.delta)}{" "}
                          <span className="muted small">
                            [{signed(c.ci[0])}, {signed(c.ci[1])}] vs {r.parent}
                          </span>
                        </>
                      ) : (
                        <span className="muted">–</span>
                      )}
                    </td>
                    <td>{c ? `+${c.fixed} / −${c.broken}` : "–"}</td>
                    <td>
                      {noise ? (
                        <span className={c?.outside_null ? "" : "muted"}>
                          {signed(noise.low)} to {signed(noise.high)} {c?.outside_null ? "· outside" : "· inside"}
                        </span>
                      ) : (
                        <span className="muted">–</span>
                      )}
                    </td>
                    <td className="muted small">
                      {r.size && r.size !== "full" ? `${r.size} · ` : ""}
                      {r.samples && r.samples > 1 ? `${r.samples} samples · ` : ""}
                      {r.engine ?? ""}
                      {r.when ? ` · ${new Date(r.when * 1000).toLocaleString()}` : ""}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ))}
      {open && <RunDetail run={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

function RunDetail({ run, onClose }: { run: Run; onClose: () => void }) {
  const cats = Object.entries(run.vs_parent?.categories ?? {});
  return (
    <div className="items">
      <h3>
        {run.suite} on <code>{run.commits.join(", ")}</code>{" "}
        <button className="ghost small" onClick={onClose}>
          close
        </button>
      </h3>
      {cats.length > 0 && (
        <table>
          <thead>
            <tr>
              <th>category</th>
              <th>parent</th>
              <th>here</th>
              <th>fixed</th>
              <th>broken</th>
            </tr>
          </thead>
          <tbody>
            {cats.map(([g, c]) => (
              <tr key={g}>
                <td>{g}</td>
                <td>
                  {c.there}/{c.n}
                </td>
                <td>
                  {c.here}/{c.n}
                </td>
                <td>{c.fixed}</td>
                <td>{c.broken}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <table>
        <thead>
          <tr>
            <th>item</th>
            <th>result</th>
            <th>group</th>
            <th>check</th>
            <th>output</th>
          </tr>
        </thead>
        <tbody>
          {run.checks.map((c: any, i: number) => (
            <tr key={`${c.item}-${i}`} className={c.passed ? "" : "failed"}>
              <td>{c.item}</td>
              <td>{c.deferred ? "grading" : c.passed ? "pass" : "fail"}</td>
              <td>{c.group ?? ""}</td>
              <td>
                {c.kind} {c.detail}
              </td>
              <td>
                <code>{String(c.output ?? (typeof c.score === "number" ? c.score.toFixed(4) : "")).slice(0, 240)}</code>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Run a suite or benchmark from the UI: size, samples per item, paired against, null band. */
function RunForm({ session, suites, onDone }: { session: Session; suites: string[]; onDone: () => void }) {
  const [suite, setSuite] = useState("");
  const [size, setSize] = useState("");
  const [samples, setSamples] = useState("");
  const [vs, setVs] = useState("parent");
  const [nul, setNul] = useState("0");
  const [busy, setBusy] = useState(false);
  const [out, setOut] = useState("");
  const run = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setOut("");
    try {
      const args: Record<string, unknown> = {};
      if (suite) args.suite = suite;
      if (size) args.size = /^\d+$/.test(size) ? Number(size) : size;
      if (samples) args.samples = Number(samples);
      if (vs) args.vs = vs;
      if (Number(nul) > 0) args.null = Number(nul);
      const r = await toolCall(session.id, "test", args);
      setOut(r.summary);
      onDone();
    } catch (err) {
      setOut(String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="run-form row" onSubmit={run}>
      <label>
        suite{" "}
        <input list="suites" placeholder="all" value={suite} onChange={(e) => setSuite(e.target.value)} />
        <datalist id="suites">
          {suites.map((s) => (
            <option key={s} value={s} />
          ))}
        </datalist>
      </label>
      <label>
        size{" "}
        <select value={size} onChange={(e) => setSize(e.target.value)}>
          <option value="">default</option>
          <option value="small">small</option>
          <option value="subset">subset</option>
          <option value="full">full</option>
        </select>
      </label>
      <label>
        samples <input type="number" min={1} max={64} placeholder="1" value={samples} onChange={(e) => setSamples(e.target.value)} />
      </label>
      <label>
        vs <input value={vs} onChange={(e) => setVs(e.target.value)} placeholder="parent" />
      </label>
      <label>
        null <input type="number" min={0} max={16} value={nul} onChange={(e) => setNul(e.target.value)} />
      </label>
      <button type="submit" disabled={busy}>
        {busy ? "Running…" : "Run"}
      </button>
      {out && <pre className="run-out">{out}</pre>}
    </form>
  );
}
