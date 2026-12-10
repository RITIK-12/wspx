import { useCallback, useEffect, useState } from "react";
import { api, ApiError, hasToken, initialSession, patch, post, setToken, type Session } from "./api";
import { SessionView } from "./views/SessionView";
import { ArchitectureView } from "./views/ArchitectureView";
import { CommitsView } from "./views/CommitsView";
import { EvalsView } from "./views/EvalsView";
import { TracesView } from "./views/TracesView";
import { LabView } from "./views/LabView";
import { RendersView } from "./views/RendersView";

const TABS = ["Session", "Architecture", "Commits", "Evals", "Renders", "Traces", "Lab & cost"] as const;
type Tab = (typeof TABS)[number];

export function App() {
  const [authed, setAuthed] = useState(hasToken());
  const [sessions, setSessions] = useState<Session[]>([]);
  const [current, setCurrent] = useState<string | undefined>(initialSession);
  const [tab, setTab] = useState<Tab>("Session");
  const [error, setError] = useState<string>("");
  const [halted, setHalted] = useState(false);
  const [spend, setSpend] = useState<Record<string, number>>({});

  const refresh = useCallback(async () => {
    try {
      const data = await api<{ sessions: Session[] }>("/api/sessions");
      setSessions(data.sessions);
      const health = await api<{ halted: boolean }>("/healthz");
      setHalted(health.halted);
      api<{ groups: { session: string; ch: number | null }[] }>("/api/usage")
        .then((u) => {
          const by: Record<string, number> = {};
          for (const g of u.groups ?? []) by[g.session] = (by[g.session] ?? 0) + (g.ch ?? 0);
          setSpend(by);
        })
        .catch(() => undefined); // no gateway: no spend shown
      setCurrent((c) => c ?? data.sessions[0]?.id);
      setError("");
    } catch (e) {
      if (e instanceof ApiError && e.message.startsWith("401")) setAuthed(false);
      else setError(String(e));
    }
  }, []);

  useEffect(() => {
    if (!authed) return;
    refresh();
    const timer = setInterval(refresh, 4000);
    return () => clearInterval(timer);
  }, [authed, refresh]);

  if (!authed) return <Login onToken={(t) => (setToken(t), setAuthed(true))} />;

  const session = sessions.find((s) => s.id === current);

  const stopEverything = async () => {
    if (!confirm("Stop every session, release every GPU and halt wspx until you resume?")) return;
    await post("/api/kill", {});
    refresh();
  };

  return (
    <div className="app">
      <header className="topbar">
        <span className="brand">wspx</span>
        {session && <TierBanner session={session} />}
        {halted && (
          <span className="badge danger">
            halted · <button className="link" onClick={() => post("/api/resume", {}).then(refresh)}>resume</button>
          </span>
        )}
        <span className="spacer" />
        <button className="danger" onClick={stopEverything} title="wspx kill --all">
          Stop everything
        </button>
      </header>
      <div className="body">
        <aside className="sidebar">
          <NewSession onCreated={(id) => (setCurrent(id), refresh())} />
          <h3>Sessions</h3>
          {sessions.length === 0 && <p className="muted">No sessions yet.</p>}
          {groupSessions(sessions).map(([group, rows]) => (
            <div key={group} className="session-group">
              <div className="group-title small muted">{group}</div>
              <ul className="sessions">
                {rows.map((s) => (
                  <li key={s.id} className={s.id === current ? "active" : ""} onClick={() => setCurrent(s.id)}>
                    <div className="row">
                      <strong>{s.name || s.id}</strong>
                      <span className={`dot ${s.tier}`} title={`lab ${s.tier}`} />
                    </div>
                    {s.name && <code className="muted small">{s.id}</code>}
                    <div className="small">
                      <span className={`status ${s.status}`}>{s.status}</span> {s.driver ?? "interactive"}
                    </div>
                    <div className="muted small">
                      {hours(s)} GPU h{spend[s.id] != null ? ` · $${spend[s.id].toFixed(2)}` : ""}
                      {best(s) ? ` · best ${best(s)}` : ""}
                      {s.parent ? ` · from ${s.parent}` : ""}
                    </div>
                    {(s.tags ?? []).length > 0 && (
                      <div className="small">
                        {(s.tags ?? []).map((t) => (
                          <span key={t} className="badge">
                            {t}
                          </span>
                        ))}
                      </div>
                    )}
                    {s.id === current && (
                      <SessionActions session={s} onChange={refresh} onFork={(id) => (setCurrent(id), refresh())} />
                    )}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </aside>
        <main className="main">
          {error && <div className="error">{error}</div>}
          {!session ? (
            <div className="empty">Start a session to see it here.</div>
          ) : (
            <>
              <nav className="tabs">
                {TABS.map((t) => (
                  <button key={t} className={t === tab ? "tab active" : "tab"} onClick={() => setTab(t)}>
                    {t}
                  </button>
                ))}
              </nav>
              <section className="panel">
                {tab === "Session" && <SessionView session={session} onChange={refresh} />}
                {tab === "Architecture" && <ArchitectureView session={session} />}
                {tab === "Commits" && <CommitsView session={session} />}
                {tab === "Evals" && <EvalsView session={session} />}
                {tab === "Renders" && <RendersView session={session} />}
                {tab === "Traces" && <TracesView session={session} />}
                {tab === "Lab & cost" && <LabView session={session} />}
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}

/** Sessions by experiment, else by project, newest first. */
function groupSessions(sessions: Session[]): [string, Session[]][] {
  const groups = new Map<string, Session[]>();
  for (const s of sessions) {
    const key = s.experiment || s.project || "no project";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(s);
  }
  for (const rows of groups.values()) rows.sort((a, b) => b.created - a.created);
  return [...groups.entries()].sort((a, b) => (b[1][0]?.created ?? 0) - (a[1][0]?.created ?? 0));
}

function hours(s: Session): string {
  const live = s.lab_since ? Date.now() / 1000 - s.lab_since : 0;
  return (((s.lab_seconds ?? 0) + live) / 3600).toFixed(2);
}

function best(s: Session): string {
  const scores = Object.entries(s.extra?.scores ?? {});
  if (!scores.length) return "";
  const [suite, row] = scores.sort((a, b) => b[1].best - a[1].best)[0];
  return `${suite} ${(100 * row.best).toFixed(1)}%`;
}

/** Rename, continue (more time, the same timeline) and fork (a child at a commit). */
function SessionActions({
  session,
  onChange,
  onFork,
}: {
  session: Session;
  onChange: () => void;
  onFork: (id: string) => void;
}) {
  const [err, setErr] = useState("");
  const act = async (fn: () => Promise<unknown>) => {
    setErr("");
    try {
      await fn();
      onChange();
    } catch (e) {
      setErr(String(e));
    }
  };
  return (
    <div className="session-actions" onClick={(e) => e.stopPropagation()}>
      <button
        className="ghost small"
        onClick={() => {
          const name = prompt("Name", session.name ?? "");
          if (name == null) return;
          const experiment = prompt("Experiment", session.experiment ?? "") ?? session.experiment ?? "";
          act(() => patch(`/api/sessions/${session.id}`, { name, experiment }));
        }}
      >
        rename
      </button>
      <button
        className="ghost small"
        onClick={() => {
          const h = prompt("Continue for how many hours?", "2");
          if (h == null) return;
          const from = prompt("From commit (empty: HEAD)", "") || undefined;
          act(() => post(`/api/sessions/${session.id}/continue`, { hours: Number(h) || undefined, from }));
        }}
      >
        continue
      </button>
      <button
        className="ghost small"
        onClick={() => {
          const from = prompt("Fork at commit", "HEAD");
          if (from == null) return;
          act(async () => {
            const out = await post<{ session: Session }>(`/api/sessions/${session.id}/fork`, { from });
            onFork(out.session.id);
          });
        }}
      >
        fork
      </button>
      {err && <div className="error small">{err}</div>}
    </div>
  );
}

function TierBanner({ session }: { session: Session }) {
  const text =
    session.tier === "hot"
      ? `Lab hot${session.gpu ? ` · ${session.gpu}` : ""}`
      : session.tier === "grace"
        ? "Lab idle (grace period)"
        : session.load_seconds
          ? `Lab cold · wakes in ~${Math.round(session.load_seconds)} s`
          : "Lab cold";
  return <span className={`badge tier-${session.tier}`}>{text}</span>;
}

function Login({ onToken }: { onToken: (t: string) => void }) {
  const [value, setValue] = useState("");
  return (
    <div className="login">
      <h1>wspx</h1>
      <p className="muted">Open the UI with <code>wspx open</code>, or paste your API token.</p>
      <form onSubmit={(e) => (e.preventDefault(), value && onToken(value.trim()))}>
        <input type="password" placeholder="wspx_…" value={value} onChange={(e) => setValue(e.target.value)} />
        <button type="submit">Continue</button>
      </form>
    </div>
  );
}

function NewSession({ onCreated }: { onCreated: (id: string) => void }) {
  const [open, setOpen] = useState(false);
  const [model, setModel] = useState("");
  const [driver, setDriver] = useState("anthropic:claude-opus-5-5");
  const [gpu, setGpu] = useState("");
  const [task, setTask] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!open)
    return (
      <button className="wide" onClick={() => setOpen(true)}>
        New session
      </button>
    );
  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const rec = await post<Session>("/api/sessions", {
        model,
        driver: driver || null,
        gpu: gpu || null,
        task,
      });
      setOpen(false);
      onCreated(rec.id);
    } catch (err) {
      setError(String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="new-session" onSubmit={submit}>
      <label>
        Model <input required placeholder="Qwen/Qwen3.5-4B" value={model} onChange={(e) => setModel(e.target.value)} />
      </label>
      <label>
        Driver <input placeholder="none: interactive" value={driver} onChange={(e) => setDriver(e.target.value)} />
      </label>
      <label>
        GPU <input placeholder="none: CPU" value={gpu} onChange={(e) => setGpu(e.target.value)} />
      </label>
      <label>
        Task <textarea rows={3} value={task} onChange={(e) => setTask(e.target.value)} />
      </label>
      {error && <div className="error">{error}</div>}
      <div className="row">
        <button type="submit" disabled={busy}>
          {busy ? "Starting…" : "Start"}
        </button>
        <button type="button" className="ghost" onClick={() => setOpen(false)}>
          Cancel
        </button>
      </div>
    </form>
  );
}
