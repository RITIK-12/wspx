import { useEffect, useRef, useState } from "react";
import { api, apiBlob, type Session } from "../api";

type Render = {
  tree: string;
  labels: string[];
  base: boolean;
  staged: boolean;
  frames: number;
  size: [number, number];
  fps: number | null;
  finite: boolean;
  stats: { motion?: number; frozen?: number; flicker?: number };
  video: string | null;
  image: string | null;
  sheet: string | null;
  suite: boolean;
  when: number | null;
};

type Group = {
  key: string;
  prompt: string;
  negative: string;
  preset: string;
  seed: number;
  settings: { steps?: number; guidance?: number };
  inputs: { image?: string; last_image?: string };
  pipeline: string | null;
  renders: Render[];
};

const label = (r: Render) => r.labels.join(", ") + (r.suite ? " · suite" : "");

/** A diffusion model's renders: each set of inputs (prompt, images, preset, seed) with one
 *  render per weight state that rendered it. Two of them play side by side, in step, with a
 *  frame scrubber, so a change between base and an edit can be seen frame by frame. */
export function RendersView({ session }: { session: Session }) {
  const [data, setData] = useState<{ groups?: Group[]; error?: string }>();
  const [open, setOpen] = useState<string>();
  const [tick, setTick] = useState(0);

  useEffect(() => {
    api<{ groups: Group[] }>(`/api/sessions/${session.id}/renders`)
      .then(setData)
      .catch((e) => setData({ error: String(e) }));
  }, [session.id, tick]);

  if (!data) return <p className="muted">Loading renders…</p>;
  if (data.error) return <div className="error">{data.error}</div>;
  const groups = data.groups ?? [];
  if (!groups.length) {
    return (
      <p className="muted">
        No renders yet. A diffusion model's renders (<code>wspx render</code>, or <code>model.render</code> in a suite)
        show here, each beside the same inputs on other weights.
      </p>
    );
  }
  const group = groups.find((g) => g.key === open) ?? groups[0];
  return (
    <div className="renders">
      <div className="row">
        <span className="muted small">
          {groups.length} set{groups.length === 1 ? "" : "s"} of inputs rendered
        </span>
        <span className="spacer" />
        <button onClick={() => setTick((t) => t + 1)}>Refresh</button>
      </div>
      <div className="gitdiff-split renders-split">
        <ul className="gitdiff-files" role="listbox" aria-label="Rendered inputs">
          {groups.map((g) => (
            <li
              key={g.key}
              role="option"
              aria-selected={g === group}
              className={g === group ? "on" : ""}
              onClick={() => setOpen(g.key)}
              title={g.prompt}
            >
              <span className="gitdiff-name">{g.prompt}</span>
              <span className="gitdiff-stat">
                {g.preset} · {g.renders.length}
              </span>
            </li>
          ))}
        </ul>
        <GroupView key={group.key} session={session.id} group={group} />
      </div>
    </div>
  );
}

function GroupView({ session, group }: { session: string; group: Group }) {
  const rs = group.renders;
  const [a, setA] = useState(0);
  const [b, setB] = useState(rs.length - 1);
  const pair = rs.length > 1 ? [rs[a], rs[b]] : [rs[0]];
  const inputs = [group.inputs.image && `first image ${group.inputs.image}`, group.inputs.last_image && `last image ${group.inputs.last_image}`]
    .filter(Boolean)
    .join(" · ");
  return (
    <div className="renders-body">
      <div className="renders-head">
        <div>{group.prompt}</div>
        <div className="muted small">
          {group.pipeline ?? "pipeline"} · {group.preset} preset · seed {group.seed}
          {group.settings.steps != null && ` · ${group.settings.steps} steps`}
          {group.settings.guidance != null && ` · guidance ${group.settings.guidance}`}
          {inputs && ` · ${inputs}`}
          {group.negative && ` · negative “${group.negative}”`}
        </div>
      </div>
      {rs.length > 1 ? (
        <div className="row small">
          <Pick renders={rs} value={a} onChange={setA} name="Left" />
          <span className="muted">beside</span>
          <Pick renders={rs} value={b} onChange={setB} name="Right" />
        </div>
      ) : (
        <p className="muted small">Only {label(rs[0])} has rendered these inputs so far.</p>
      )}
      <Pair session={session} renders={pair} />
    </div>
  );
}

function Pick({ renders, value, onChange, name }: { renders: Render[]; value: number; onChange: (i: number) => void; name: string }) {
  return (
    <select aria-label={`${name} render`} value={value} onChange={(e) => onChange(Number(e.target.value))}>
      {renders.map((r, i) => (
        <option key={r.tree} value={i}>
          {label(r)}
        </option>
      ))}
    </select>
  );
}

/** One or two renders in step: the first video drives, the second follows it, and the
 *  scrubber moves both to a frame. */
function Pair({ session, renders }: { session: string; renders: Render[] }) {
  const videos = useRef<(HTMLVideoElement | null)[]>([]);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const lead = renders[0];
  const fps = lead.fps ?? 16;
  const frames = Math.max(...renders.map((r) => r.frames));
  const video = lead.frames > 1;

  useEffect(() => {
    if (!playing) return;
    let id = 0;
    const tick = () => {
      const [first, ...rest] = videos.current;
      if (first) {
        for (const v of rest) {
          if (v && Math.abs(v.currentTime - first.currentTime) > 0.5 / fps) v.currentTime = first.currentTime;
        }
        setFrame(Math.min(frames - 1, Math.floor(first.currentTime * fps)));
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, fps, frames]);

  const each = (fn: (v: HTMLVideoElement) => void) => videos.current.forEach((v) => v && fn(v));
  const toggle = () => {
    if (playing) {
      each((v) => v.pause());
      const first = videos.current[0];
      if (first) setFrame(Math.min(frames - 1, Math.floor(first.currentTime * fps)));
    } else each((v) => void v.play().catch(() => undefined));
    setPlaying(!playing);
  };
  const seek = (f: number) => {
    each((v) => {
      v.pause();
      v.currentTime = (f + 0.5) / fps;
    });
    setPlaying(false);
    setFrame(f);
  };

  return (
    <div className="renders-pair-wrap">
      <div className={renders.length > 1 ? "renders-pair two" : "renders-pair"}>
        {renders.map((r, i) => (
          <figure key={`${r.tree}-${i}`} className="renders-pane">
            <Media session={session} render={r} ref={(el) => (videos.current[i] = el)} />
            <figcaption>
              <strong>{label(r)}</strong>
              <Stats render={r} />
            </figcaption>
          </figure>
        ))}
      </div>
      {video && (
        <div className="renders-controls row">
          <button onClick={toggle}>{playing ? "Pause" : "Play"}</button>
          <input
            type="range"
            min={0}
            max={frames - 1}
            value={frame}
            aria-label="Frame"
            onChange={(e) => seek(Number(e.target.value))}
          />
          <span className="muted small renders-frame">
            frame {frame + 1} / {frames} · {fps} fps
          </span>
        </div>
      )}
    </div>
  );
}

function Stats({ render: r }: { render: Render }) {
  const s = r.stats;
  return (
    <span className="muted small">
      {r.size[0]}×{r.size[1]}
      {r.frames > 1 && ` · ${r.frames} frames`}
      {s.motion != null && ` · motion ${s.motion.toFixed(2)}`}
      {s.frozen != null && ` · frozen ${(100 * s.frozen).toFixed(0)}%`}
      {s.flicker != null && ` · flicker ${s.flicker.toFixed(2)}`}
      {!r.finite && <span className="badge danger">NaN or inf</span>}
    </span>
  );
}

const Media = function Media({
  session,
  render: r,
  ref,
}: {
  session: string;
  render: Render;
  ref: (el: HTMLVideoElement | null) => void;
}) {
  const oid = r.video ?? r.image ?? r.sheet;
  const [state, setState] = useState<{ src?: string; error?: string }>({});
  useEffect(() => {
    if (!oid) return;
    let src: string | undefined;
    let gone = false;
    apiBlob(`/api/sessions/${session}/renders/${encodeURIComponent(oid)}`)
      .then((blob) => {
        if (gone) return;
        src = URL.createObjectURL(blob);
        setState({ src });
      })
      .catch((e) => !gone && setState({ error: String(e.message ?? e) }));
    return () => {
      gone = true;
      if (src) URL.revokeObjectURL(src);
    };
  }, [session, oid]);
  if (state.error) return <span className="media-missing">{state.error}</span>;
  if (!state.src) return <span className="thumb-note">loading…</span>;
  if (r.video) return <video ref={ref} className="renders-media" src={state.src} loop muted playsInline preload="auto" />;
  return <img className="renders-media" src={state.src} alt={label(r)} />;
};
