"""Compare two ranking methods on identical inputs, from their own committed code.

    uv run python evaluation/ranking_comparison/compare.py

Reads ``inputs.json`` next to this file. A method whose ``ref`` is ``WORKTREE``
runs the code in this checkout; any other ref is checked out into a temporary git
worktree, run, and removed, so the current checkout, its servers and its
uncommitted work are never touched. Each method runs in its own Python process
(the two versions share module names) against the same index, with the same k,
artist cap, filters and diversity weight.

Writes ``results/<timestamp>/``: ``results.json`` (everything), ``report.md``
(score tables, gaps, pair breakdowns) and ``listening.html`` (blind lists with
previews served by the local API on :8000, for grading by ear).

Nothing here declares a winner: model scores say what each method optimises,
not what sounds right.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import inspect
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


# ----------------------------------------------------------------------- worker


def _cosines(vector, matrix):
    import numpy as np

    v = np.asarray(vector, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    return (m @ v) / (np.linalg.norm(m, axis=1) * np.linalg.norm(v))


def _ranks(scores, exclude):
    """1-based rank of every track among the others (``exclude`` gets no rank)."""
    import numpy as np

    order = [i for i in np.argsort(-scores, kind="stable") if i not in exclude]
    ranks = {}
    for rank, i in enumerate(order, start=1):
        ranks[int(i)] = rank
    return ranks


def worker(code_root: str, method: str, inputs: dict, out_path: str) -> None:
    sys.path.insert(0, code_root)
    import numpy as np

    import api.service as service
    from api.service import Recommender

    assert Path(service.__file__).resolve().is_relative_to(Path(code_root).resolve()), (
        f"loaded {service.__file__}, expected code from {code_root}")
    settings = inputs["settings"]
    rec = Recommender.from_index(str(REPO / inputs["index_dir"]))
    catalog = rec.catalog
    ids = list(catalog.track_ids)
    position = {t: i for i, t in enumerate(ids)}
    seed_id = inputs["seed"]["track_id"]
    seed_i = position[seed_id]
    seed_cos = _cosines(catalog.vector_of(seed_id), catalog.vectors)
    accepts_neighborhood = "seed_neighborhood" in inspect.signature(rec.recommend).parameters
    lambda_default = rec.diversity

    def zscore(values):
        spread = float(values.std())
        return np.zeros_like(values) if spread < 1e-9 else (values - values.mean()) / spread

    out = {"method": method, "code": service.__file__, "diversity_lambda": lambda_default,
           "blend_weights": getattr(service, "BLEND_WEIGHTS", None),
           "seed_neighborhood": settings["seed_neighborhood"] if accepts_neighborhood else None,
           "catalog_size": len(ids), "cases": {}}
    for case in inputs["cases"]:
        query = case["query"]
        kwargs = {"query": query or None, "seed_id": seed_id if case["seed"] else None,
                  "k": settings["k"], "max_per_artist": settings["max_per_artist"]}
        if accepts_neighborhood and case["seed"] and query:
            kwargs["seed_neighborhood"] = settings["seed_neighborhood"]
        rec.diversity = lambda_default
        answer = rec.recommend(**kwargs)
        rec.diversity = 1.0  # same request, rerank off: the pure ranking order
        plain = rec.recommend(**kwargs)
        rec.diversity = lambda_default

        text_cos = _cosines(rec.encode(query), catalog.vectors) if query else None
        excluded = {seed_i} if case["seed"] else set()
        text_rank = _ranks(text_cos, excluded) if query else {}
        seed_rank = _ranks(seed_cos, {seed_i})
        z_text = zscore(text_cos) if query else None
        z_seed = zscore(seed_cos)

        def describe(r):
            i = position[r.track_id]
            row = {"track_id": r.track_id, "title": r.metadata.get("title"),
                   "artist": r.metadata.get("artist"), "score": r.score,
                   "text_cos": float(text_cos[i]) if query else None,
                   "seed_cos": float(seed_cos[i]),
                   "z_text": float(z_text[i]) if query else None, "z_seed": float(z_seed[i]),
                   "text_rank": text_rank.get(i), "seed_rank": seed_rank.get(i),
                   "why": r.why}
            div = r.evidence.get("diversity", {})
            row["rank_before_diversity"] = div.get("similarity_rank")
            row["position_after_diversity"] = div.get("position")
            row["candidate_pool"] = div.get("pool")
            match = r.evidence.get("match", {})
            if match.get("kind") == "blend" and "seed_of" in match:
                row["seed_pool_size"] = match["of"]
                row["rank_within_seed_pool"] = match["rank"]
            return row

        out["cases"][case["id"]] = {
            "mode": answer.mode, "summary": getattr(answer, "summary", None),
            "results": [describe(r) for r in answer.results],
            "without_diversity": [describe(r) for r in plain.results],
        }
        # Raw arrays for the pair breakdowns (only the tracks the report names).
        named = {p["a"] for p in inputs["pairs"]} | {p["b"] for p in inputs["pairs"]}
        out["cases"][case["id"]]["named"] = {
            t: {"text_cos": float(text_cos[position[t]]) if query else None,
                "seed_cos": float(seed_cos[position[t]]),
                "z_text": float(z_text[position[t]]) if query else None,
                "z_seed": float(z_seed[position[t]]),
                "text_rank": text_rank.get(position[t]), "seed_rank": seed_rank.get(position[t])}
            for t in named}
    Path(out_path).write_text(json.dumps(out, indent=2))


# ----------------------------------------------------------------------- driver


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout.strip()


def run_method(name: str, spec: dict, inputs_path: Path, out_dir: Path) -> dict:
    out_path = out_dir / f"raw-{name}.json"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", "--method", name,
           "--inputs", str(inputs_path), "--out", str(out_path)]
    if spec["ref"] == "WORKTREE":
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
        subprocess.run([*cmd, "--code-root", str(REPO)], cwd=REPO, env=env, check=True)
    else:
        commit = git("rev-parse", spec["ref"])
        dirty = False
        tmp = Path(tempfile.mkdtemp(prefix=f"ranking-{name}-"))
        git("worktree", "add", "--detach", str(tmp / "code"), commit)
        try:
            subprocess.run([*cmd, "--code-root", str(tmp / "code")], cwd=REPO, env=env, check=True)
        finally:
            git("worktree", "remove", "--force", str(tmp / "code"))
    raw = json.loads(out_path.read_text())
    raw.update({"ref": spec["ref"], "commit": commit, "uncommitted_changes": dirty,
                "label": spec["label"]})
    out_path.write_text(json.dumps(raw, indent=2))
    return raw


def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"


def method_formula(raw: dict) -> str:
    if raw.get("blend_weights"):
        w = raw["blend_weights"]
        return (f"score = {w['query']:g} × z(text cosine) + {w['seed']:g} × z(seed cosine); "
                "each z-score is over the whole catalog (mean 0, sd 1)")
    return (f"score = text cosine, among the seed's {raw['seed_neighborhood']} nearest tracks "
            "only (seed rank decides eligibility, not order)")


def case_table(raw: dict, case: dict) -> list[str]:
    rows = raw["cases"][case["id"]]["results"]
    plain = raw["cases"][case["id"]]["without_diversity"]
    plain_scores = [r["score"] for r in plain]
    blend = case["query"] and case["seed"]
    head = ["after div.", "before div.", "track", "text cos", "seed cos"]
    if blend:
        head += ["z text", "z seed"]
    head += ["ranking score", "gap to next (before div.)", "text rank", "seed rank"]
    if blend and rows and "rank_within_seed_pool" in rows[0]:
        head += ["rank in seed pool"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        before = r["rank_before_diversity"]
        gap = None
        if before is not None and before < len(plain_scores):
            gap = plain_scores[before - 1] - plain_scores[before]
        cells = [str(r["position_after_diversity"]), str(before),
                 f"{r['title']} — {r['artist']}", fmt(r["text_cos"]), fmt(r["seed_cos"])]
        if blend:
            cells += [fmt(r["z_text"], 2), fmt(r["z_seed"], 2)]
        cells += [fmt(r["score"]), fmt(gap), str(r["text_rank"] or "—"), str(r["seed_rank"])]
        if blend and "rank_within_seed_pool" in r:
            cells += [f"{r['rank_within_seed_pool']} of {r['seed_pool_size']}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def pair_lines(raws: dict, inputs: dict) -> list[str]:
    lines = []
    for pair in inputs["pairs"]:
        case = next(c for c in inputs["cases"] if c["id"] == pair["case"])
        lines += [f"### {pair['note']} — case `{pair['case']}`", ""]
        for name, raw in raws.items():
            a = raw["cases"][pair["case"]]["named"][pair["a"]]
            b = raw["cases"][pair["case"]]["named"][pair["b"]]
            listed = {r["track_id"]: r for r in raw["cases"][pair["case"]]["results"]}
            where = ", ".join(f"{t}: {'#' + str(listed[t]['position_after_diversity']) if t in listed else 'not in top 10'}"
                              for t in (pair["a"], pair["b"]))
            lines.append(f"**{name}** ({where})")
            lines.append("")
            d_text = (a["text_cos"] - b["text_cos"]) if case["query"] else None
            d_seed = a["seed_cos"] - b["seed_cos"]
            lines.append(f"- text cosine: {fmt(a['text_cos'])} vs {fmt(b['text_cos'])} "
                         f"(Δ {fmt(d_text)}); text rank {a['text_rank']} vs {b['text_rank']}")
            lines.append(f"- seed cosine: {fmt(a['seed_cos'])} vs {fmt(b['seed_cos'])} "
                         f"(Δ {fmt(d_seed)}); seed rank {a['seed_rank']} vs {b['seed_rank']}")
            if case["query"] and case["seed"] and raw.get("blend_weights"):
                w = raw["blend_weights"]
                dz_t = w["query"] * (a["z_text"] - b["z_text"])
                dz_s = w["seed"] * (a["z_seed"] - b["z_seed"])
                lines.append(f"- z-sum contributions to the score difference: text {dz_t:+.3f}, "
                             f"seed {dz_s:+.3f}, total {dz_t + dz_s:+.3f}")
            elif case["query"] and case["seed"]:
                pool = raw["seed_neighborhood"]
                eligible = [t for t, x in ((pair["a"], a), (pair["b"], b)) if x["seed_rank"] <= pool]
                lines.append(f"- seed pool ({pool}): eligible = {eligible or 'neither'}; inside the "
                             f"pool only the text cosine orders them (Δ {fmt(d_text)})")
            elif case["query"]:
                lines.append(f"- text-only: ordered by text cosine alone (Δ {fmt(d_text)})")
            lines.append("")
    return lines


def stats(rows: list[dict], key: str):
    import statistics

    values = [r[key] for r in rows if r.get(key) is not None]
    return (statistics.median(values), max(values)) if values else (None, None)


def write_report(raws: dict, inputs: dict, out_dir: Path) -> None:
    seed = inputs["seed"]
    s = inputs["settings"]
    lines = ["# Ranking comparison", "",
             f"Generated {dt.datetime.now().isoformat(timespec='seconds')} from `inputs.json`. "
             f"Seed: **{seed['title']}** — {seed['artist']} (`{seed['track_id']}`). "
             f"k={s['k']}, artist cap {s['max_per_artist']}, filters {s['filters'] or 'none'}.", "",
             "Model scores show what each method optimises. They do not say which list sounds "
             "better — use `listening.html` for that.", "", "## Methods", ""]
    for name, raw in raws.items():
        lines.append(f"- **{name}** — {raw['label']}. Code `{raw['ref']}` @ `{raw['commit'][:7]}`"
                     f"{' (plus uncommitted changes)' if raw['uncommitted_changes'] else ''}. "
                     f"{method_formula(raw)}. Diversity: MMR λ={raw['diversity_lambda']} over a "
                     "candidate pool of max(k, 50).")
    lines += ["", "Column notes: *text/seed rank* = rank among all other catalog tracks by that "
              "cosine alone; *before div.* = position in the method's own order; *after div.* = "
              "position shown to the user; *gap to next* = this track's score minus the next "
              "track's score in the method's own order (before diversity).", ""]
    for case in inputs["cases"]:
        kind = ("text + seed" if case["query"] and case["seed"] else
                "seed only" if case["seed"] else "text only")
        lines += [f"## `{case['id']}` — {kind}: \"{case['query']}\"" if case["query"]
                  else f"## `{case['id']}` — {kind}", ""]
        tables = {name: case_table(raw, case) for name, raw in raws.items()}
        orders = {name: [r["track_id"] for r in raw["cases"][case["id"]]["results"]]
                  for name, raw in raws.items()}
        if not (case["query"] and case["seed"]) and len({tuple(o) for o in orders.values()}) == 1:
            name = next(iter(raws))
            lines += [f"Both methods return the identical list (this path did not change).", "",
                      *tables[name], ""]
            continue
        for name in raws:
            rows = raws[name]["cases"][case["id"]]["results"]
            med_t, max_t = stats(rows, "text_rank")
            med_s, max_s = stats(rows, "seed_rank")
            lines += [f"### {name}", "",
                      f"Top 10 text rank median {med_t}, worst {max_t}; seed rank median {med_s}, "
                      f"worst {max_s} (of {raws[name]['catalog_size'] - 1}).", "",
                      *tables[name], ""]
        names = list(raws)
        if len(names) == 2:
            shared = set(orders[names[0]]) & set(orders[names[1]])
            lines += [f"Overlap: {len(shared)} of {s['k']} tracks appear in both lists.", ""]
    lines += ["## Why one track beats another", "", *pair_lines(raws, inputs),
              "Word associations shown on the site (per-word percentiles) are model associations "
              "for each word alone; they are not a decomposition of the full-query score above. "
              "Tempo values come from a beat tracker that can read half or double time.", ""]
    (out_dir / "report.md").write_text("\n".join(lines))


def write_listening(raws: dict, inputs: dict, out_dir: Path, api: str) -> None:
    rng = random.Random(20261030)
    seed = inputs["seed"]
    key = {}
    sections = []

    def track_li(r, list_id):
        rid = f"{list_id}-{r['track_id']}"
        rate = "".join(
            f"<label>{label}<select data-rate='{rid}:{dim}'><option></option><option>good</option>"
            f"<option>ok</option><option>poor</option></select></label>"
            for dim, label in (("text", "fits the words"), ("seed", "sounds like the seed")))
        return (f"<li><span class='t'>{html.escape(r['title'] or '')} — "
                f"{html.escape(r['artist'] or '')}</span>"
                f"<audio controls preload='none' src='{api}/audio/{r['track_id']}'></audio>{rate}</li>")

    for case in inputs["cases"]:
        if not (case["query"] and case["seed"]):
            continue
        names = list(raws)
        rng.shuffle(names)
        lists = []
        for n, name in enumerate(names, start=1):
            list_id = f"{case['id']}-L{n}"
            key[list_id] = name
            items = "".join(track_li(r, list_id) for r in raws[name]["cases"][case["id"]]["results"])
            variety = (f"<label>variety of this list<select data-rate='{list_id}:variety'><option>"
                       "</option><option>good</option><option>ok</option><option>poor</option>"
                       "</select></label>")
            lists.append(f"<div class='list'><h3>List {n}</h3>{variety}<ol>{items}</ol></div>")
        sections.append(f"<section><h2>\"{html.escape(case['query'])}\" + seed</h2>"
                        f"<div class='lists'>{''.join(lists)}</div></section>")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Listening comparison</title>
<style>
body{{font:14px system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:16px;background:#fff;color:#111}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}}}
.lists{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}}
li{{margin:10px 0}} .t{{display:block;font-weight:600}} audio{{width:100%;height:32px}}
label{{margin-right:10px;font-size:12px}} textarea{{width:100%;height:140px}}
</style></head><body>
<h1>Listening comparison</h1>
<p>Seed: <b>{html.escape(seed['title'])}</b> — {html.escape(seed['artist'])}
<audio controls preload="none" src="{api}/audio/{seed['track_id']}"></audio></p>
<p>Lists are shown blind and in random order. Play each track; rate how well it fits the words,
how much it sounds like the seed, and each list's variety. Needs the API running on {api}.</p>
{''.join(sections)}
<p><button id="dump">Show my ratings as JSON</button> — save the text to <code>ratings.json</code> in this folder.</p>
<textarea id="out" readonly></textarea>
<details><summary>Key (open after rating)</summary><pre>{html.escape(json.dumps(key, indent=2))}</pre></details>
<script>
document.getElementById('dump').onclick = () => {{
  const r = {{}};
  document.querySelectorAll('select[data-rate]').forEach(s => {{ if (s.value) r[s.dataset.rate] = s.value; }});
  document.getElementById('out').value = JSON.stringify(r, null, 2);
}};
</script></body></html>"""
    (out_dir / "listening.html").write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method")
    parser.add_argument("--inputs", default=str(HERE / "inputs.json"))
    parser.add_argument("--out")
    parser.add_argument("--code-root")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    inputs = json.loads(Path(args.inputs).read_text())
    if args.worker:
        worker(args.code_root, args.method, inputs, args.out)
        return
    out_dir = HERE / "results" / dt.datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir.mkdir(parents=True)
    (out_dir / "inputs.json").write_text(json.dumps(inputs, indent=2))
    raws = {name: run_method(name, spec, Path(args.inputs), out_dir)
            for name, spec in inputs["methods"].items()}
    (out_dir / "results.json").write_text(json.dumps(raws, indent=2))
    write_report(raws, inputs, out_dir)
    write_listening(raws, inputs, out_dir, args.api)
    print(out_dir)


if __name__ == "__main__":
    main()
