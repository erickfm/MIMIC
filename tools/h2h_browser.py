"""Build the h2h browser: one self-contained HTML page of every head-to-head in runs/.

Reads runs/*/run.json (models, lineage) and runs/*/eval/*.result.json (matches), fits a
Bradley-Terry rating per character (each connected set of models separately; draws dropped,
repeat matches pooled as independent games, tiny L2 prior so every rating is finite), and writes
tools/h2h_browser.html with the data embedded.

    python3 tools/h2h_browser.py --out /path/index.html
"""
import argparse, glob, json, os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROD = {"fox": "fox-M-bc2-mlr01-s1.rl3-lr2e5-u200-s1"}  # HF fox-master since 2026-11-16


def load_runs():
    runs = {}
    for f in glob.glob(os.path.join(ROOT, "runs/*/run.json")):
        r = json.load(open(f))
        n = r["name"]
        rec = r.get("recipe") or ""
        runs[n] = dict(
            n=n, char=r.get("char") or n.split("-")[0], stage=r.get("stage"),
            recipe=os.path.basename(rec).replace(".yaml", "") if rec else None,
            parent=r.get("parent"), seed=r.get("seed"), status=r.get("status"),
            tag=r.get("tag"), ov=[o for o in (r.get("overrides") or []) if not o.startswith("resume=")],
            resume=next((o.split("/runs/")[-1].split("/")[0] for o in (r.get("overrides") or [])
                         if o.startswith("resume=") and "/runs/" in o), None),
            host=r.get("host"), started=r.get("started") or r.get("registered"),
            finished=r.get("finished"), wall=r.get("wall_min"), note=r.get("note"),
            size=next((p for p in n.split("-")[1:2] if p in ("XS", "S", "M", "L")), None),
        )
    return runs


def load_matches():
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/*/eval/*.result.json"))):
        r = json.load(open(f))
        out.append(dict(a=r["a"], b=r["b"], aw=r["a_wins"], bw=r["b_wins"], d=r.get("draws", 0),
                        g=r["games"], seed=r["seed"], prec=r.get("precision"),
                        lo=r["wilson95"][0], hi=r["wilson95"][1], p=r["p_two_sided"],
                        sm=r.get("stock_margin_a"), sec=r.get("seconds"), fin=r.get("finished"),
                        commit=r.get("commit"), note=r.get("note")))
    return out


def fit_bt(names, matches, lam=1e-3):
    """Ratings in logits (P(i beats j) = sigmoid(r_i - r_j)) and their covariance."""
    k = {n: i for i, n in enumerate(names)}
    W = np.zeros((len(names),) * 2)
    for m in matches:
        W[k[m["a"]], k[m["b"]]] += m["aw"]; W[k[m["b"]], k[m["a"]]] += m["bw"]
    N = W + W.T
    r = np.zeros(len(names))
    for _ in range(100):
        P = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
        g = (W - N * P).sum(1) - lam * r
        Q = N * P * (1 - P)
        H = np.diag(Q.sum(1) + lam) - Q  # negative Hessian
        step = np.linalg.solve(H, g)
        r += step
        if np.abs(step).max() < 1e-9:
            break
    return r, np.linalg.inv(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, matches = load_runs(), load_matches()
    for m in matches:
        for n in (m["a"], m["b"]):
            runs.setdefault(n, dict(n=n, char=n.split("-")[0], stage=None, status="unknown"))
    coach = set()
    pol = os.path.join(ROOT, "drill/policies.json")
    if os.path.exists(pol):
        coach = {p.split("runs/")[-1].split("/")[0] for p in json.load(open(pol)).values()}
    for n, r in runs.items():
        r["coach"] = n in coach
        r["prod"] = PROD.get(r["char"]) == n
        r["comp"] = None; r["r"] = None

    # connected components of the "played each other" graph
    adj = defaultdict(set)
    for m in matches:
        adj[m["a"]].add(m["b"]); adj[m["b"]].add(m["a"])
    comps, seen = [], set()
    for n in sorted(adj):
        if n in seen:
            continue
        stack, comp = [n], []
        seen.add(n)
        while stack:
            x = stack.pop(); comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); stack.append(y)
        comps.append(sorted(comp))
    comp_out = []
    for ci, comp in enumerate(comps):
        cm = [m for m in matches if m["a"] in comp]
        r, C = fit_bt(comp, cm)
        games = {n: 0 for n in comp}
        for m in cm:
            games[m["a"]] += m["aw"] + m["bw"]; games[m["b"]] += m["aw"] + m["bw"]
        char = runs[comp[0]]["char"]
        anchor = PROD.get(char) if PROD.get(char) in comp else max(
            comp, key=lambda n: (runs[n].get("stage") == "bc", games[n]))
        for i, n in enumerate(comp):
            runs[n]["comp"] = ci; runs[n]["r"] = round(float(r[i]), 4)
        comp_out.append(dict(char=char, members=comp, anchor=anchor,
                             cov=[round(float(x), 5) for x in C.ravel()]))

    data = dict(generated=datetime.now(timezone.utc).isoformat(timespec="minutes"),
                models=sorted(runs.values(), key=lambda r: r["n"]), matches=matches, comps=comp_out)
    html = open(os.path.join(ROOT, "tools/h2h_browser.html")).read()
    html = html.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    with open(a.out, "w") as f:
        f.write(html)
    print(f"{a.out}: {len(runs)} models, {len(matches)} matches, {len(comps)} rating groups")


if __name__ == "__main__":
    main()
