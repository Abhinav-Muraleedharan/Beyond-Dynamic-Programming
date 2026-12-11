"""Figures + markdown tables from results/deterministic/*.json."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import CONFIGS, FIGS, RESULTS, make_env
from .slp import faber_schauder

# fixed entity -> colour (validated categorical palette, slot order)
COLORS = {
    "SLP-exact (FS + Alg.3 GD)": "#257de0",
    "SLP-exact (FS + exact min)": "#6a4ce2",
    "SLP-approx (poly deg 2)": "#00b894",
    "SLP-approx (sample min, ablation)": "#ee7fac",
    "Random shooting MPC": "#f2a600",
    "CEM MPC": "#f47230",
    "DP": "#008a17",
    "LQR (quantised)": "#ec4647",
}
SHORT = {
    "SLP-exact (FS + Alg.3 GD)": "SLP exact, Alg.3 GD",
    "SLP-exact (FS + exact min)": "SLP exact, exact min",
    "SLP-approx (poly deg 2)": "SLP approx (quadratic)",
    "SLP-approx (sample min, ablation)": "SLP approx, sample-min",
    "Random shooting MPC": "Random shooting",
    "CEM MPC": "CEM",
    "DP": "DP (value iteration)",
    "LQR (quantised)": "LQR (quantised)",
}
TXT, TXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

ENV_ORDER = ["GridWorld", "BusEngine", "DoubleIntegrator", "Pendulum", "MountainCar", "CartPole"]


def canon(method):
    if method.startswith(("Value iteration", "Grid value iteration")):
        return "DP"
    return method


def load(name):
    p = os.path.join(RESULTS, name)
    return json.load(open(p)) if os.path.exists(p) else None


def native(env, r):
    """Native, interpretable episode metric."""
    if env == "CartPole":
        return r["steps"]  # steps balanced (max 500)
    if env in ("MountainCar", "GridWorld"):
        return r["steps"] if r["success"] else np.nan  # steps to goal
    return r["total_cost"]


NATIVE_LABEL = {
    "CartPole": "steps balanced (max 500)", "MountainCar": "steps to goal", "GridWorld": "steps to goal",
    "BusEngine": "total cost (300 steps)", "DoubleIntegrator": "total cost", "Pendulum": "total cost",
}


# ---------------------------------------------------------------------------
def report_e2(lines):
    d = load("closed_loop_compare_all.json")
    if d is None:
        return
    R = d["results"]
    lines.append(f"\n## E2. Closed-loop control at matched budget (J = {d['Js'][0]}, "
                 f"{2 ** d['Js'][0] + 1} sequences / decision, {d['episodes']} initial states)\n")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, env in zip(axes.ravel(), ENV_ORDER):
        rs = [r for r in R if r["env"] == env]
        methods = list(dict.fromkeys(r["method"] for r in rs))
        methods = [m for m in methods if not m.startswith("Policy iteration")]
        lines.append(f"\n### {env}  (horizon N = {CONFIGS[env].N}, episode T = {CONFIGS[env].T}, "
                     f"gamma = {make_env(env).gamma})\n")
        hdr = "| Method | discounted cost | " + NATIVE_LABEL[env] + " | success | "
        if env in ("GridWorld", "BusEngine"):
            hdr += "gap to J*(x0) | "
        hdr += "sim steps / decision | plan ms / decision |"
        lines.append(hdr)
        lines.append("|" + "---|" * (hdr.count("|") - 1))
        means, errs, cols, labels = [], [], [], []
        for m in methods:
            mr = [r for r in rs if r["method"] == m]
            dc = np.array([r["disc_cost"] for r in mr])
            nat = np.array([native(env, r) for r in mr], float)
            succ = np.mean([r["success"] for r in mr])
            nat_s = f"{np.nanmean(nat):.1f}" if np.isfinite(nat).any() else "-"
            row = f"| {m} | {dc.mean():.2f} ± {dc.std():.2f} | {nat_s} | {succ:.0%} | "
            if env in ("GridWorld", "BusEngine"):
                gap = np.array([r["disc_cost"] - r["V_star_x0"] for r in mr])
                rel = gap / np.maximum(np.abs([r["V_star_x0"] for r in mr]), 1e-9)
                row += f"{gap.mean():.2f} ({100 * rel.mean():.1f}%) | "
            row += f"{np.mean([r['sim_steps_per_decision'] for r in mr]):.0f} | " \
                   f"{1000 * np.mean([r['plan_time_per_decision'] for r in mr]):.2f} |"
            lines.append(row)
            if env == "CartPole":
                means.append(nat.mean())
                errs.append(nat.std())
            else:
                means.append(dc.mean())
                errs.append(dc.std())
            cols.append(COLORS[canon(m)])
            labels.append(SHORT[canon(m)])
        y = np.arange(len(means))
        ax.barh(y, means, xerr=errs, color=cols, height=0.7, error_kw=dict(ecolor=TXT2, lw=0.8))
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_title(env, color=TXT, loc="left", fontsize=10)
        ax.set_xlabel("steps balanced (higher is better)" if env == "CartPole" else "discounted cost (lower is better)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("E2 — closed-loop performance at a matched budget, mean ± sd over 20 initial states", x=0.01, ha="left", color=TXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "e2_closed_loop.png"))
    plt.close(fig)
    lines.append("\n![E2](../results/deterministic/figures/e2_closed_loop.png)\n")


def dp_reference(env_name, episodes):
    """Mean discounted cost of the DP policy on exactly the E3 initial states."""
    from .common import make_controllers, run_episode
    env, ctrls = make_controllers(env_name, J=2, dp=True)
    ctrl = next(c for c in ctrls if canon(c.name) == "DP")
    X0 = env.sample_initial_states(episodes, np.random.default_rng(12345))
    return float(np.mean([run_episode(env, ctrl, int(x) if env.tabular else x, CONFIGS[env_name].T, 0)["disc_cost"]
                          for x in X0]))


# ---------------------------------------------------------------------------
def report_e3(lines):
    d = load("closed_loop_budget_all.json")
    if d is None:
        return
    R = d["results"]
    envs = [e for e in ENV_ORDER if any(r["env"] == e for r in R)]
    lines.append(f"\n## E3. Budget sweep (sequences per decision = 2^J + 1, J in {d['Js']}, "
                 f"{d['episodes']} initial states)\n")
    lines.append("Mean discounted closed-loop cost (lower is better).\n")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, env in zip(axes.ravel(), envs):
        rs = [r for r in R if r["env"] == env]
        methods = list(dict.fromkeys(r["method"] for r in rs))
        lines.append(f"\n**{env}**\n")
        lines.append("| Method | " + " | ".join(f"J={J}" for J in d["Js"]) + " |")
        lines.append("|---|" + "---|" * len(d["Js"]))
        for m in methods:
            ys = [np.mean([r["disc_cost"] for r in rs if r["method"] == m and r["J"] == J]) for J in d["Js"]]
            sr = [np.mean([r["success"] for r in rs if r["method"] == m and r["J"] == J]) for J in d["Js"]]
            ax.plot(d["Js"], ys, "-o", color=COLORS[m], lw=2, ms=4, label=SHORT[m])
            lines.append(f"| {m} | " + " | ".join(f"{y:.2f} ({s:.0%})" for y, s in zip(ys, sr)) + " |")
        v = dp_reference(env, d["episodes"])
        lines.append(f"| DP reference (same initial states) | {v:.2f} | | | | |")
        ax.axhline(v, color=COLORS["DP"], lw=1.2, ls="--")
        ax.text(d["Js"][-1], v, " DP", color=TXT2, va="center", fontsize=8)
        ax.set_title(env, loc="left", color=TXT, fontsize=10)
        ax.set_xlabel("J  (budget = 2^J + 1 sequences)")
        ax.set_ylabel("discounted cost")
    lines.append("\n(percent = success rate)\n")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("E3 — closed-loop cost vs per-decision simulation budget (dashed: DP)", x=0.01, ha="left", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIGS, "e3_budget.png"))
    plt.close(fig)
    lines.append("\n![E3](../results/deterministic/figures/e3_budget.png)\n")


# ---------------------------------------------------------------------------
def report_e1(lines):
    d = load("value_accuracy.json")
    if d is None:
        return
    rows = d["rows"]
    lines.append("\n## E1. Accuracy of J*(x) = min_l S(l, x) vs exact DP (all states)\n")
    lines.append("Mean relative error (estimate − J*)/J* (negative = under-estimate, i.e. the estimate is "
                 "not an achievable cost), and fraction of states whose first action is optimal.\n")
    series = [
        ("FS exact min", "fs_min", "fs_min_act_ok", "SLP-exact (FS + exact min)"),
        ("FS + Alg.3 GD (model value)", "gd_model", None, "SLP-exact (FS + Alg.3 GD)"),
        ("FS + Alg.3 GD (true S(l*))", "gd_true", "gd_ok", "SLP-exact (FS + Alg.3 GD)"),
        ("FS + Hoelder (true S(l*))", "hold_true", "hold_ok", None),
        ("Quadratic fit (Alg.4)", "poly", None, "SLP-approx (poly deg 2)"),
        ("Best uniform sample", "poly_samplemin", None, "SLP-approx (sample min, ablation)"),
        ("Random shooting", "rs", "rs_ok", "Random shooting MPC"),
        ("CEM", "cem", "cem_ok", "CEM MPC"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, env in zip(axes, ["GridWorld", "BusEngine"]):
        rs = [r for r in rows if r["env"] == env]
        Js = sorted(set(r["J"] for r in rs))
        lines.append(f"\n**{env}** (horizon N = {CONFIGS[env].N}; finite-horizon optimum J_N* has rel. err "
                     f"{np.mean([(r['V_N'] - r['V_star']) / r['V_star'] for r in rs if r['J'] == Js[0]]):.2e})\n")
        lines.append("| Estimator | " + " | ".join(f"J={J}" for J in Js) + " |")
        lines.append("|---|" + "---|" * len(Js))
        for label, key, okkey, col in series:
            cells, ys = [], []
            for J in Js:
                sub = [r for r in rs if r["J"] == J and r.get(key) is not None]
                if not sub:
                    cells.append("-")
                    ys.append(np.nan)
                    continue
                e = np.mean([(r[key] - r["V_star"]) / r["V_star"] for r in sub])
                c = f"{100 * e:+.1f}%"
                if okkey:
                    c += f" / {np.mean([r[okkey] for r in sub]):.0%}"
                cells.append(c)
                ys.append(100 * e)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
            if col and "model value" not in label:
                ax.plot(Js, ys, "-o", color=COLORS[col], lw=2, ms=4, label=label)
        ax.set_yscale("log")
        ax.set_title(env, loc="left", color=TXT, fontsize=10)
        ax.set_xlabel("J  (2^J + 1 evaluations of S)")
        ax.set_ylabel("mean relative error vs J* (%)")
    lines.append("\n(cells: relative error / fraction of states with an optimal first action)\n")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("E1 — relative error of min_l S(l,x) estimates vs exact J* (log scale, 0% = DP)", x=0.01, ha="left", color=TXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(FIGS, "e1_value_accuracy.png"))
    plt.close(fig)
    lines.append("\n![E1](../results/deterministic/figures/e1_value_accuracy.png)\n")


# ---------------------------------------------------------------------------
def report_e4_e5(lines):
    d = load("fractal_study.json")
    if d is None:
        return
    lines.append("\n## E4. Optimising the Faber–Schauder expansion (J = 10, 30 states / env)\n")
    lines.append("gap = (value found − global min of expansion) / (max − min); hit = gap < 0.1%. "
                 "'flat fraction' = share of adjacent l-grid points (J=16) with identical S (a flat S makes every "
                 "optimiser 'hit' trivially). 'gain from J=16' = (min at J=10 − min at J=16) / (max at J=10 − min at J=16).\n")
    opts = [("gd_repo", "Alg.3 GD (repo)"), ("gd_paper", "Alg.3 GD (paper, η=1e-3)"),
            ("gd_multistart", "GD ×20 restarts"), ("holder", "Hoelder fixed point (repo)"),
            ("nodes", "exact node min")]
    lines.append("| Env | " + " | ".join(o[1] for o in opts) + " | flat fraction of S | gain from J=16 |")
    lines.append("|---|" + "---|" * (len(opts) + 2))
    for env in ENV_ORDER:
        rs = [r for r in d["e4"] if r["env"] == env]
        if not rs:
            continue
        cells = [f"{np.mean([r[o + '_hit'] for r in rs]):.0%} hit, gap {np.mean([r[o + '_gap'] for r in rs]):.3f}, "
                 f"{np.mean([r[o + '_evals'] for r in rs]):.0f} evals" for o, _ in opts]
        lines.append(f"| {env} | " + " | ".join(cells) +
                     f" | {np.mean([r['flat_frac'] for r in rs]):.0%} | {np.mean([(r['node_min'] - r['fine_min']) / max(r['node_max'] - r['fine_min'], 1e-12) for r in rs]):.3f} |")

    lines.append("\n## E5. Roughness of S(l, x) vs discount factor (CartPole, cost xᵀQx, x = [0.5,0,0,0])\n")
    lines.append("| gamma | horizon N | empirical Hoelder exponent | strict local minima (J=10 grid) | "
                 "Alg.3 GD hit rate | Alg.3 mean gap |")
    lines.append("|---|---|---|---|---|---|")
    for r in d["e5"]:
        lines.append(f"| {r['gamma']} | {r['N']} | {r['holder_alpha']:.3f} | {r['n_local_minima']} | "
                     f"{r['gd_hit']:.0%} | {r['gd_gap']:.3f} |")
    show = ["0.5", "0.8", "0.99"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, g in zip(axes, show):
        v = np.array(d["e5_curves"][g])
        ax.plot(np.linspace(0, 1, len(v)), v, color="#257de0", lw=0.5)
        ax.set_title(f"S(l, x), γ = {g}", loc="left", color=TXT, fontsize=10)
        ax.set_xlabel("life value l")
    axes[0].set_ylabel("discounted cost")
    gs = [r["gamma"] for r in d["e5"]]
    axes[3].plot(gs, [r["holder_alpha"] for r in d["e5"]], "-o", color="#257de0", lw=2, ms=4)
    axes[3].set_xlabel("γ")
    axes[3].set_ylabel("empirical Hoelder exponent")
    axes[3].set_title("Smoothness falls as γ → 1", loc="left", color=TXT, fontsize=10)
    fig.suptitle("E5 — CartPole (cost xᵀQx), x = [0.5, 0, 0, 0]", x=0.01, ha="left", color=TXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "e5_gamma_roughness.png"))
    plt.close(fig)
    lines.append("\n![E5](../results/deterministic/figures/e5_gamma_roughness.png)\n")


def illustrate_fs():
    """S(l,x) for a CartPole state and its truncated Faber-Schauder expansions."""
    env = make_env("Pendulum")
    x = np.array([np.pi - 0.3, 0.0])
    N, g = CONFIGS["Pendulum"].N, env.gamma
    fine = faber_schauder(env, x, 14, N, g)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    l = np.linspace(0, 1, 2**14 + 1)
    ax.plot(l, fine.node_values, color="#c3c3c3", lw=0.6, label="S(l, x)  (2^14 + 1 evaluations)")
    for J, c in [(4, "#f47230"), (7, "#00b894"), (10, "#257de0")]:
        fs = faber_schauder(env, x, J, N, g)
        ll = np.linspace(0, 1, 2000)
        ax.plot(ll, fs(ll), color=c, lw=1.5, label=f"FS expansion, J={J}")
    ax.set_xlabel("life value l")
    ax.set_ylabel("discounted cost")
    ax.set_title("Pendulum, x = (π−0.3, 0): score-life function and truncated Faber–Schauder expansions",
                 loc="left", color=TXT, fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fs_illustration.png"))
    plt.close(fig)


def main():
    lines = ["# Deterministic benchmark: generated tables\n",
             "_Auto-generated by `deterministic_experiments/make_report.py`; see "
             "`reports/deterministic_comparison.md` for the discussion._\n"]
    report_e1(lines)
    report_e2(lines)
    report_e3(lines)
    report_e4_e5(lines)
    illustrate_fs()
    report_improvements()
    out = os.path.join(os.path.dirname(RESULTS), "..", "reports", "deterministic_tables.md")
    with open(os.path.normpath(out), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.normpath(out))



# ---------------------------------------------------------------------------
# Improvements (slp_plus.py): I1 ablation, I2 budget, I3 value accuracy
# ---------------------------------------------------------------------------

COLORS_IMP = {
    "SLP exact, exact min (old)": "#6a4ce2",
    "SLP approx, quadratic (old)": "#00b894",
    "Random shooting": "#f2a600",
    "CEM": "#f47230",
    "DP": "#008a17",
    "SLP+ portfolio (full)": "#257de0",
    "SLP+ SOO multi-scale": "#ee7fac",
    "SLP-approx+ (q=0.25, CRN)": "#ec4647",
}
OLD_MAP = {
    "SLP-exact (FS + exact min)": "SLP exact, exact min (old)",
    "SLP-approx (poly deg 2)": "SLP approx, quadratic (old)",
    "Random shooting MPC": "Random shooting",
    "CEM MPC": "CEM",
}


def _metric_rows(env, rs, label):
    dc = np.array([r["disc_cost"] for r in rs])
    nat = np.array([native(env, r) for r in rs], float)
    succ = np.mean([r["success"] for r in rs])
    nat_s = f"{np.nanmean(nat):.1f}" if np.isfinite(nat).any() else "-"
    row = f"| {label} | {dc.mean():.2f} ± {dc.std():.2f} | {nat_s} | {succ:.0%} | "
    if env in ("GridWorld", "BusEngine"):
        gap = np.array([r["disc_cost"] - r["V_star_x0"] for r in rs])
        rel = gap / np.maximum(np.abs([r["V_star_x0"] for r in rs]), 1e-9)
        row += f"{100 * rel.mean():.1f}% | "
    row += f"{1000 * np.mean([r['plan_time_per_decision'] for r in rs]):.1f} |"
    return row, dc, nat


def report_improvements():
    old = load("closed_loop_compare_all.json")
    new = load("improvements_ablation.json")
    lines = ["# Improved Score-life programming: generated tables\n",
             "_Auto-generated by `deterministic_experiments/make_report.py`; discussion in "
             "`reports/slp_improvements.md`._\n"]
    if new:
        lines.append(f"\n## I1. Closed loop at J = 10 (1025 sequences / decision), {new['episodes']} initial states "
                     "(same states and seeds as E2)\n")
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
        for ax, env in zip(axes.ravel(), ENV_ORDER):
            hdr = "| Method | discounted cost | " + NATIVE_LABEL[env] + " | success | "
            if env in ("GridWorld", "BusEngine"):
                hdr += "gap to J* | "
            hdr += "plan ms / decision |"
            lines += [f"\n### {env}\n", hdr, "|" + "---|" * (hdr.count("|") - 1)]
            bars = []
            for m in list(dict.fromkeys(r["method"] for r in old["results"] if r["env"] == env)):
                if m.startswith("Policy iteration"):
                    continue
                rs = [r for r in old["results"] if r["env"] == env and r["method"] == m]
                lab = "DP" if canon(m) == "DP" else OLD_MAP.get(m, m)
                row, dc, nat = _metric_rows(env, rs, ("*(E2)* " + m))
                lines.append(row)
                if lab in COLORS_IMP:
                    bars.append((lab, nat if env == "CartPole" else dc))
            for m in dict.fromkeys(r["method"] for r in new["results"] if r["env"] == env):
                rs = [r for r in new["results"] if r["env"] == env and r["method"] == m]
                row, dc, nat = _metric_rows(env, rs, ("**" + m.strip() + "**") if not m.startswith(" ") else m.replace("  -", "&nbsp;&nbsp;– ablation:"))
                lines.append(row)
                if m in COLORS_IMP:
                    bars.append((m, nat if env == "CartPole" else dc))
            order = ["SLP exact, exact min (old)", "SLP approx, quadratic (old)", "SLP+ portfolio (full)",
                     "SLP+ SOO multi-scale", "SLP-approx+ (q=0.25, CRN)", "Random shooting", "CEM", "DP"]
            bd = dict(bars)
            labs = [o for o in order if o in bd]
            y = np.arange(len(labs))
            ax.barh(y, [bd[l].mean() for l in labs], xerr=[bd[l].std() for l in labs],
                    color=[COLORS_IMP[l] for l in labs], height=0.7, error_kw=dict(ecolor=TXT2, lw=0.8))
            ax.set_yticks(y, labs, fontsize=8)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_title(env, loc="left", color=TXT, fontsize=10)
            ax.set_xlabel("steps balanced (higher is better)" if env == "CartPole" else "discounted cost (lower is better)")
        fig.suptitle("I1 — improved SLP vs original SLP and baselines (J = 10, mean ± sd over 20 initial states)",
                     x=0.01, ha="left", color=TXT)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "i1_improvements.png"))
        plt.close(fig)
        lines.append("\n![I1](../results/deterministic/figures/i1_improvements.png)\n")

    bud = load("improvements_budget.json")
    e3 = load("closed_loop_budget_all.json")
    if bud:
        lines.append(f"\n## I2. Budget sweep ({bud['episodes']} initial states, same as E3)\n")
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for ax, env in zip(axes.ravel(), ENV_ORDER):
            lines += [f"\n**{env}** — discounted cost (success)\n",
                      "| Method | " + " | ".join(f"J={J}" for J in bud["Js"]) + " |", "|---|" + "---|" * len(bud["Js"])]
            series = []
            for m in dict.fromkeys(r["method"] for r in bud["results"] if r["env"] == env):
                series.append((m, m, bud["results"]))
            for m in ["SLP-exact (FS + exact min)", "SLP-approx (poly deg 2)", "Random shooting MPC", "CEM MPC"]:
                series.append((m, OLD_MAP[m], e3["results"]))
            for m, lab, R in series:
                ys, ss = [], []
                for J in bud["Js"]:
                    rr = [r for r in R if r["env"] == env and r["method"] == m and r["J"] == J]
                    ys.append(np.mean([r["disc_cost"] for r in rr]))
                    ss.append(np.mean([r["success"] for r in rr]))
                lines.append(f"| {lab} | " + " | ".join(f"{y:.2f} ({s:.0%})" for y, s in zip(ys, ss)) + " |")
                ax.plot(bud["Js"], ys, "-o", color=COLORS_IMP[lab], lw=2, ms=4, label=lab)
            v = dp_reference(env, bud["episodes"])
            lines.append(f"| DP reference | {v:.2f} | | | |")
            ax.axhline(v, color=COLORS_IMP["DP"], lw=1.2, ls="--")
            ax.set_title(env, loc="left", color=TXT, fontsize=10)
            ax.set_xlabel("J  (budget = 2^J + 1 sequences)")
            ax.set_ylabel("discounted cost")
        h, l_ = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(h, l_, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle("I2 — closed-loop cost vs budget: improved (SLP+, SLP-approx+) vs original SLP and MPC (dashed: DP)",
                     x=0.01, ha="left", color=TXT)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(os.path.join(FIGS, "i2_budget.png"))
        plt.close(fig)
        lines.append("\n![I2](../results/deterministic/figures/i2_budget.png)\n")

    va_new, va_old = load("improved_value_accuracy.json"), load("value_accuracy.json")
    if va_new and va_old:
        lines.append("\n## I3. Open-loop value accuracy vs exact DP (relative error / optimal first action)\n")
        for env in ["GridWorld", "BusEngine"]:
            lines += [f"\n**{env}**\n", "| Estimator | " + " | ".join(f"J={J}" for J in va_new["Js"]) + " |",
                      "|---|" + "---|" * len(va_new["Js"])]
            for lab, src, k, okk in [
                ("SLP exact, exact min (old)", va_old, "fs_min", "fs_min_act_ok"),
                ("SLP exact, Alg.3 GD (old)", va_old, "gd_true", "gd_ok"),
                ("Random shooting", va_old, "rs", "rs_ok"), ("CEM", va_old, "cem", "cem_ok"),
                ("SOO, one step per digit", va_new, "soo_1", "soo_1_ok"),
                ("SOO, multi-scale", va_new, "soo_geo", "soo_geo_ok"),
                ("Grid, multi-scale", va_new, "grid_geo", "grid_geo_ok"),
                ("SLP+ portfolio", va_new, "portfolio", "portfolio_ok"),
            ]:
                cells = []
                for J in va_new["Js"]:
                    r = [x for x in src["rows"] if x["env"] == env and x["J"] == J]
                    e = np.mean([(x[k] - x["V_star"]) / x["V_star"] for x in r])
                    cells.append(f"{100 * e:+.1f}% / {np.mean([x[okk] for x in r]):.0%}")
                lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    out = os.path.normpath(os.path.join(RESULTS, "..", "..", "reports", "slp_improvements_tables.md"))
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
