import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os
import re


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
PLOTS_DIR = os.path.join(REPO_DIR, "plots")
U_MIN = 0.0
U_MAX = 1.0
BOTH_POSITIVE_UTILITY_U_MAX = 1.5

POLICY_COLORS = {
    0: "#E5E7EB",
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
}
POLICY_LABELS = {
    0: "No service",
    1: r"$M_1$ only",
    2: r"$M_1 \rightarrow M_2$ cascade",
    3: r"$M_2$ direct",
}
POLICY_CODES = {
    "no_service": 0,
    "M1_only": 1,
    "M1_cascade": 2,
    "M2_direct": 3,
}
POLICY_CMAP = ListedColormap([POLICY_COLORS[code] for code in POLICY_COLORS])
POLICY_NORM = BoundaryNorm(np.arange(-0.5, 4.5, 1), POLICY_CMAP.N)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "figure.titlesize": 14,
    "legend.frameon": False,
    "mathtext.fontset": "cm",
})


# ============================================================
# 1. Core formulas
# ============================================================

def alpha(q, p1):
    return (1 - p1) * (1 - q)


def beta(q, p2):
    return 1 / (p2 + (1 - p2) * q)


def S2(q, p2):
    return beta(q, p2) * p2


def L2(q, p2, t2):
    return beta(q, p2) * t2


def C2(q, p2, c2):
    return beta(q, p2) * c2


def U2(q, params):
    p2, t2, V = params["p2"], params["t2"], params["V"]
    return V * S2(q, p2) - L2(q, p2, t2)


def S1(s, q, params):
    p1, p2 = params["p1"], params["p2"]
    a = alpha(q, p1)
    b = beta(q, p2)
    denom = 1 - a * (1 - s)
    return (p1 + a * b * p2 * s) / denom


def L1(s, q, params):
    p1, p2 = params["p1"], params["p2"]
    t1, t2 = params["t1"], params["t2"]
    a = alpha(q, p1)
    b = beta(q, p2)
    denom = 1 - a * (1 - s)
    return (t1 + a * b * t2 * s) / denom


def C1(s, q, params):
    p1, p2 = params["p1"], params["p2"]
    c1, c2 = params["c1"], params["c2"]
    a = alpha(q, p1)
    b = beta(q, p2)
    denom = 1 - a * (1 - s)
    return (c1 + a * b * c2 * s) / denom


def U1(s, q, params):
    return params["V"] * S1(s, q, params) - L1(s, q, params)


# ============================================================
# 2. Best responses
# ============================================================

def user_best_response_i1(s, params, q_grid):
    q_values = np.asarray(q_grid)
    utilities = U1(s, q_values, params)
    idx = np.argmax(utilities)
    return q_values[idx], utilities[idx]


def user_best_response_i2(params, q_grid):
    q_values = np.asarray(q_grid)
    utilities = U2(q_values, params)
    idx = np.argmax(utilities)
    return q_values[idx], utilities[idx]


def provider_row_i1(s, params, q_grid):
    q_star, W = user_best_response_i1(s, params, q_grid)

    enters = W >= params["u"]
    cost = C1(s, q_star, params)
    success_prob = S1(s, q_star, params)
    abandon_prob = 1 - success_prob
    effective_cost = cost + params["P"] * abandon_prob

    profit = params["R"] - effective_cost if enters else 0.0

    return {
        "i": 1,
        "s": s,
        "q_star": q_star,
        "W": W,
        "enters": enters,
        "cost": cost,
        "success_prob": success_prob,
        "abandon_prob": abandon_prob,
        "effective_cost": effective_cost,
        "profit": profit,
    }


def provider_row_i2(params, q_grid):
    q_star, W = user_best_response_i2(params, q_grid)

    enters = W >= params["u"]
    cost = C2(q_star, params["p2"], params["c2"])
    success_prob = S2(q_star, params["p2"])
    abandon_prob = 1 - success_prob
    effective_cost = cost + params["P"] * abandon_prob

    profit = params["R"] - effective_cost if enters else 0.0

    return {
        "i": 2,
        "s": 0.0,
        "q_star": q_star,
        "W": W,
        "enters": enters,
        "cost": cost,
        "success_prob": success_prob,
        "abandon_prob": abandon_prob,
        "effective_cost": effective_cost,
        "profit": profit,
    }


def build_provider_options(params, s_grid, q_grid):
    rows = [{
        "i": 0,
        "s": np.nan,
        "q_star": np.nan,
        "W": np.nan,
        "enters": False,
        "cost": 0.0,
        "success_prob": np.nan,
        "abandon_prob": np.nan,
        "effective_cost": 0.0,
        "profit": 0.0,
    }]

    for s in s_grid:
        rows.append(provider_row_i1(s, params, q_grid))

    rows.append(provider_row_i2(params, q_grid))

    return pd.DataFrame(rows)


def solve_provider(params, s_grid, q_grid, options=None, allow_negative_profit=False):
    df = build_provider_options(params, s_grid, q_grid) if options is None else options.copy()
    df["enters"] = df["W"] >= params["u"]
    df["profit"] = np.where(df["enters"], params["R"] - df["effective_cost"], 0.0)
    serving_options = df.loc[df["enters"] & (df["i"] != 0)]

    if allow_negative_profit and not serving_options.empty:
        best = serving_options.loc[serving_options["profit"].idxmax()].copy()
    else:
        best = df.loc[df["profit"].idxmax()].copy()

    return df, best


def solve_user_optimum(params, s_grid, q_grid):
    rows = []

    for s in s_grid:
        q_star, W = user_best_response_i1(s, params, q_grid)
        rows.append({
            "i": 1,
            "s": s,
            "q_star": q_star,
            "W": W,
        })

    q_star_2, W2 = user_best_response_i2(params, q_grid)
    rows.append({
        "i": 2,
        "s": 0.0,
        "q_star": q_star_2,
        "W": W2,
    })

    df_user = pd.DataFrame(rows)
    best_user = df_user.loc[df_user["W"].idxmax()].copy()

    return df_user, best_user


# ============================================================
# 3. Regime definitions
# ============================================================

def compute_xis(params):
    xi1 = params["V"] * params["p1"] - params["t1"]
    xi2 = params["V"] * params["p2"] - params["t2"]
    return xi1, xi2


def regime_name(params):
    xi1, xi2 = compute_xis(params)

    if xi1 > 0 and xi2 > 0:
        return "xi1 > 0, xi2 > 0"
    if xi1 < 0 and xi2 < 0:
        return "xi1 < 0, xi2 < 0"
    if xi1 < 0 and xi2 > 0:
        return "xi1 < 0 < xi2"
    if xi1 > 0 and xi2 < 0:
        return "xi1 > 0 > xi2"

    return "boundary case"


# ============================================================
# 4. Parameter sets by xi regime
# ============================================================

base_params = {
    "p1": 0.45,
    "p2": 0.80,
    "c1": 0.10,
    "c2": 0.45,
    "P": 0.50,
    "R": 1.00,
    "u": 0.50,
}

regime_params = {
    # Both models valuable: Vp1 > t1 and Vp2 > t2
    "both_positive": {
        **base_params,
        "V": 2.00,
        "t1": 0.30,
        "t2": 0.70,
    },

    # Both models bad: Vp1 < t1 and Vp2 < t2
    "both_negative": {
        **base_params,
        "V": 0.70,
        "t1": 0.60,
        "t2": 0.90,
    },

    # M1 bad, M2 good: xi1 < 0 < xi2
    "m1_bad_m2_good": {
        **base_params,
        "V": 1.40,
        "t1": 0.80,
        "t2": 0.70,
    },

    # M1 good, M2 bad: xi1 > 0 > xi2
    "m1_good_m2_bad": {
        **base_params,
        "V": 1.20,
        "t1": 0.25,
        "t2": 1.20,
    },
}

comparison_params = {
    "m1_good_m2_bad_low_P": {
        **regime_params["m1_good_m2_bad"],
        "P": 0.10,
    },
}

PLOT_DISPLAY_NAMES = {
    "m1_good_m2_bad": r"M1 Good M2 Bad ($P=0.50$)",
    "m1_good_m2_bad_low_P": r"M1 Good M2 Bad ($P=0.10$)",
}


# ============================================================
# 5. Grids
# ============================================================

s_grid = np.linspace(0, 1, 501)
q_grid = np.linspace(0, 1, 501)
u_grid = np.linspace(U_MIN, U_MAX, 151)
region_u_grid = np.linspace(U_MIN, U_MAX, 1001)
region_R_grid = np.linspace(0, 2.0, 81)
P_grid = np.linspace(0, 10.0, 301)


# ============================================================
# 6. Comparative statics over outside option u
# ============================================================

def sweep_over_u(params, u_grid, s_grid, q_grid, allow_negative_profit=False):
    records = []
    options = build_provider_options(params, s_grid, q_grid)
    _, best_user = solve_user_optimum(params, s_grid, q_grid)

    for u in u_grid:
        p = params.copy()
        p["u"] = u

        _, best_provider = solve_provider(
            p,
            s_grid,
            q_grid,
            options=options,
            allow_negative_profit=allow_negative_profit,
        )

        if best_provider["i"] == 0:
            policy = "no_service"
        elif best_provider["i"] == 2:
            policy = "M2_direct"
        elif best_provider["s"] <= 1e-6:
            policy = "M1_only"
        else:
            policy = "M1_cascade"

        if policy == "no_service":
            routing_gap = np.nan
            market_gap = max(best_user["W"], u) - u
        else:
            routing_gap = best_user["W"] - best_provider["W"]
            market_gap = max(best_user["W"], u) - best_provider["W"]

        records.append({
            "u": u,
            "best_i": best_provider["i"],
            "best_s": best_provider["s"],
            "best_q": best_provider["q_star"],
            "best_W": best_provider["W"],
            "best_profit": best_provider["profit"],
            "best_cost": best_provider["cost"],
            "best_success_prob": best_provider["success_prob"],
            "best_abandon_prob": best_provider["abandon_prob"],
            "best_effective_cost": best_provider["effective_cost"],
            "enters": best_provider["enters"],
            "user_best_i": best_user["i"],
            "user_best_s": best_user["s"],
            "user_best_W": best_user["W"],
            "routing_gap": routing_gap,
            "market_gap": market_gap,
            "misalignment_gap": routing_gap,
            "policy": policy,
        })

    return pd.DataFrame(records)


def sweep_over_P(params, P_grid, s_grid, q_grid):
    records = []
    options = build_provider_options(params, s_grid, q_grid)

    for P in P_grid:
        p = params.copy()
        p["P"] = P
        current_options = options.copy()
        current_options["effective_cost"] = (
            current_options["cost"] + P * current_options["abandon_prob"]
        )
        current_options.loc[current_options["i"] == 0, "effective_cost"] = 0.0

        _, best_provider = solve_provider(
            p,
            s_grid,
            q_grid,
            options=current_options,
        )

        if best_provider["i"] == 0:
            policy = "no_service"
        elif best_provider["i"] == 2:
            policy = "M2_direct"
        elif best_provider["s"] <= 1e-6:
            policy = "M1_only"
        else:
            policy = "M1_cascade"

        records.append({
            "P": P,
            "best_i": best_provider["i"],
            "best_s": best_provider["s"],
            "best_q": best_provider["q_star"],
            "best_W": best_provider["W"],
            "best_profit": best_provider["profit"],
            "best_success_prob": best_provider["success_prob"],
            "best_abandon_prob": best_provider["abandon_prob"],
            "best_effective_cost": best_provider["effective_cost"],
            "policy": policy,
        })

    return pd.DataFrame(records)


# ============================================================
# 7. Plotting over u
# ============================================================

def safe_filename(value):
    value = re.sub(r"\s+", "_", value)
    return re.sub(r"[^A-Za-z0-9_\-\.]", "", value)


def save_figure(fig, filename, output_dir=None):
    out_dir = output_dir or PLOTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def regime_math_label(params):
    xi1, xi2 = compute_xis(params)

    if xi1 > 0 and xi2 > 0:
        return r"$\xi_1 > 0,\; \xi_2 > 0$"
    if xi1 < 0 and xi2 < 0:
        return r"$\xi_1 < 0,\; \xi_2 < 0$"
    if xi1 < 0 and xi2 > 0:
        return r"$\xi_1 < 0 < \xi_2$"
    if xi1 > 0 and xi2 < 0:
        return r"$\xi_1 > 0 > \xi_2$"

    return r"Boundary case"


def plot_title(title_prefix, params):
    xi1, xi2 = compute_xis(params)
    display_name = PLOT_DISPLAY_NAMES.get(
        title_prefix,
        title_prefix.replace("_", " ").title(),
    )
    return (
        f"{display_name}\n"
        f"Regime: {regime_math_label(params)}"
        rf"   ($\xi_1={xi1:.3f}$, $\xi_2={xi2:.3f}$)"
    )


def style_sweep_axis(ax, df_u):
    no_service = df_u["policy"].eq("no_service")
    ax.fill_between(
        df_u["u"],
        0,
        1,
        where=no_service,
        transform=ax.get_xaxis_transform(),
        color=POLICY_COLORS[0],
        alpha=0.8,
        step="mid",
    )
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.set_xlabel(r"Outside option $u$")
    ax.set_xlim(U_MIN, U_MAX)


def plot_u_sweep(df_u, params, title_prefix, output_dir=None):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        constrained_layout=True,
    )

    axes[0, 0].plot(df_u["u"], df_u["best_s"], color="#0072B2", linewidth=2.2)
    axes[0, 0].set_ylabel(r"Cascade probability $s^*$")
    axes[0, 0].set_title(r"Optimal Cascade $s^*$")
    axes[0, 0].set_ylim(-0.03, 1.03)

    axes[0, 1].plot(df_u["u"], df_u["best_profit"], color="#D55E00", linewidth=2.2)
    axes[0, 1].axhline(0, color="#4B5563", linestyle="--", linewidth=1)
    axes[0, 1].set_ylabel(r"Provider profit $\Pi$")
    axes[0, 1].set_title(r"Provider Profit $\Pi$")

    axes[1, 0].plot(df_u["u"], df_u["best_q"], color="#009E73", linewidth=2.2)
    axes[1, 0].set_ylabel(r"Abandonment probability $q^*$")
    axes[1, 0].set_title(r"User Best Response $q^*$")
    axes[1, 0].set_ylim(-0.03, 1.03)

    axes[1, 1].plot(df_u["u"], df_u["misalignment_gap"], color="#CC79A7", linewidth=2.2)
    axes[1, 1].axhline(0, color="#4B5563", linestyle="--", linewidth=1)
    axes[1, 1].set_ylabel(
        r"Routing gap conditional on service $W^{\mathrm{user}} - W^{\mathrm{provider}}$"
    )
    axes[1, 1].set_title("Misalignment")

    for ax in axes.flat:
        style_sweep_axis(ax, df_u)

    axes[0, 0].legend(
        handles=[Patch(facecolor=POLICY_COLORS[0], edgecolor="#6B7280", label="No service")],
        loc="best",
    )

    fig.suptitle(plot_title(title_prefix, params))

    filename = f"{safe_filename(title_prefix)}_u_sweep.png"
    return save_figure(fig, filename, output_dir=output_dir)


def style_P_sweep_axis(ax, df_P):
    no_service = df_P["policy"].eq("no_service")
    ax.fill_between(
        df_P["P"],
        0,
        1,
        where=no_service,
        transform=ax.get_xaxis_transform(),
        color=POLICY_COLORS[0],
        alpha=0.8,
        step="mid",
    )
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.set_xlabel(r"Abandonment penalty $P$")
    ax.set_xlim(P_grid.min(), P_grid.max())


def plot_P_sweep(df_P, params, title_prefix, output_dir=None):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex=True,
        constrained_layout=True,
    )

    axes[0, 0].plot(df_P["P"], df_P["best_s"], color="#0072B2", linewidth=2.2)
    axes[0, 0].set_ylabel(r"Cascade probability $s^*$")
    axes[0, 0].set_title(r"Optimal Cascade $s^*$")
    axes[0, 0].set_ylim(-0.03, 1.03)

    axes[0, 1].plot(df_P["P"], df_P["best_profit"], color="#D55E00", linewidth=2.2)
    axes[0, 1].axhline(0, color="#4B5563", linestyle="--", linewidth=1)
    axes[0, 1].set_ylabel(r"Provider profit $\Pi$")
    axes[0, 1].set_title(r"Provider Profit $\Pi$")

    axes[1, 0].plot(df_P["P"], df_P["best_q"], color="#009E73", linewidth=2.2)
    axes[1, 0].set_ylabel(r"Abandonment probability $q^*$")
    axes[1, 0].set_title(r"User Best Response $q^*$")
    axes[1, 0].set_ylim(-0.03, 1.03)

    axes[1, 1].plot(
        df_P["P"],
        df_P["best_success_prob"],
        color="#CC79A7",
        linewidth=2.2,
    )
    axes[1, 1].set_ylabel(r"Success probability $S^*$")
    axes[1, 1].set_title(r"Success Probability $S^*$")
    axes[1, 1].set_ylim(-0.03, 1.03)

    for ax in axes.flat:
        style_P_sweep_axis(ax, df_P)

    axes[0, 0].legend(
        handles=[Patch(facecolor=POLICY_COLORS[0], edgecolor="#6B7280", label="No service")],
        loc="best",
    )

    fig.suptitle(plot_title(title_prefix, params))

    filename = f"{safe_filename(title_prefix)}_P_sweep.png"
    return save_figure(fig, filename, output_dir=output_dir)


def plot_offered_utility(
    df_u,
    params,
    title_prefix,
    output_dir=None,
    filename_suffix="",
    title_suffix="",
):
    fig, ax = plt.subplots(figsize=(9.5, 6), constrained_layout=True)

    x_values = df_u["u"].to_numpy()
    offered_utility = df_u["best_W"].to_numpy()
    policies = df_u["policy"].to_numpy()
    run_starts = np.r_[0, np.flatnonzero(policies[1:] != policies[:-1]) + 1]
    run_ends = np.r_[run_starts[1:] - 1, len(df_u) - 1]

    for start, end in zip(run_starts, run_ends):
        policy = policies[start]

        if policy == "no_service":
            continue

        # Include the previous point so policy changes remain visible as jumps.
        plot_start = start - 1 if start > 0 and np.isfinite(offered_utility[start - 1]) else start
        ax.plot(
            x_values[plot_start:end + 1],
            offered_utility[plot_start:end + 1],
            color=POLICY_COLORS[POLICY_CODES[policy]],
            linewidth=2.6,
            solid_capstyle="round",
        )

    for start in run_starts[1:]:
        ax.axvline(x_values[start], color="#9CA3AF", linestyle=":", linewidth=1)

    user_optimal_line, = ax.plot(
        df_u["u"],
        df_u["user_best_W"],
        color="#CC79A7",
        linestyle=":",
        linewidth=2,
        label=r"User-optimal utility $W^{\mathrm{user}}$",
    )
    outside_option_line, = ax.plot(
        df_u["u"],
        df_u["u"],
        color="#4B5563",
        linestyle="--",
        linewidth=1.4,
        label=r"Outside option $u$",
    )
    ax.set_ylabel(r"User utility $W$")
    title = f"{plot_title(title_prefix, params)}\nUtility Offered by Provider"
    if title_suffix:
        title = f"{title}\n{title_suffix}"
    ax.set_title(title, pad=12)
    style_sweep_axis(ax, df_u)

    if title_prefix == "both_positive":
        ax.set_ylim(-0.05, 2.0)
        ax.set_xlim(U_MIN, BOTH_POSITIVE_UTILITY_U_MAX)

    benchmark_legend = ax.legend(
        handles=[user_optimal_line, outside_option_line],
        title="Benchmarks",
        loc="upper left",
    )
    ax.add_artist(benchmark_legend)

    policy_handles = []
    for policy in dict.fromkeys(policies):
        code = POLICY_CODES[policy]

        if policy == "no_service":
            handle = Patch(
                facecolor=POLICY_COLORS[code],
                edgecolor="#6B7280",
                label=POLICY_LABELS[code],
            )
        else:
            handle = Line2D(
                [],
                [],
                color=POLICY_COLORS[code],
                linewidth=3,
                label=POLICY_LABELS[code],
            )

        policy_handles.append(handle)

    ax.legend(
        handles=policy_handles,
        title="Provider routing policy",
        loc="lower right",
    )

    filename = f"{safe_filename(title_prefix)}_offered_utility{filename_suffix}.png"
    return save_figure(fig, filename, output_dir=output_dir)


# ============================================================
# 8. Policy region over (u, R)
# ============================================================

def provider_regions_UR(params, u_grid, R_grid, s_grid, q_grid):
    R_values = np.asarray(R_grid)
    region = np.zeros((len(R_values), len(u_grid)))
    cascade_region = np.full((len(R_values), len(u_grid)), np.nan)
    options = build_provider_options(params, s_grid, q_grid)

    # codes:
    # 0 = no service
    # 1 = M1 only
    # 2 = M1 + cascade
    # 3 = M2 direct

    for u_idx, u in enumerate(u_grid):
        eligible = options.loc[options["W"] >= u]

        if eligible.empty:
            continue

        best = eligible.loc[eligible["effective_cost"].idxmin()]

        if best["i"] == 2:
            code = 3
        elif best["s"] <= 1e-6:
            code = 1
        else:
            code = 2

        profitable = R_values > best["effective_cost"]
        region[profitable, u_idx] = code

        if code == 2:
            cascade_region[profitable, u_idx] = best["s"]

    return region, cascade_region


def policy_region_UR(params, u_grid, R_grid, s_grid, q_grid):
    region, _ = provider_regions_UR(params, u_grid, R_grid, s_grid, q_grid)
    return region


def provider_regions_UP(params, u_grid, P_grid, s_grid, q_grid):
    region = np.zeros((len(P_grid), len(u_grid)))
    options = build_provider_options(params, s_grid, q_grid)
    utilities = options["W"].to_numpy(dtype=float)
    costs = options["cost"].to_numpy(dtype=float)
    abandon_probs = options["abandon_prob"].to_numpy(dtype=float)
    i_values = options["i"].to_numpy(dtype=float)
    s_values = options["s"].to_numpy(dtype=float)
    u_values = np.asarray(u_grid)
    eligible = (
        np.isfinite(utilities[:, None])
        & (utilities[:, None] >= u_values[None, :])
    )
    has_eligible = eligible.any(axis=0)

    for P_idx, P in enumerate(P_grid):
        effective_costs = costs + P * abandon_probs
        candidate_costs = np.where(eligible, effective_costs[:, None], np.inf)
        best_indices = np.argmin(candidate_costs, axis=0)
        profitable = (
            has_eligible
            & (params["R"] > effective_costs[best_indices])
        )
        codes = np.where(
            i_values[best_indices] == 2,
            3,
            np.where(s_values[best_indices] <= 1e-6, 1, 2),
        )
        region[P_idx, profitable] = codes[profitable]

    return region


def plot_policy_region(region, params, u_grid, R_grid, title_prefix, output_dir=None):
    fig, ax = plt.subplots(figsize=(9.5, 6), constrained_layout=True)
    ax.imshow(
        region,
        origin="lower",
        aspect="auto",
        extent=[u_grid.min(), u_grid.max(), R_grid.min(), R_grid.max()],
        cmap=POLICY_CMAP,
        norm=POLICY_NORM,
        interpolation="nearest",
    )
    ax.set_xlabel(r"Outside option $u$")
    ax.set_ylabel(r"Provider reward $R$")
    ax.set_title(plot_title(title_prefix, params), pad=12)
    ax.grid(False)

    legend_handles = [
        Patch(
            facecolor=POLICY_COLORS[code],
            edgecolor="#6B7280" if code == 0 else "#FFFFFF",
            label=POLICY_LABELS[code],
        )
        for code in POLICY_COLORS
    ]
    ax.legend(
        handles=legend_handles,
        title="Provider policy",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    filename = f"{safe_filename(title_prefix)}_policy_region.png"
    return save_figure(fig, filename, output_dir=output_dir)


def plot_policy_region_UP(region, params, u_grid, P_grid, title_prefix, output_dir=None):
    fig, ax = plt.subplots(figsize=(9.5, 6), constrained_layout=True)
    ax.imshow(
        region,
        origin="lower",
        aspect="auto",
        extent=[u_grid.min(), u_grid.max(), P_grid.min(), P_grid.max()],
        cmap=POLICY_CMAP,
        norm=POLICY_NORM,
        interpolation="nearest",
    )
    ax.set_xlabel(r"Outside option $u$")
    ax.set_ylabel(r"Abandonment penalty $P$")
    ax.set_title(plot_title(title_prefix, params), pad=12)
    ax.grid(False)

    legend_handles = [
        Patch(
            facecolor=POLICY_COLORS[code],
            edgecolor="#6B7280" if code == 0 else "#FFFFFF",
            label=POLICY_LABELS[code],
        )
        for code in POLICY_COLORS
    ]
    ax.legend(
        handles=legend_handles,
        title="Provider policy",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
    )

    filename = f"{safe_filename(title_prefix)}_policy_region_UP.png"
    return save_figure(fig, filename, output_dir=output_dir)


def plot_cascade_region(cascade_region, params, u_grid, R_grid, title_prefix, output_dir=None):
    fig, ax = plt.subplots(figsize=(9.5, 6), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(POLICY_COLORS[0])

    image = ax.imshow(
        cascade_region,
        origin="lower",
        aspect="auto",
        extent=[u_grid.min(), u_grid.max(), R_grid.min(), R_grid.max()],
        cmap=cmap,
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xlabel(r"Outside option $u$")
    ax.set_ylabel(r"Provider reward $R$")
    ax.set_title(f"{plot_title(title_prefix, params)}\nCascade Intensity", pad=12)
    ax.grid(False)

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(r"Optimal cascade probability $s^*$")
    ax.legend(
        handles=[
            Patch(
                facecolor=POLICY_COLORS[0],
                edgecolor="#6B7280",
                label="Cascade not selected",
            )
        ],
        loc="lower right",
        fontsize=9,
        frameon=True,
        framealpha=0.9,
        facecolor="white",
        edgecolor="#D1D5DB",
        borderpad=0.45,
        handlelength=1.4,
        handleheight=0.8,
    )

    filename = f"{safe_filename(title_prefix)}_cascade_region.png"
    return save_figure(fig, filename, output_dir=output_dir)


# ============================================================
# 9. Run all regimes
# ============================================================

if __name__ == "__main__":

    all_results = {}

    for name, params in {**regime_params, **comparison_params}.items():
        xi1, xi2 = compute_xis(params)

        print("\n" + "=" * 70)
        print(f"Running regime: {name}")
        print(f"xi1 = {xi1:.4f}, xi2 = {xi2:.4f}")
        print(f"Regime name: {regime_name(params)}")

        df_u = sweep_over_u(params, u_grid, s_grid, q_grid)
        all_results[name] = df_u

        print(df_u.head())
        print(df_u.tail())

        # ensure output directory per regime
        regime_out = os.path.join(PLOTS_DIR, name)
        os.makedirs(regime_out, exist_ok=True)

        u_sweep_path = plot_u_sweep(df_u, params, title_prefix=name, output_dir=regime_out)
        offered_utility_df = df_u
        if name == "both_positive":
            offered_utility_df = sweep_over_u(
                params,
                np.linspace(U_MIN, BOTH_POSITIVE_UTILITY_U_MAX, 226),
                s_grid,
                q_grid,
            )

        offered_utility_path = plot_offered_utility(
            offered_utility_df,
            params,
            title_prefix=name,
            output_dir=regime_out,
        )

        region, cascade_region = provider_regions_UR(
            params,
            u_grid=region_u_grid,
            R_grid=region_R_grid,
            s_grid=s_grid,
            q_grid=q_grid,
        )

        policy_region_path = plot_policy_region(
            region,
            params,
            u_grid=region_u_grid,
            R_grid=region_R_grid,
            title_prefix=name,
            output_dir=regime_out,
        )
        cascade_region_path = plot_cascade_region(
            cascade_region,
            params,
            u_grid=region_u_grid,
            R_grid=region_R_grid,
            title_prefix=name,
            output_dir=regime_out,
        )

        print(f"Saved plot: {u_sweep_path}")
        print(f"Saved plot: {offered_utility_path}")
        print(f"Saved plot: {policy_region_path}")
        print(f"Saved plot: {cascade_region_path}")

        if name in regime_params:
            df_P = sweep_over_P(params, P_grid, s_grid, q_grid)
            P_sweep_path = plot_P_sweep(
                df_P,
                params,
                title_prefix=name,
                output_dir=regime_out,
            )
            region_UP = provider_regions_UP(
                params,
                u_grid=region_u_grid,
                P_grid=P_grid,
                s_grid=s_grid,
                q_grid=q_grid,
            )
            policy_region_UP_path = plot_policy_region_UP(
                region_UP,
                params,
                u_grid=region_u_grid,
                P_grid=P_grid,
                title_prefix=name,
                output_dir=regime_out,
            )

            print(f"Saved plot: {P_sweep_path}")
            print(f"Saved plot: {policy_region_UP_path}")
