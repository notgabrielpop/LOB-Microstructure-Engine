#!/usr/bin/env python3
"""
optimizer.py — Hyperparameter grid search for HFT execution engine.

Runs the compiled C++ backtest binary across a grid of (gamma, alpha_weight)
values, scrapes Sharpe and PnL from stdout, and generates a heatmap.

Usage:
    python3 optimizer.py                       # defaults
    python3 optimizer.py --binary ./hft_backtest --data data/foo.csv
"""

import subprocess
import re
import sys
import os
import argparse
import itertools
from pathlib import Path

import numpy as np

# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

GAMMA_GRID            = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
ALPHA_WEIGHT_GRID     = [0.0, 0.5, 1.0, 2.0]
TOXIC_THRESHOLD_GRID  = [0.0, 0.5, 0.7, 0.85, 0.95]
K_STATIC              = 20.0    # calibrated for BTC: higher k → tighter base spread

# Regex patterns to scrape the C++ binary output
RE_PNL   = re.compile(r"^Final PnL:\s*([-\d.]+)", re.MULTILINE)
RE_SHARP = re.compile(r"^Sharpe:\s*([-\d.]+)",    re.MULTILINE)


def parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HFT hyperparameter grid search")
    p.add_argument("--binary", default="./hft_backtest",
                   help="Path to compiled C++ backtest binary")
    p.add_argument("--data", default="data/BTCUSDT-bookDepth-2024-03-01.csv",
                   help="Path to Binance depth CSV")
    p.add_argument("--output", default="sharpe_heatmap.png",
                   help="Output heatmap filename")
    p.add_argument("--timeout", type=int, default=60,
                   help="Per-run timeout in seconds")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
# Grid search
# ═══════════════════════════════════════════════════════════════════════════

def run_backtest(binary: str, data: str, gamma: float, k: float,
                 alpha_weight: float, toxic_threshold: float,
                 timeout: int) -> dict:
    """Run a single backtest and return scraped results."""
    cmd = [
        binary,
        "--data",             data,
        "--gamma",            f"{gamma:.6f}",
        "--k",                f"{k:.4f}",
        "--alpha_weight",     f"{alpha_weight:.4f}",
        "--toxic_threshold",  f"{toxic_threshold:.4f}",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(binary)) or ".",
        )

        stdout = result.stdout

        pnl_match   = RE_PNL.search(stdout)
        sharp_match = RE_SHARP.search(stdout)

        if not pnl_match or not sharp_match:
            print(f"  WARNING: Could not parse output for "
                  f"gamma={gamma}, alpha_weight={alpha_weight}",
                  file=sys.stderr)
            if result.stderr:
                print(f"  stderr: {result.stderr.strip()}", file=sys.stderr)
            return {"pnl": float("nan"), "sharpe": float("nan"), "rc": result.returncode}

        return {
            "pnl":    float(pnl_match.group(1)),
            "sharpe": float(sharp_match.group(1)),
            "rc":     result.returncode,
        }

    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT: gamma={gamma}, alpha_weight={alpha_weight}",
              file=sys.stderr)
        return {"pnl": float("nan"), "sharpe": float("nan"), "rc": -1}

    except FileNotFoundError:
        print(f"  ERROR: Binary not found: {binary}", file=sys.stderr)
        print(f"  Run: g++ -std=c++20 -O2 -I include -o hft_backtest "
              f"src/hft_backtest.cpp", file=sys.stderr)
        sys.exit(1)

    except Exception as e:
        print(f"  ERROR: {e}", file=sys.stderr)
        return {"pnl": float("nan"), "sharpe": float("nan"), "rc": -1}


def run_grid_search(binary: str, data: str, timeout: int):
    """Run the full 3D grid search (gamma × alpha_weight × toxic_threshold)."""
    combos = list(itertools.product(GAMMA_GRID, ALPHA_WEIGHT_GRID, TOXIC_THRESHOLD_GRID))
    total  = len(combos)

    print(f"\n{'='*72}")
    print(f"  HFT HYPERPARAMETER GRID SEARCH")
    print(f"{'='*72}")
    print(f"  Binary:        {binary}")
    print(f"  Data:          {data}")
    print(f"  Gamma grid:    {GAMMA_GRID}")
    print(f"  Alpha grid:    {ALPHA_WEIGHT_GRID}")
    print(f"  Toxic grid:    {TOXIC_THRESHOLD_GRID}")
    print(f"  k (static):    {K_STATIC}")
    print(f"  Total runs:    {total}")
    print(f"{'='*72}\n")

    results = []

    for idx, (gamma, alpha_w, toxic) in enumerate(combos, 1):
        print(f"  [{idx:3d}/{total}] γ={gamma:<8.4f} α={alpha_w:<5.2f} "
              f"toxic={toxic:<5.2f} ... ", end="", flush=True)

        res = run_backtest(binary, data, gamma, K_STATIC, alpha_w, toxic, timeout)
        res["gamma"]           = gamma
        res["k"]               = K_STATIC
        res["alpha_weight"]    = alpha_w
        res["toxic_threshold"] = toxic
        results.append(res)

        if np.isnan(res["sharpe"]):
            print("FAILED")
        else:
            print(f"PnL=${res['pnl']:>12.2f}  Sharpe={res['sharpe']:>8.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Visualisation
# ═══════════════════════════════════════════════════════════════════════════

def build_heatmap(results: list, output_path: str):
    """Build and save heatmaps for 3D grid (gamma × alpha × toxic)."""
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as e:
        print(f"\n  WARNING: Cannot generate heatmap — {e}", file=sys.stderr)
        print("  Install with: pip3 install pandas matplotlib seaborn",
              file=sys.stderr)
        save_csv_fallback(results)
        return

    df = pd.DataFrame(results)

    # ── Save raw CSV ─────────────────────────────────────────────────────
    csv_path = output_path.replace(".png", ".csv")
    df.to_csv(csv_path, index=False)
    print(f"\n  Raw results CSV: {csv_path}")

    # ── Panel 1: Sharpe heatmap per toxic_threshold (gamma × alpha) ─────
    toxic_vals = sorted(df["toxic_threshold"].unique())
    n_toxic = len(toxic_vals)
    fig, axes = plt.subplots(1, n_toxic, figsize=(5 * n_toxic, 7), squeeze=False)

    sharpe_min = df["sharpe"].min()
    sharpe_max = df["sharpe"].max()

    for col, toxic in enumerate(toxic_vals):
        sub = df[df["toxic_threshold"] == toxic]
        pivot = sub.pivot_table(
            index="gamma", columns="alpha_weight", values="sharpe", aggfunc="first"
        )
        ax = axes[0][col]
        sns.heatmap(
            pivot, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, linewidths=0.5,
            vmin=sharpe_min, vmax=sharpe_max,
            ax=ax,
            cbar=(col == n_toxic - 1),
            cbar_kws={"label": "Annualised Sharpe"} if col == n_toxic - 1 else {},
        )
        ax.set_title(f"toxic={toxic:.2f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Alpha Weight", fontsize=10)
        ax.set_ylabel("γ (Risk Aversion)" if col == 0 else "", fontsize=10)
        if col > 0:
            ax.set_yticklabels([])

    fig.suptitle(
        "AS + ML Alpha + Anti-Adverse-Selection — Sharpe Surface\n"
        "(Binance VIP/MM: maker -0.2bps rebate, taker 1.5bps fee)",
        fontsize=14, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Sharpe heatmap saved to: {output_path}")

    # ── Panel 2: PnL heatmap per toxic_threshold ────────────────────────
    pnl_path = output_path.replace(".png", "_pnl.png")
    fig2, axes2 = plt.subplots(1, n_toxic, figsize=(5 * n_toxic, 7), squeeze=False)

    pnl_min = df["pnl"].min()
    pnl_max = df["pnl"].max()

    for col, toxic in enumerate(toxic_vals):
        sub = df[df["toxic_threshold"] == toxic]
        pivot = sub.pivot_table(
            index="gamma", columns="alpha_weight", values="pnl", aggfunc="first"
        )
        ax = axes2[0][col]
        sns.heatmap(
            pivot, annot=True, fmt=",.0f",
            cmap="RdYlGn", center=0, linewidths=0.5,
            vmin=pnl_min, vmax=pnl_max,
            ax=ax,
            cbar=(col == n_toxic - 1),
            cbar_kws={"label": "Final PnL ($)"} if col == n_toxic - 1 else {},
        )
        ax.set_title(f"toxic={toxic:.2f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Alpha Weight", fontsize=10)
        ax.set_ylabel("γ (Risk Aversion)" if col == 0 else "", fontsize=10)
        if col > 0:
            ax.set_yticklabels([])

    fig2.suptitle(
        "AS + ML Alpha + Anti-Adverse-Selection — PnL Surface\n"
        "(Binance VIP/MM: maker -0.2bps rebate, taker 1.5bps fee)",
        fontsize=14, fontweight="bold", y=1.04,
    )
    plt.tight_layout()
    plt.savefig(pnl_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PnL heatmap saved to:    {pnl_path}")

    # ── Print best configuration ─────────────────────────────────────────
    valid = df.dropna(subset=["sharpe"])
    if len(valid) > 0:
        best = valid.loc[valid["sharpe"].idxmax()]
        print(f"\n  {'='*55}")
        print(f"  OPTIMAL CONFIGURATION")
        print(f"  {'='*55}")
        print(f"  Gamma:            {best['gamma']:.4f}")
        print(f"  Alpha Weight:     {best['alpha_weight']:.2f}")
        print(f"  Toxic Threshold:  {best['toxic_threshold']:.2f}")
        print(f"  k:                {best['k']:.4f}")
        print(f"  Sharpe:           {best['sharpe']:.4f}")
        print(f"  PnL:              ${best['pnl']:,.2f}")
        print(f"  {'='*55}\n")


def save_csv_fallback(results: list):
    """Fallback if pandas/matplotlib not available: dump CSV manually."""
    csv_path = "sharpe_results.csv"
    with open(csv_path, "w") as f:
        f.write("gamma,k,alpha_weight,toxic_threshold,pnl,sharpe,rc\n")
        for r in results:
            f.write(f"{r['gamma']},{r['k']},{r['alpha_weight']},"
                    f"{r['toxic_threshold']},{r['pnl']},{r['sharpe']},{r['rc']}\n")
    print(f"\n  Results saved to: {csv_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_cli()

    # Resolve binary path relative to script location
    script_dir = Path(__file__).parent
    binary = str(script_dir / args.binary) if not os.path.isabs(args.binary) else args.binary
    data   = str(script_dir / args.data)   if not os.path.isabs(args.data) else args.data

    # Verify binary exists
    if not os.path.isfile(binary):
        print(f"ERROR: Binary not found: {binary}", file=sys.stderr)
        print(f"Build it first:", file=sys.stderr)
        print(f"  cd {script_dir}", file=sys.stderr)
        print(f"  g++ -std=c++20 -O2 -I include -o hft_backtest src/hft_backtest.cpp",
              file=sys.stderr)
        sys.exit(1)

    # Verify data exists
    if not os.path.isfile(data):
        print(f"ERROR: Data file not found: {data}", file=sys.stderr)
        sys.exit(1)

    # Run grid search
    results = run_grid_search(binary, data, args.timeout)

    # Generate heatmap
    output_path = str(script_dir / args.output)
    build_heatmap(results, output_path)


if __name__ == "__main__":
    main()
