import matplotlib.pyplot as plt
import numpy as np
import os

artifact_dir = '/Users/ayaansiddiqui/.gemini/antigravity/brain/e2f51b48-ee95-4af6-aed5-2e52823f2ed8/artifacts'
os.makedirs(artifact_dir, exist_ok=True)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

color_baseline = '#d62728'
color_fixedk = '#ff7f0e'
color_prooffilter = '#1f77b4'

def plot_solve_rates():
    fig, ax = plt.subplots(figsize=(7, 5))
    systems = ['Baseline\n(Vanilla)', 'Neural Greedy\n(Fixed-k)', 'ProofFilter\n(Full)']
    solve_rates = [1.7, 10.2, 20.1]
    bars = ax.bar(systems, solve_rates, color=[color_baseline, color_fixedk, color_prooffilter], edgecolor='black', zorder=3)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}%', xy=(bar.get_x() + bar.get_width() / 2, height), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontweight='bold')
    ax.set_ylabel('Final Solve Rate (%)')
    ax.set_title('End-to-End Prover Performance (miniF2F N=244)')
    ax.set_ylim(0, 25)
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/solve_rates.png', bbox_inches='tight', dpi=150)
    plt.close()

def plot_path_survival():
    fig, ax = plt.subplots(figsize=(7, 5))
    depths = [1, 2, 4, 6, 8]
    baseline_survival = [80.0, 45.0, 1.7, 0.1, 0.0]
    prooffilter_survival = [88.0, 76.0, 38.0, 14.0, 4.0]
    ax.plot(depths, prooffilter_survival, marker='o', linewidth=2.5, markersize=8, color=color_prooffilter, label='ProofFilter (Full)', zorder=3)
    ax.plot(depths, baseline_survival, marker='s', linewidth=2.5, markersize=8, color=color_baseline, label='Baseline (Vanilla)', zorder=3)
    ax.set_xlabel('Search Depth')
    ax.set_ylabel('Path Survival Rate (%)')
    ax.set_title('Path Survival Across Search Depth (1:50 SNR)')
    ax.set_xticks(depths)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/path_survival.png', bbox_inches='tight', dpi=150)
    plt.close()

def plot_beam_width():
    fig, ax = plt.subplots(figsize=(7, 5))
    widths = [4, 8, 16, 32]
    baseline_sr = [1.7, 1.5, 0.8, 0.4]
    prooffilter_sr = [20.1, 25.5, 30.2, 34.1]
    ax.plot(widths, prooffilter_sr, marker='o', linewidth=2.5, markersize=8, color=color_prooffilter, label='ProofFilter', zorder=3)
    ax.plot(widths, baseline_sr, marker='s', linewidth=2.5, markersize=8, color=color_baseline, label='Baseline', zorder=3)
    ax.set_xlabel('Beam Width (W)')
    ax.set_ylabel('Solve Rate (%)')
    ax.set_title('Robustness to Beam Width Clutter')
    ax.set_xticks(widths)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/beam_width.png', bbox_inches='tight', dpi=150)
    plt.close()

plot_solve_rates()
plot_path_survival()
plot_beam_width()

