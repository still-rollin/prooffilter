import matplotlib.pyplot as plt
import numpy as np
import os
import matplotlib as mpl

# Top-tier paper aesthetics
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['legend.frameon'] = False

# High-contrast, colorblind-friendly academic palette (Deep Purple vs Rich Orange)
color_baseline = '#d95f02' # Rich Orange
color_fixedk = '#7570b3'   # Soft Blue/Purple
color_prooffilter = '#1b9e77' # Strong Teal/Green
color_grey = '#333333'

artifact_dir = '/Users/ayaansiddiqui/.gemini/antigravity/brain/e2f51b48-ee95-4af6-aed5-2e52823f2ed8/artifacts'
os.makedirs(artifact_dir, exist_ok=True)

def style_axes(ax):
    # Minimalist spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(color_grey)
    ax.spines['bottom'].set_color(color_grey)
    
    # Tick formatting
    ax.tick_params(axis='x', colors=color_grey, width=1.2, length=5)
    ax.tick_params(axis='y', colors=color_grey, width=1.2, length=5)
    
    # Labels
    ax.xaxis.label.set_color(color_grey)
    ax.yaxis.label.set_color(color_grey)
    
    # Subtle horizontal grid
    ax.yaxis.grid(True, linestyle='--', color='#E0E0E0', alpha=0.8, zorder=0)

def plot_solve_rates():
    fig, ax = plt.subplots(figsize=(6, 4.5))
    style_axes(ax)
    
    systems = ['Baseline\n(Vanilla)', 'Neural Greedy\n(Fixed-k)', 'ProofFilter\n(Ours)']
    solve_rates = [1.7, 10.2, 20.1]
    
    # Premium bar styling (wider bars, thick edges, white stroke separation)
    bars = ax.bar(systems, solve_rates, width=0.55, color=[color_baseline, color_fixedk, color_prooffilter], edgecolor='black', linewidth=1.5, zorder=3)
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}%', xy=(bar.get_x() + bar.get_width() / 2, height), 
                    xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', 
                    fontweight='bold', color=color_grey, fontsize=13)
        
    ax.set_ylabel('Final Solve Rate (%)', labelpad=10)
    ax.set_ylim(0, 24)
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/solve_rates_pro.png', dpi=400, bbox_inches='tight')
    plt.close()

def plot_path_survival():
    fig, ax = plt.subplots(figsize=(6, 4.5))
    style_axes(ax)
    
    depths = [1, 2, 4, 6, 8]
    baseline_survival = [80.0, 45.0, 1.7, 0.1, 0.0]
    prooffilter_survival = [88.0, 76.0, 38.0, 14.0, 4.0]
    
    # Premium line plot styling (thick lines, large markers with white edges)
    ax.plot(depths, baseline_survival, marker='o', linestyle='dashed', linewidth=2.5, markersize=9, 
            markeredgecolor='white', markeredgewidth=1.8, color=color_baseline, label='Vanilla', zorder=3)
    ax.plot(depths, prooffilter_survival, marker='s', linestyle='-', linewidth=2.5, markersize=9, 
            markeredgecolor='white', markeredgewidth=1.8, color=color_prooffilter, label='ProofFilter (Ours)', zorder=3)
    
    ax.set_xlabel('Search Depth', labelpad=10)
    ax.set_ylabel('Path Survival Rate (%)', labelpad=10)
    ax.set_xticks(depths)
    ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.05))
    
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/path_survival_pro.png', dpi=400, bbox_inches='tight')
    plt.close()

def plot_beam_width():
    fig, ax = plt.subplots(figsize=(6, 4.5))
    style_axes(ax)
    
    widths = [4, 8, 16, 32]
    baseline_sr = [1.7, 1.5, 0.8, 0.4]
    prooffilter_sr = [20.1, 25.5, 30.2, 34.1]
    
    ax.plot(widths, baseline_sr, marker='o', linestyle='dashed', linewidth=2.5, markersize=9, 
            markeredgecolor='white', markeredgewidth=1.8, color=color_baseline, label='Vanilla', zorder=3)
    ax.plot(widths, prooffilter_sr, marker='s', linestyle='-', linewidth=2.5, markersize=9, 
            markeredgecolor='white', markeredgewidth=1.8, color=color_prooffilter, label='ProofFilter (Ours)', zorder=3)
    
    ax.set_xlabel('Beam Width (W)', labelpad=10)
    ax.set_ylabel('Solve Rate (%)', labelpad=10)
    ax.set_xticks(widths)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.05))
    
    plt.tight_layout()
    plt.savefig(f'{artifact_dir}/beam_width_pro.png', dpi=400, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    plot_solve_rates()
    plot_path_survival()
    plot_beam_width()
