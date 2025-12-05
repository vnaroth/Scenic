"""Plot benchmark comparison: Genesis vs Scenic-Genesis throughput."""

import matplotlib.pyplot as plt
import numpy as np

# Data from benchmarks
num_envs = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

# Genesis (optimized - no profiling, no cameras)
genesis_sps = [106, 217, 428, 874, 1622, 3304, 6611, 12784, 26167, 51631, 101779]

# Scenic-Genesis
scenic_sps = [101, 204, 401, 759, 1561, 3047, 5731, 10153, 15181, 24645, 30642]

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Plot both lines
ax.plot(num_envs, genesis_sps, 'o-', color='#2ecc71', linewidth=2, markersize=8, label='Pure Genesis')
ax.plot(num_envs, scenic_sps, 's-', color='#3498db', linewidth=2, markersize=8, label='Scenic-Genesis')

# Fill the area between to show overhead
ax.fill_between(num_envs, scenic_sps, genesis_sps, alpha=0.2, color='#e74c3c', label='Scenic Overhead')

# Log scale for both axes
ax.set_xscale('log', base=2)
ax.set_yscale('log')

# Labels and title
ax.set_xlabel('Number of Environments', fontsize=12)
ax.set_ylabel('Samples per Second', fontsize=12)
ax.set_title('Throughput Comparison: Pure Genesis vs Scenic-Genesis', fontsize=14, fontweight='bold')

# Grid
ax.grid(True, alpha=0.3, which='both')

# Legend
ax.legend(loc='upper left', fontsize=11)

# Set x-axis ticks to show actual env counts
ax.set_xticks(num_envs)
ax.set_xticklabels([str(n) for n in num_envs])

# Add overhead annotations at key points
overhead_points = [(2048, genesis_sps[-1], scenic_sps[-1], '70%'),
                   (512, genesis_sps[8], scenic_sps[8], '42%'),
                   (128, genesis_sps[6], scenic_sps[6], '13%')]

for x, g, s, pct in overhead_points:
    mid_y = (g + s) / 2
    ax.annotate(f'{pct}', xy=(x, mid_y), fontsize=9, color='#c0392b', fontweight='bold',
                ha='left', va='center', xytext=(5, 0), textcoords='offset points')

plt.tight_layout()
plt.savefig('benchmark_throughput_comparison.png', dpi=150, bbox_inches='tight')
plt.savefig('benchmark_throughput_comparison.pdf', bbox_inches='tight')
print("Saved: benchmark_throughput_comparison.png and .pdf")
plt.show()

