import matplotlib.pyplot as plt

# ----------------------------------------------------------------
# Edit this dict to add/change animals. Format:
# 'group_name': {'animal_label': (baseline_value, test_value), ...}
# ----------------------------------------------------------------

data = {
    'Gria + ETX': {
        'F033': (17.33, 41.50),
        'F034': (10.64, 17.44),
        'F035': (5.33, 14.41),
        'F036': (9.69, 11.23),
        'F037': (25.19, 23.60),
        'F038': (13.22, 8.48),
    },
    'Gria + Vehicle': {
        'F039': (41.18, 18.14),
        'F040': (33.16, 28.38),
        'F041': (17.41, 39.85),
        'F042': (17.86, 30.89),
        'F043': (25.99, 42.75),
        'F044': (20.58, 42.09),
        'F045': (24.16, 14.41),
        'F046': (13.58, 45.03),
    },
    'B6 + Vehicle': {
        'F047': (11.89, 55.14),
        'F048': (5.08, 83.28),
        'F049': (23.85, 75.52),
        'F050': (19.74, 89.29),
        'F051': (10.89, 73.52),
        'F052': (4.30, 59.56),
        'F053': (15.25, 81.14),
    },
}

# ----------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------
group_names = list(data.keys())
group_spacing = 2.5  # distance between group centers
pair_offset = 0.4    # distance between baseline/test within a group

fig, ax = plt.subplots(figsize=(9, 6))

xtick_positions = []
xtick_labels = []

for i, group in enumerate(group_names):
    center = i * group_spacing
    x_baseline = center - pair_offset / 2
    x_test = center + pair_offset / 2

    for animal, (baseline, test) in data[group].items():
        ax.plot([x_baseline, x_test], [baseline, test], marker='o',
                 linewidth=1.5, markersize=8, label=animal)
        ax.annotate(animal, xy=(x_test, test), xytext=(5, 0),
                    textcoords='offset points', va='center', fontsize=9)

    xtick_positions.extend([x_baseline, x_test])
    xtick_labels.extend(['Baseline', 'Test'])

ax.set_xticks(xtick_positions)
ax.set_xticklabels(xtick_labels)

# group labels underneath the Baseline/Test ticks
for i, group in enumerate(group_names):
    center = i * group_spacing
    ax.text(center, -12, group, ha='center', va='top', fontsize=10, fontweight='bold')

ax.set_xlim(-group_spacing * 0.4, (len(group_names) - 1) * group_spacing + group_spacing * 0.4)
ax.set_ylabel('% Freezing')
ax.set_ylim(0, 100)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.subplots_adjust(bottom=0.2)
plt.tight_layout()
plt.show()