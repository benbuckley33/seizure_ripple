import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
data = {
    # animal: (Day1 %, Day2 %)
    "F059": (8.303249097472925, 31.593497733053187),
    "F060": (8.108858650374897, 18.858533348080964),
    "F061": (18.38378228269925, 50.865320612380735),
    "F062": (18.328242154956957, 39.79189485213582),
    "F063": (27.353512913079705, 59.77302776553548),
    "F064": (22.938072757567344, 25.09942554131684),
    "F065": (13.63510136073313, 26.895876400826896),
    "F066": (13.607331296861982, 31.56074362300043),
    "F067": (12.052207720077757, 45.517468688200395),
    "F068": (3.1657872813107466, 29.56643056449882),
    "F069": (15.134684809775061, 36.47959183673469),
    "F070": (13.662871424604276, 38.538316513252745),
    "F071": (8.636489863926688, 30.83240843507214),
    "F072": (28.214384893085253, 21.921154913936704),
    "F073": (9.580672035545682, 63.299402522682016),
    "F074": (8.358789225215219, 8.265283601853895),
}

vehicle_group = [f"F0{n}" for n in range(59, 67)]  # F059-F066
etx_group = [f"F0{n}" for n in range(67, 75)]      # F067-F074

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6, 5), sharey=True)

groups = [("Vehicle", vehicle_group, axes[0]), ("ETX", etx_group, axes[1])]

for title, animals, ax in groups:
    cmap = plt.get_cmap("tab10" if len(animals) <= 10 else "tab20")
    colors = {animal: cmap(i % cmap.N) for i, animal in enumerate(animals)}

    x = [0, 1]  # Baseline, Test
    for animal in animals:
        day1, day2 = data[animal]
        ax.plot(x, [day1, day2], marker="o", color=colors[animal],
                linewidth=1.5, markersize=6, label=animal)

    ax.set_xticks(x)
    ax.set_xticklabels(["Baseline", "Test"])
    ax.set_title(title, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.3, 1.3)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              frameon=False)

axes[0].set_ylabel("Freezing (%)")
fig.suptitle("Freezing: Baseline vs Test", fontsize=12)
plt.tight_layout()

outpath = "/media/ben3X/behavior.svg"
plt.savefig(outpath, transparent=True)
plt.savefig(outpath.replace(".svg", ".png"), dpi=300, transparent=True)
print(f"Saved to {outpath}")