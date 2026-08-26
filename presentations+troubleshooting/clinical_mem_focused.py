import numpy as np
import matplotlib.pyplot as plt

functions = ["Nonverbal memory", "Delayed recall"]
early_onset = [13, 13]
late_onset  = [62, 27]
total_ae    = [49.9, 23.7]
control     = [71, 65]
significant = [True, True]

x = np.arange(len(functions))
width = 0.2

colors = ["#1dc8a0", "#12a882", "#0d7a5f", "#d4622a"]

plt.figure()
bars1 = plt.bar(x - 1.5*width, early_onset, width, label="Early onset (<4y)", color= colors[0])
bars2 = plt.bar(x - 0.5*width, late_onset,  width, label="Late onset (>4y)", color = colors[1])
bars3 = plt.bar(x + 0.5*width, total_ae,    width, label="Total AE", color = colors[2])
bars4 = plt.bar(x + 1.5*width, control,     width, label="Control", color = colors[3])

for i, sig in enumerate(significant):
    if sig:
        y_max = max(total_ae[i], control[i])
        line_height = y_max + 5
        x1 = x[i] + 0.5*width
        x2 = x[i] + 1.5*width
        plt.plot([x1, x1, x2, x2],
                 [line_height-1, line_height, line_height, line_height-1], color='black')
        plt.text((x1 + x2)/2, line_height + 1, "*",
                 ha='center', va='bottom', fontsize=14)

plt.xticks(x, functions, rotation=15, ha='right')
plt.ylabel("Percentile")
plt.xlabel("Function")
plt.title("Nonverbal Memory & Delayed Recall in Absence Epilepsy")
plt.ylim(0, 90)
plt.tight_layout()
plt.show()