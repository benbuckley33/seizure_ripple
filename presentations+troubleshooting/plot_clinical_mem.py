import numpy as np
import matplotlib.pyplot as plt

# Functions (x-axis)
functions = [
    "General cognition",
    "Language",
    "Visual-spatial",
    "Verbal memory",
    "Nonverbal memory",
    "Composite memory",
    "Delayed recall"
]

# Data (percentiles)
early_onset = [5, np.nan, 16, np.nan, 13, np.nan, 13]
late_onset  = [37, np.nan, 39, np.nan, 62, np.nan, 27]
total_ae    = [25, 43, 31.9, 76, 49.9, 65, 23.7]
control     = [55, 54, 62, 80, 71, 69, 65]

# Significance (True where p < 0.05 for Total AE vs Control)
significant = [True, False, True, False, True, False, True]

x = np.arange(len(functions))
width = 0.2

plt.figure()

# Plot bars
bars1 = plt.bar(x - 1.5*width, early_onset, width, label="Early onset (<4y)")
bars2 = plt.bar(x - 0.5*width, late_onset, width, label="Late onset (>4y)")
bars3 = plt.bar(x + 0.5*width, total_ae, width, label="Total AE")
bars4 = plt.bar(x + 1.5*width, control, width, label="Control")

# Add significance stars (Total AE vs Control)
for i, sig in enumerate(significant):
    if sig:
        y1 = total_ae[i]
        y2 = control[i]
        
        # Skip if either value is NaN
        if np.isnan(y1) or np.isnan(y2):
            continue
        
        y_max = max(y1, y2)
        line_height = y_max + 5  # space above bars
        
        # x positions of the two bars
        x1 = x[i] + 0.5*width
        x2 = x[i] + 1.5*width
        
        # Draw line
        plt.plot([x1, x1, x2, x2],
                 [line_height-1, line_height, line_height, line_height-1], color = 'black')
        
        # Add star
        plt.text((x1 + x2)/2, line_height + 1, "*",
                 ha='center', va='bottom', fontsize=14)

# Labels and formatting
plt.xticks(x, functions, rotation=30, ha='right')
plt.ylabel("Percentile")
plt.xlabel("Function")
plt.title("Cognitive Function Percentiles in Absence Epilepsy")
plt.legend(loc = 'upper left')

plt.tight_layout()
plt.show()