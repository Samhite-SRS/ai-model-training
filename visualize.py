from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

folder = Path(__file__).parent
data = pd.read_csv(folder / "Iris.csv")

# Reproduce the split in train.py so the test flowers stay out of the plot.
train, _ = train_test_split(
    data, test_size=0.2, random_state=42, stratify=data["Species"]
)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
styles = [("#087f73", "o"), ("#3265bb", "^"), ("#cf5919", "s")]
for ax, part, length, width in [
    (axes[0], "Sepal", 6.0, 2.8),
    (axes[1], "Petal", 4.9, 1.7),
]:
    for (species, rows), (color, marker) in zip(train.groupby("Species"), styles):
        ax.scatter(rows[part + "LengthCm"], rows[part + "WidthCm"],
                   label=species, color=color, marker=marker, alpha=0.75, s=45)
    ax.scatter(length, width, label="Your example", marker="*", s=300,
               color="#ffdb40", edgecolor="black", zorder=3)
    ax.set(xlabel=f"{part} length (cm)", ylabel=f"{part} width (cm)")
    ax.set_axisbelow(True)
    ax.grid(color="#e6eaf0")

fig.suptitle("Iris measurements across 120 training flowers", fontsize=16)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
fig.tight_layout(rect=(0, 0.08, 1, 0.98))
fig.savefig(folder / "iris.png", dpi=160)
print("Saved iris.png")
