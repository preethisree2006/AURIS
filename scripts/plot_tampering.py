
import json
from pathlib import Path

import matplotlib.pyplot as plt


report_path = Path(
    "outputs/tamper_reports/"
    "sample_01_processed_watermarked_tamper_report.json"
)

with open(report_path, encoding="utf-8") as file:
    report = json.load(file)

results = report["results"]

attacks = [
    item["attack"] for item in results
]

probabilities = [
    item["detection_probability"] * 100
    for item in results
]

colors = [
    "seagreen" if item["watermark_detected"]
    else "indianred"
    for item in results
]

plt.figure(figsize=(12, 6))

bars = plt.bar(
    attacks, probabilities, color=colors
)

for bar, probability in zip(bars, probabilities):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        probability + 1,
        f"{probability:.1f}%",
        ha="center",
        fontsize=9
    )

plt.axhline(
    report["baseline_probability"] * 100,
    color="gray",
    linestyle="--",
    label="Original watermark"
)

plt.title("AURIS - Watermark Robustness After Tampering")
plt.xlabel("Audio Modification")
plt.ylabel("Detection Probability (%)")
plt.ylim(0, 110)
plt.xticks(rotation=30)
plt.legend()
plt.tight_layout()

output_path = (
    report_path.parent / "tamper_comparison.png"
)

plt.savefig(output_path, dpi=200)
plt.close()

print("Comparison graph saved:", output_path)
