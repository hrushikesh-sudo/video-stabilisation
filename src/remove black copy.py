import re
import pandas as pd

# ============================================================
# INPUT / OUTPUT PATHS
# ============================================================

txt_path = r"D:\BTP\datadd\video_metrics.txt"   # your txt file
output_csv = r"D:\BTP\video_metrics_average.csv"

# ============================================================
# READ FILE
# ============================================================

with open(txt_path, "r", encoding="utf-8") as f:
    text = f.read()

# ============================================================
# EXTRACT DATA
# ============================================================

pattern = re.compile(
    r"Folder\s*:\s*(\d+)\s*"
    r"Video\s*:\s*(.+?)\s*"
    r"Stability Score\s*:\s*([\d\.]+)\s*"
    r"Smoothness Score\s*:\s*([\d\.]+)\s*"
    r"RMS Angular Velocity\s*:\s*([\d\.]+)",
    re.MULTILINE
)

matches = pattern.findall(text)

# ============================================================
# CREATE DATAFRAME
# ============================================================

data = []

for match in matches:
    folder, video, stability, smoothness, rms = match

    data.append({
        "Folder": int(folder),
        "Video": video.strip(),
        "StabilityScore": float(stability),
        "SmoothnessScore": float(smoothness),
        "RMSAngularVelocity": float(rms)
    })

df = pd.DataFrame(data)

# ============================================================
# VIDEO-WISE AVERAGES
# ============================================================

video_avg = (
    df.groupby("Video")[[
        "StabilityScore",
        "SmoothnessScore",
        "RMSAngularVelocity"
    ]]
    .mean()
    .reset_index()
)

# round to 4 decimal places
video_avg = video_avg.round(4)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n=== Video-wise Average Metrics ===\n")
print(video_avg)

# ============================================================
# SAVE CSV
# ============================================================

video_avg.to_csv(output_csv, index=False)

print(f"\nSaved to:\n{output_csv}")