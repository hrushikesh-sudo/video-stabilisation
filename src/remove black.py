import pandas as pd

# ============================================================
# LOAD CSV
# ============================================================

csv_path = r"D:\BTP\sota\video_metrics.csv"   # change path

df = pd.read_csv(csv_path)

# ============================================================
# COMPUTE VIDEO-WISE AVERAGES
# ============================================================

video_avg = (
    df.groupby("Video")[[
        "CroppingRatio",
        "DistortionValue",
        "StabilityScore",
        "AccumulatedOpticalFlow"
    ]]
    .mean()
    .reset_index()
)

# ============================================================
# ROUND TO 4 DECIMAL PLACES
# ============================================================

video_avg = video_avg.round(4)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n=== Video-wise Average Metrics ===\n")
print(video_avg)

# ============================================================
# SAVE TO CSV
# ============================================================

output_path = r"D:\BTP\video_wise_average_metrics_sota.csv"

video_avg.to_csv(output_path, index=False)

print(f"\nSaved averages to:\n{output_path}")