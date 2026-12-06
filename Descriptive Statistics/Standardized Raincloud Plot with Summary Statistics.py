import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

# Set seaborn style for the plot.
sns.set(style="whitegrid")


def CreatePublicationRaincloudPlot(
  observations, metricName,
  systemName, outputPath,
  confidence=0.95
):
  # Convert observations to a NumPy array for consistency.
  obs = np.asarray(observations)
  n = obs.size  # Compute sample size.
  meanVal = np.mean(obs)  # Compute arithmetic mean.
  medianVal = np.median(obs)  # Compute sample median.
  # Compute sample standard deviation with Bessel's correction.
  stdVal = np.std(obs, ddof=1)
  q1 = np.percentile(obs, 25)  # Compute first quartile.
  q3 = np.percentile(obs, 75)  # Compute third quartile.
  iqr = q3 - q1  # Compute interquartile range.
  se = stdVal / np.sqrt(n)  # Compute standard error of the mean.
  # Compute t critical value for CI.
  tCrit = stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
  ciLower = meanVal - tCrit * se  # Compute lower bound of CI.
  ciUpper = meanVal + tCrit * se  # Compute upper bound of CI.

  # Create figure and axes with a larger top panel for the raincloud.
  fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6, 8), gridspec_kw={"height_ratios": [3, 1]}
  )

  # Compute a kernel density estimate for the observations.
  kde = stats.gaussian_kde(obs)
  # Build an evaluation grid spanning the data range.
  yMin, yMax = np.min(obs), np.max(obs)
  # Ensure a small margin around endpoints.
  yPad = (yMax - yMin) * 0.05 if (yMax > yMin) else 0.1
  # Create y-grid for KDE evaluation.
  yEval = np.linspace(yMin - yPad, yMax + yPad, 300)
  density = kde(yEval)  # Evaluate the density on the grid.
  # Normalize and scale density to a useful half-violin width.
  density = density / np.max(density)
  # Determine maximum horizontal width for the half-violin.
  maxWidth = 0.4
  # Compute scaled density for plotting.
  densityScaled = density * maxWidth

  # Plot a half-violin (right side) using fill_betweenx.
  ax1.fill_betweenx(
    yEval, 1.0, 1.0 + densityScaled,
    facecolor="#6baed6", alpha=0.6, linewidth=0
  )

  # Overlay a thin KDE line along the violin edge for clarity.
  ax1.plot(1.0 + densityScaled, yEval, color="#2171b5", lw=1.2)

  # Plot a boxplot centered at x=1 for summary visuals.
  boxProps = dict(
    markerfacecolor="white", markeredgecolor="black", markersize=4
  )
  ax1.boxplot(
    obs, positions=[1.0], widths=0.18, patch_artist=True,
    boxprops=dict(facecolor="#bdd7e7", color="#08519c"),
    medianprops=dict(color="#ef3b2c"), flierprops=boxProps
  )

  # Add jittered raw data points with a modest horizontal offset.
  jitter = np.random.normal(0, 0.03, size=n)
  ax1.scatter(
    1.0 + jitter * 0.6, obs, alpha=0.6, s=20,
    color="black", edgecolors="white", zorder=5
  )

  # Add a mean marker and vertical errorbar for the 95% CI.
  lowerErr = meanVal - ciLower
  upperErr = ciUpper - meanVal
  ax1.scatter(
    1.25, meanVal, marker="D", color="#de2d26",
    zorder=7, s=50, label="Mean"
  )
  ax1.errorbar(
    1.25, meanVal, yerr=np.array([[lowerErr], [upperErr]]),
    fmt="none", ecolor="#de2d26", elinewidth=1.6,
    capsize=6, zorder=6
  )

  # Draw a dashed horizontal line for the median.
  ax1.hlines(
    medianVal, 1.0 - 0.25, 1.0 + 0.35, colors="black",
    linestyles="--", linewidth=1, label="Median"
  )

  # Add a rug plot along the left edge of the violin for individual points.
  ax1.plot(
    np.full_like(obs, 1.0 - 0.02), obs, "|", color="#252525", alpha=0.8
  )

  # Configure axis labels and ticks.
  ax1.set_ylabel(metricName, fontsize=13)
  ax1.set_xticks([1.0, 1.25])
  ax1.set_xticklabels([systemName, ""], fontsize=12)
  ax1.set_xlim(0.6, 1.45)
  ax1.grid(axis="y", linestyle=":", alpha=0.45)

  # Add a legend for mean and median markers.
  ax1.legend(loc="upper right", frameon=True, fontsize=11)

  # Prepare a nicely formatted summary text for the lower panel.
  statsText = (
    f"n = {n}\n"
    f"Mean \u00b1 SD: {meanVal:.3f} \u00b1 {stdVal:.3f}\n"
    f"Median [IQR]: {medianVal:.3f} [{q1:.3f}, {q3:.3f}]\n"
    f"95% CI for mean: [{ciLower:.3f}, {ciUpper:.3f}]"
  )

  # Render the statistics text centered in the lower axis with a light box.
  ax2.text(
    0.5, 0.5, statsText, ha="center", va="center", fontsize=11,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7bc", alpha=0.6)
  )
  ax2.axis("off")  # Turn off axes for the stats panel.

  # Add a compact title and tighten layout for publication quality.
  fig.suptitle(
    f"{metricName} Distribution: {systemName}",
    fontsize=15, fontweight="bold", y=0.995
  )
  plt.tight_layout()

  # Save the figure using a high-resolution raster or vector format.
  plt.savefig(outputPath, dpi=720, bbox_inches="tight")
  plt.show()  # Display the figure interactively.
  plt.close(fig)  # Close the figure to release memory.

  # Return computed summary statistics as a dictionary.
  return {
    "n"      : n,
    "mean"   : meanVal,
    "std"    : stdVal,
    "median" : medianVal,
    "q1"     : q1,
    "q3"     : q3,
    "iqr"    : iqr,
    "ciLower": ciLower,
    "ciUpper": ciUpper
  }


# Example usage with accuracy data.
accuracyData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
statsResult = CreatePublicationRaincloudPlot(
  accuracyData,
  metricName="Accuracy",
  systemName="Model A",
  outputPath="[DS] Figure_Accuracy_ModelA.pdf"
)
print("Publication Figure Statistics:")
print(
  "n:", statsResult["n"],
  "\nMean +/- SD:", round(statsResult["mean"], 3),
  "+/-", round(statsResult["std"], 3),
  "\nMedian [IQR]:", round(statsResult["median"], 3),
  "[", round(statsResult["q1"], 3), ",", round(statsResult["q3"], 3), "]",
  "\n95% CI for mean: [", round(statsResult["ciLower"], 3), ",",
  round(statsResult["ciUpper"], 3), "]"
)
