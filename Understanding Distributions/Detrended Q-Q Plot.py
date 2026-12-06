import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def ConstructDetrendedQQPlot(observations):
  sortedData = np.sort(observations)  # Sort observations.
  n = len(sortedData)  # Get the number of observations.
  # Compute plotting positions.
  plottingPos = (np.arange(1, n + 1) - 0.5) / n
  # Compute theoretical quantiles.
  meanVal = np.mean(sortedData)
  stdVal = np.std(sortedData, ddof=1)
  theoreticalQuantiles = stats.norm.ppf(
    plottingPos, loc=meanVal, scale=stdVal
  )
  # Compute residuals (detrended values).
  residuals = sortedData - theoreticalQuantiles
  # Create detrended Q-Q plot.
  fig, ax = plt.subplots(figsize=(8, 6))
  ax.axhline(
    y=0, color="r", linestyle="--", linewidth=2, label="Zero Line"
  )
  ax.scatter(theoreticalQuantiles, residuals, alpha=0.6)
  ax.set_xlabel("Theoretical Quantiles", fontsize=14)
  ax.set_ylabel("Residuals (Observed - Theoretical)", fontsize=14)
  ax.set_title("Detrended Q-Q Plot", fontsize=16)
  ax.legend()  # Add a legend to the plot.
  ax.grid(True, alpha=0.3)  # Add a grid to the plot.
  plt.tight_layout()  # Adjust the layout.
  plt.savefig("[UD] Detrended QQ Plot Example.pdf")
  plt.show()  # Display the figure.
  plt.close()  # Close the figure.

  return {
    "TheoreticalQuantiles": theoreticalQuantiles,
    "Residuals"           : residuals
  }


# Example usage.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]
detrendedResult = ConstructDetrendedQQPlot(exampleData)
