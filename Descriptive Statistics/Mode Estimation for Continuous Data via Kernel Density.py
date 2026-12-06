import numpy as np


def EstimateModeViaKDEManually(
  observations,
  bandwidth=None,
  gridPoints=1000,
):
  # Convert observations to numpy array.
  data = np.asarray(observations)
  # Select bandwidth using Silverman's rule if not provided.
  if (bandwidth is None):
    stdValue = np.std(data, ddof=1)
    iqrValue = np.percentile(data, 75) - np.percentile(data, 25)
    # Use robust estimate if data may be skewed.
    robustStd = iqrValue / 1.349
    bandwidth = 1.06 * min(stdValue, robustStd) * len(data) ** (-1 / 5)
  # Create evaluation grid spanning data range.
  xMin, xMax = np.min(data), np.max(data)
  evalGrid = np.linspace(xMin, xMax, gridPoints)
  # Evaluate KDE on grid using Gaussian kernel.
  kdeValues = np.zeros_like(evalGrid)
  for observation in data:
    # Gaussian kernel contribution.
    kdeValues += np.exp(-0.5 * ((evalGrid - observation) / bandwidth) ** 2)
  # Normalize KDE.
  kdeValues = kdeValues / (len(data) * bandwidth * np.sqrt(2 * np.pi))
  # Identify mode as grid point with maximum density.
  modeIdx = np.argmax(kdeValues)
  modeEstimate = evalGrid[modeIdx]
  # Return the calculation details.
  return {
    "Bandwidth"   : bandwidth,
    "ModeEstimate": modeEstimate,
    "EvalGrid"    : evalGrid,
    "KDEValues"   : kdeValues,
    "MaxDensity"  : kdeValues[modeIdx]
  }


# Define example continuous observations (e.g., loss values).
lossValues = [
  0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84,
  0.81, 0.85, 0.83, 0.80, 0.82, 0.84, 0.81, 0.85, 0.83, 0.80,
  0.82, 0.84, 0.81, 0.85, 0.83, 0.80, 0.82, 0.84, 0.81, 0.85,
]

# Estimate mode via KDE.
kdeResult = EstimateModeViaKDEManually(lossValues)

# Print results.
print("KDE-Based Mode Estimation:")
print("- Bandwidth (Silverman):", round(kdeResult["Bandwidth"], 4))
print("- Mode Estimate:", round(kdeResult["ModeEstimate"], 4))
print("- Maximum Density:", round(kdeResult["MaxDensity"], 4))

# Compare with arithmetic mean and median.
meanValue = np.mean(lossValues)
medianValue = np.median(lossValues)
print("Arithmetic Mean:", round(meanValue, 4))
print("Median:", round(medianValue, 4))
print("KDE Mode:", round(kdeResult["ModeEstimate"], 4))

import matplotlib.pyplot as plt

# Plot the KDE curve.
plt.plot(kdeResult["EvalGrid"], kdeResult["KDEValues"])
# Indicate the mode estimate on the plot.
plt.axvline(
  kdeResult["ModeEstimate"], color="red", linestyle="--", label="Mode"
)
# Fill area under the curve for better visualization.
plt.fill_between(kdeResult["EvalGrid"], kdeResult["KDEValues"], alpha=0.15)
plt.xlabel("Value", fontsize=14)
plt.ylabel("Density", fontsize=14)
plt.legend()  # Add legend to indicate the mode estimate.
plt.savefig("[DS] KDEModeEstimation.pdf")  # Save the plot as a file.
plt.show()  # Display the plot.
