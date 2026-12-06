import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def CalculateQQPlotCoordinatesManually(
  data, theoreticalDistribution="normal"
):
  qqResults = {}  # Initialize the Q-Q results dictionary.
  qqResults["SampleSize"] = len(data)  # Store the sample size.
  # Store the theoretical distribution.
  qqResults["TheoreticalDistribution"] = theoreticalDistribution
  sortedData = sorted(data)  # Sort the data in ascending order.
  qqResults["SortedData"] = sortedData  # Store the sorted data.
  theoreticalQuantiles = []  # Calculate the theoretical quantiles.
  sampleQuantiles = sortedData  # Calculate the sample quantiles.
  # Iterate through each observation.
  for i in range(len(sortedData)):
    # Calculate the plotting position.
    plottingPosition = (i + 0.5) / len(sortedData)
    # Calculate the theoretical quantile based on distribution.
    if (theoreticalDistribution == "normal"):
      # Calculate the normal quantile.
      theoreticalQuantile = stats.norm.ppf(plottingPosition)
    elif (theoreticalDistribution == "uniform"):
      # Calculate the uniform quantile.
      theoreticalQuantile = stats.uniform.ppf(plottingPosition)
    else:
      # Default to normal quantile.
      theoreticalQuantile = stats.norm.ppf(plottingPosition)
    # Append the theoretical quantile.
    theoreticalQuantiles.append(theoreticalQuantile)
  # Store the theoretical quantiles.
  qqResults["TheoreticalQuantiles"] = theoreticalQuantiles
  # Store the sample quantiles.
  qqResults["SampleQuantiles"] = sampleQuantiles
  qqPairs = []  # Create the Q-Q pairs.
  # Iterate through each quantile.
  for i in range(len(theoreticalQuantiles)):
    # Create the Q-Q pair.
    pair = (theoreticalQuantiles[i], sampleQuantiles[i])
    qqPairs.append(pair)  # Append the Q-Q pair.
  qqResults["QQPairs"] = qqPairs  # Store the Q-Q pairs.
  return qqResults  # Return the Q-Q results.


# Define the example data.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

# Calculate Q-Q plot coordinates manually.
results = CalculateQQPlotCoordinatesManually(
  exampleData, theoreticalDistribution="normal"
)
# Print the manual Q-Q results.
print("Manual Q-Q Plot Coordinate Calculation:")
print("- Sample Size", results["SampleSize"])
print("- Theoretical Distribution", results["TheoreticalDistribution"])
print("- Sorted Data", [round(x, 4) for x in results["SortedData"]])
print(
  "- Theoretical Quantiles",
  [round(q, 4) for q in results["TheoreticalQuantiles"]]
)
print(
  "- Sample Quantiles",
  [round(q, 4) for q in results["SampleQuantiles"]]
)
print("- Q-Q Pairs:")
# Print each Q-Q pair.
for pair in results["QQPairs"]:
  print(
    f"  Theoretical Quantile: {pair[0]:.4f}, "
    f"Sample Quantile: {pair[1]:.4f}"
  )

# Verify using scipy. Calculate the theoretical quantiles using scipy.
scipyTheoreticalQuantiles = stats.norm.ppf(
  [(i + 0.5) / len(exampleData) for i in range(len(exampleData))]
)
print(f"\nScipy Verification:")
print(
  "- Theoretical Quantiles",
  [round(q, 4) for q in scipyTheoreticalQuantiles]
)

# Create a Q-Q plot from the manual coordinates.
theos = np.array(results["TheoreticalQuantiles"])  # x-axis.
samples = np.array(results["SampleQuantiles"])  # y-axis.
fig, ax = plt.subplots(figsize=(6, 6)) # Prepare the figure.
ax.scatter(theos, samples, color="blue", label="Q-Q points")
# Add a 45-degree reference line (y = x) scaled to the plotted range.
mn = min(theos.min(), samples.min())
mx = max(theos.max(), samples.max())
# Add a least-squares fit line to show trend.
slope, intercept, rValue, pVal, stdErr = stats.linregress(theos, samples)
fitX = np.linspace(mn, mx, 100)
fitY = intercept + slope * fitX
ax.plot(
  fitX, fitY, color="red", linestyle="-", label=f"Fit (r={rValue:.2f})"
)
ax.set_xlabel(
  "Theoretical Quantiles (" + results["TheoreticalDistribution"] + ")",
  fontsize=14,
)
ax.set_ylabel("Sample Quantiles", fontsize=14)  # Set the y-axis label.
ax.set_title("Q-Q Plot", fontsize=16)  # Set the title of the plot.
ax.legend()  # Add a legend to the plot.
ax.grid(True, linestyle=":")  # Add a grid to the plot.
plt.tight_layout()  # Adjust the layout to prevent clipping of labels.
plt.savefig("[UD] Manual Q-Q Plot Coordinate Calculation.pdf")
plt.show()  # Show the plot.
plt.close()
