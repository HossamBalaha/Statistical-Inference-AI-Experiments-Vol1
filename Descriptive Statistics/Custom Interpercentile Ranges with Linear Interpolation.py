import numpy as np


def CalculateInterpercentileRangeManually(observations, p1, p2):
  # Sort observations for percentile calculation.
  sortedData = np.sort(observations)
  n = len(sortedData)  # Calculate the number of observations.

  # Define a helper function to compute percentile via linear interpolation.
  def _PercentileLinear(data, p):
    # Compute position using the NumPy-compatible linear interpolation method.
    pos = (p / 100.0) * (len(data) - 1)
    # Determine the lower index for interpolation.
    lowerIdx = int(np.floor(pos))
    # Determine the upper index for interpolation.
    upperIdx = min(lowerIdx + 1, len(data) - 1)
    # Determine the fractional part for interpolation.
    fraction = pos - lowerIdx
    # Interpolate between adjacent values.
    return data[lowerIdx] + fraction * (data[upperIdx] - data[lowerIdx])

  # Compute the first percentile.
  q1 = _PercentileLinear(sortedData, p1)
  # Compute the second percentile.
  q2 = _PercentileLinear(sortedData, p2)
  iprValue = q2 - q1  # Compute the interpercentile range.
  # Return the calculation details.
  return {
    "SortedData"          : sortedData,
    "NumObservations"     : n,
    "Percentile1"         : p1,
    "Percentile2"         : p2,
    "Q_p1"                : q1,
    "Q_p2"                : q2,
    "InterpercentileRange": iprValue
  }


# Define example observations.
exampleObservations = [
  0.79, 0.80, 0.81, 0.82, 0.82,
  0.83, 0.84, 0.85, 0.86, 0.95
]

# Calculate the IQR.
iqr = CalculateInterpercentileRangeManually(exampleObservations, 25, 75)
# Calculate the interdecile range.
idr = CalculateInterpercentileRangeManually(exampleObservations, 10, 90)
# Calculate the central 95% range.
central95 = CalculateInterpercentileRangeManually(
  exampleObservations, 2.5, 97.5
)

# Print the interpercentile range examples.
print("Interpercentile Range Examples:")
# Print the IQR percentiles.
print(
  "- Percentiles for IQR:",
  round(iqr["Q_p1"], 4), "to", round(iqr["Q_p2"], 4)
)
# Print the IQR value.
print("- IQR (25-75):", round(iqr["InterpercentileRange"], 4))
# Print the interdecile percentiles.
print(
  "- Percentiles for Interdecile:",
  round(idr["Q_p1"], 4), "to", round(idr["Q_p2"], 4)
)
# Print the interdecile value.
print("- Interdecile (10-90):", round(idr["InterpercentileRange"], 4))
# Print the central 95% value.
print(
  "- Central 95% (2.5-97.5):", round(central95["InterpercentileRange"], 4)
)

# Compare with standard deviation.
stdValue = np.std(exampleObservations, ddof=1)
# Print the standard deviation.
print("Standard Deviation:", round(stdValue, 4))
# Print the IQR to SD ratio.
print("IQR/SD Ratio:", round(iqr["InterpercentileRange"] / stdValue, 4))
# Print the theoretical normal IQR to SD ratio.
print("Theoretical Normal IQR/SD:", round(1.349, 4))
