import numpy as np


def CalculateRangeStatisticsManually(observations):
  minValue = min(observations)  # Find the minimum value.
  maxValue = max(observations)  # Find the maximum value.
  rangeValue = maxValue - minValue  # Calculate the range.
  minIndex = observations.index(minValue)  # Find the index of minimum.
  maxIndex = observations.index(maxValue)  # Find the index of maximum.
  numpyMin = np.min(observations)  # Calculate using numpy.
  numpyMax = np.max(observations)  # Calculate the numpy max.
  numpyRange = numpyMax - numpyMin  # Calculate the numpy range.
  # Return the calculation details.
  return {
    "Minimum"   : minValue,
    "Maximum"   : maxValue,
    "Range"     : rangeValue,
    "MinIndex"  : minIndex,
    "MaxIndex"  : maxIndex,
    "NumpyMin"  : numpyMin,
    "NumpyMax"  : numpyMax,
    "NumpyRange": numpyRange
  }


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate the range statistics manually.
results = CalculateRangeStatisticsManually(exampleObservations)
# Print the range statistics results.
print(
  "Minimum:", round(results["Minimum"], 4),
  "(Index:", str(results["MinIndex"]) + ")"
)
print(
  "Maximum:", round(results["Maximum"], 4),
  "(Index:", str(results["MaxIndex"]) + ")"
)
print("Range:", round(results["Range"], 4))
print("\nNumpy Verification:")
print("- Min:", round(results["NumpyMin"], 4))
print("- Max:", round(results["NumpyMax"], 4))
print("- Range:", round(results["NumpyRange"], 4))

# Compare with IQR.
q1Value = np.percentile(exampleObservations, 25)
q3Value = np.percentile(exampleObservations, 75)
iqrValue = q3Value - q1Value
print("\nIQR (Robust Range):", round(iqrValue, 4))
print("Range / IQR Ratio:", round(results["Range"] / iqrValue, 2))
