import numpy as np


def CalculatePercentilesManually(observations, percentiles=[25, 50, 75]):
  # Sort the observations.
  sortedObservations = sorted(observations)
  # Calculate the observation count.
  observationCount = len(sortedObservations)
  # Initialize the results dictionary.
  percentileResults = {}
  # Iterate through each requested percentile.
  for percentile in percentiles:
    # Calculate the exact fractional position.
    position = (percentile / 100.0) * (observationCount - 1)
    # Get the lower index via integer truncation.
    lowerIndex = int(position)
    # Get the upper index.
    upperIndex = lowerIndex + 1
    # Calculate the fractional interpolation weight.
    fraction = position - lowerIndex
    # Check bounds for the upper index.
    if (upperIndex >= observationCount):
      # Use the last value if out of bounds.
      percentileValue = sortedObservations[-1]
    else:
      # Interpolate between the lower and upper values.
      percentileValue = (
        sortedObservations[lowerIndex] +
        fraction * (
          sortedObservations[upperIndex] -
          sortedObservations[lowerIndex]
        )
      )
    # Store the manually calculated result.
    percentileResults["Percentile" + str(percentile)] = percentileValue
  # Calculate the percentiles using numpy for verification.
  numpyPercentiles = np.percentile(observations, percentiles)
  # Store the numpy results in the dictionary.
  for i, p in enumerate(percentiles):
    # Store the numpy verification value.
    percentileResults["NPPercentile" + str(p)] = numpyPercentiles[i]
  # Return the comprehensive results dictionary.
  return percentileResults


# Define the example observations.
exampleObservations = [
  0.79, 0.80, 0.81, 0.82, 0.82,
  0.83, 0.84, 0.85, 0.86, 0.95
]

# Calculate the percentiles manually.
results = CalculatePercentilesManually(
  exampleObservations,
  percentiles=[10, 25, 50, 75, 90]
)
# Print the percentile results.
print("Percentile Calculations:")
for percentile in [10, 25, 50, 75, 90]:
  print(
    f"- {percentile}-th Percentile:",
    round(results["Percentile" + str(percentile)], 4),
    "(Numpy:",
    str(round(results["NPPercentile" + str(percentile)], 4)) + ")"
  )

# Calculate quantiles.
quantiles = np.quantile(exampleObservations, [0.25, 0.5, 0.75])
print("\nQuantiles (0.25, 0.5, 0.75):", quantiles)
