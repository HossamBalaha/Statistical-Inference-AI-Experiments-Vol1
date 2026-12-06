import numpy as np


def CalculateMeanAbsoluteDeviationManually(observations, useMedian=False):
  # Convert observations to numpy array.
  data = np.asarray(observations)
  # Choose reference central value.
  if (useMedian):
    centralValue = np.median(data)
    referenceLabel = "Median"
  else:
    centralValue = np.mean(data)
    referenceLabel = "Mean"
  # Compute absolute deviations.
  absoluteDeviations = np.abs(data - centralValue)
  # Compute mean absolute deviation.
  madValue = np.mean(absoluteDeviations)
  # Return the calculation details.
  return {
    "Reference"         : referenceLabel,
    "CentralValue"      : centralValue,
    "AbsoluteDeviations": absoluteDeviations.tolist(),
    "MAD"               : madValue
  }


# Define example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate MAD about mean.
madMeanResult = CalculateMeanAbsoluteDeviationManually(
  exampleObservations, useMedian=False
)

# Calculate MAD about median.
madMedianResult = CalculateMeanAbsoluteDeviationManually(
  exampleObservations, useMedian=True
)

# Print results.
print("MAD about Mean:")
print("- Central Value:", round(madMeanResult["CentralValue"], 4))
print("- MAD:", round(madMeanResult["MAD"], 4))

print("MAD about Median: ")
print("- Central Value:", round(madMedianResult["CentralValue"], 4))
print("- MAD:", round(madMedianResult["MAD"], 4))

# Compare with standard deviation.
stdValue = np.std(exampleObservations, ddof=1)
print("Standard Deviation (ddof=1):", round(stdValue, 4))
print("MAD/SD Ratio:", round(madMeanResult["MAD"] / stdValue, 4))
print("Theoretical Normal Ratio:", round(np.sqrt(2.0 / np.pi), 4))
