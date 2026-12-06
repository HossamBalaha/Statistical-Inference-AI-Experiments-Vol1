import numpy as np
from scipy.stats import trim_mean


def CalculateTrimmedMeanManually(observations, trimProportion=0.1):
  # Sort the observations.
  sortedObservations = sorted(observations)
  # Calculate the observation count.
  observationCount = len(sortedObservations)
  # Calculate the number to trim from each tail.
  trimCount = int(observationCount * trimProportion)
  # Calculate the start index.
  startIndex = trimCount
  # Calculate the end index.
  endIndex = observationCount - trimCount
  # Check if valid trimming.
  if (startIndex < endIndex):
    # Get the trimmed observations.
    trimmedObservations = sortedObservations[startIndex:endIndex]
    # Calculate the trimmed mean.
    trimmedMeanValue = np.mean(trimmedObservations)
    # Set validity flag to true.
    isValid = True
  else:
    # Set trimmed mean to NaN for invalid trimming.
    trimmedMeanValue = float("nan")
    # Set validity flag to false.
    isValid = False
  # Calculate using scipy.
  scipyTrimmedMean = trim_mean(observations, trimProportion)
  # Return the calculation details.
  return {
    "TrimProportion"     : trimProportion,
    "ObservationCount"   : observationCount,
    "TrimCount"          : trimCount,
    "StartIndex"         : startIndex,
    "EndIndex"           : endIndex,
    "TrimmedObservations": trimmedObservations if (isValid) else [],
    "TrimmedMean"        : trimmedMeanValue,
    "ScipyVerification"  : scipyTrimmedMean,
    "IsValid"            : isValid
  }


# Define the example observations with potential outliers.
observationsWithOutliers = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]

# Calculate the trimmed mean manually.
result = CalculateTrimmedMeanManually(
  observationsWithOutliers,
  trimProportion=0.1
)
# Print the trimmed mean results.
print("Trim Proportion:", result["TrimProportion"])
print("Observation Count:", result["ObservationCount"])
print("Trim Count Per Tail:", result["TrimCount"])
print("Start Index:", result["StartIndex"])
print("End Index:", result["EndIndex"])
print("Trimmed Observations:", result["TrimmedObservations"])
print("Trimmed Mean:", round(result["TrimmedMean"], 4))
print("Scipy Verification:", round(result["ScipyVerification"], 4))
print("Valid:", result["IsValid"])

# Compare with regular mean.
regularMean = np.mean(observationsWithOutliers)
print("\nRegular Mean:", round(regularMean, 4))
print("Trimmed Mean:", round(result["TrimmedMean"], 4))
print("Difference:", round(abs(regularMean - result["TrimmedMean"]), 4))
