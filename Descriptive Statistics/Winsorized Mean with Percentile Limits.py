import numpy as np
from scipy.stats import trim_mean
from scipy.stats.mstats import winsorize


def CalculateWinsorizedMeanManually(observations, limits=0.1):
  # Sort the observations.
  sortedObservations = sorted(observations)
  # Calculate the observation count.
  observationCount = len(sortedObservations)
  # Calculate the number to Winsorize from each tail.
  winsorCount = int(observationCount * limits)
  # Calculate the lower percentile index.
  lowerIndex = winsorCount
  # Calculate the upper percentile index.
  upperIndex = observationCount - winsorCount - 1
  # Get the lower and upper limits.
  if (lowerIndex < observationCount):
    lowerLimit = sortedObservations[lowerIndex]
  else:
    lowerLimit = sortedObservations[-1]
  if (upperIndex >= 0):
    upperLimit = sortedObservations[upperIndex]
  else:
    upperLimit = sortedObservations[0]
  # Create the Winsorized observations.
  winsorizedObservations = []
  # Iterate through each observation.
  for observation in observations:
    # Check if below lower limit.
    if (observation < lowerLimit):
      # Replace with lower limit.
      winsorizedObservations.append(lowerLimit)
    # Check if above upper limit.
    elif (observation > upperLimit):
      # Replace with upper limit.
      winsorizedObservations.append(upperLimit)
    else:
      # Keep the original value.
      winsorizedObservations.append(observation)
  # Calculate the Winsorized mean.
  winsorizedMeanValue = np.mean(winsorizedObservations)
  # Calculate using scipy.
  scipyWinsorized = winsorize(np.array(observations), limits=limits)
  # Calculate the scipy Winsorized mean.
  scipyWinsorizedMean = np.mean(scipyWinsorized)
  # Return the calculation details.
  return {
    "Limits"                : limits,
    "ObservationCount"      : observationCount,
    "WinsorCount"           : winsorCount,
    "LowerLimit"            : lowerLimit,
    "UpperLimit"            : upperLimit,
    "WinsorizedObservations": winsorizedObservations,
    "WinsorizedMean"        : winsorizedMeanValue,
    "ScipyVerification"     : scipyWinsorizedMean
  }


# Define the example observations with potential outliers.
observationsWithOutliers = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]

# Calculate the Winsorized mean manually.
result = CalculateWinsorizedMeanManually(
  observationsWithOutliers,
  limits=0.1
)
# Print the Winsorized mean results.
print("Winsorization Limits:", result["Limits"])
print("Observation Count:", result["ObservationCount"])
print("Winsor Count Per Tail:", result["WinsorCount"])
print("Lower Limit:", round(result["LowerLimit"], 4))
print("Upper Limit:", round(result["UpperLimit"], 4))
print("Winsorized Observations:", result["WinsorizedObservations"])
print("Winsorized Mean:", round(result["WinsorizedMean"], 4))
print("Scipy Verification:", round(result["ScipyVerification"], 4))

# Compare with regular and trimmed means.
regularMean = np.mean(observationsWithOutliers)
trimmedMean = trim_mean(observationsWithOutliers, 0.1)
print("\nRegular Mean:", round(regularMean, 4))
print("Trimmed Mean:", round(trimmedMean, 4))
print("Winsorized Mean:", round(result["WinsorizedMean"], 4))
