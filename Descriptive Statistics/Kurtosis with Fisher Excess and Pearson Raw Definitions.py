def CalculateKurtosisManually(observations, useFisher=True):
  import numpy as np
  # Calculate the mean and standard deviation.
  meanValue = np.mean(observations)
  # Use population std (ddof=0) so the second central moment uses
  # denominator n, matching the definition of kurtosis.
  stdValue = np.std(observations, ddof=0)
  observationCount = len(observations)
  sumFourthDeviations = 0.0  # Initialize the sum of fourth-power deviations.
  # Iterate through each observation.
  for observation in observations:
    # Calculate the deviation from the mean.
    deviation = observation - meanValue
    # Calculate the fourth-power deviation and accumulate it.
    fourthDeviation = deviation ** 4
    # Accumulate the 4th-power deviations for the 4th moment calculation.
    sumFourthDeviations += fourthDeviation
  # Calculate the fourth moment.
  fourthMoment = sumFourthDeviations / observationCount
  # Calculate raw kurtosis.
  kurtosisValue = fourthMoment / (stdValue ** 4)
  # Apply Fisher's excess kurtosis if requested.
  if (useFisher):
    kurtosisValue -= 3.0  # Subtract 3 to get excess kurtosis.
    definitionType = "Fisher (Excess)"
  else:
    definitionType = "Pearson (Raw)"
  # Return the calculation details.
  return {
    "Mean"             : meanValue,
    "StandardDeviation": stdValue,
    "FourthMoment"     : fourthMoment,
    "Kurtosis"         : kurtosisValue,
    "Definition"       : definitionType
  }


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate kurtosis using Fisher definition.
fisherKurtosis = CalculateKurtosisManually(
  exampleObservations,
  useFisher=True
)
print("Fisher Kurtosis (Excess):")
print("- Mean", round(fisherKurtosis["Mean"], 4))
print("- Std.", round(fisherKurtosis["StandardDeviation"], 4))
print("- Fourth Moment: {:.2e}".format(fisherKurtosis["FourthMoment"]))
print("- Kurtosis", round(fisherKurtosis["Kurtosis"], 4))
print("- Definition", fisherKurtosis["Definition"])

# Calculate kurtosis using Pearson definition.
pearsonKurtosis = CalculateKurtosisManually(
  exampleObservations,
  useFisher=False
)
print("\nPearson Kurtosis (Raw):")
print("- Kurtosis", round(pearsonKurtosis["Kurtosis"], 4))
print("- Definition", pearsonKurtosis["Definition"])

# Verify using scipy.
from scipy import stats

# This will give us the excess kurtosis by subtracting 3 from the raw kurtosis.
scipyFisher = stats.kurtosis(
  exampleObservations,
  fisher=True,
)
# This will give us the raw kurtosis without subtracting 3.
scipyPearson = stats.kurtosis(
  exampleObservations,
  fisher=False,
)
print("\nScipy Kurtosis:")
print("- Fisher (Excess):", round(scipyFisher, 4))
print("- Pearson (Raw):", round(scipyPearson, 4))
