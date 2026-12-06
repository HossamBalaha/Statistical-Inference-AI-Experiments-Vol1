def CalculateSkewnessManually(observations, useFisher=True):
  import numpy as np
  # Calculate the mean and standard deviation.
  meanValue = np.mean(observations)
  # Use population std (ddof=0) so the second central moment uses
  # denominator n, matching the definition of skewness.
  stdValue = np.std(observations, ddof=0)
  observationCount = len(observations)
  sumCubedDeviations = 0.0 # Initialize the sum of cubed deviations.
  # Iterate through each observation.
  for observation in observations:
    # Calculate the deviation from the mean.
    deviation = observation - meanValue
    # Calculate the cubed deviation and accumulate it.
    cubedDeviation = deviation ** 3
    # Accumulate the cubed deviations for the third moment calculation.
    sumCubedDeviations += cubedDeviation
  # Calculate the third moment.
  thirdMoment = sumCubedDeviations / observationCount
  # Guard against zero standard deviation (undefined skewness).
  if (stdValue == 0):
    # Skewness is undefined when std deviation is zero.
    skewnessValue = float("nan")
  else:
    # Calculate skewness using standardized third moment.
    skewnessValue = thirdMoment / (stdValue ** 3)
    # Apply Fisher small-sample bias correction only when requested.
    if (useFisher and (observationCount > 2)):
      biasCorrection = (
        np.sqrt(observationCount * (observationCount - 1)) /
        (observationCount - 2)
      )
      skewnessValue *= biasCorrection
  # Return the calculation details.
  return {
    "Mean"             : meanValue,
    "StandardDeviation": stdValue,
    "ThirdMoment"      : thirdMoment,
    "Skewness"         : skewnessValue,
    "Definition"       : "Fisher" if (useFisher) else "Pearson"
  }


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate skewness using Fisher definition.
fisherSkewness = CalculateSkewnessManually(
  exampleObservations,
  useFisher=True
)
print("Fisher Skewness:")
print("- Mean:", round(fisherSkewness["Mean"], 4))
print("- Std.:", round(fisherSkewness["StandardDeviation"], 4))
print("- Third Moment: {:.2e}".format(fisherSkewness["ThirdMoment"]))
print("- Skewness:", round(fisherSkewness["Skewness"], 4))

# Calculate skewness using Pearson definition.
pearsonSkewness = CalculateSkewnessManually(
  exampleObservations,
  useFisher=False,
)
print("\nPearson Skewness:")
print("- Skewness:", round(pearsonSkewness["Skewness"], 4))

# Verify using scipy.
from scipy import stats

scipySkewness = stats.skew(exampleObservations, bias=False)
print(f"\nScipy Verification (No Bias): {scipySkewness:.4f}")
scipySkewnessBias = stats.skew(exampleObservations, bias=True)
print(f"Scipy Verification (Bias): {scipySkewnessBias:.4f}")
