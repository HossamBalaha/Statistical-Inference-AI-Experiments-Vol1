import numpy as np


def CalculateVarianceManually(observations, isSample=True):
  meanValue = np.mean(observations)  # Calculate the mean.
  sumSquaredDeviations = 0.0  # Initialize the sum of squared deviations.
  observationCount = len(observations)  # Calculate the observation count.
  # Iterate through each observation.
  for observation in observations:
    # Calculate the deviation from mean.
    deviation = observation - meanValue
    squaredDeviation = deviation ** 2  # Square the deviation.
    sumSquaredDeviations += squaredDeviation  # Add to the sum.
  # Determine the degrees of freedom.
  if (isSample):
    # Use (n-1) for sample variance (Bessel's correction).
    degreesOfFreedom = observationCount - 1
  else:
    # Use n for population variance.
    degreesOfFreedom = observationCount
  # Calculate the variance.
  varianceValue = sumSquaredDeviations / degreesOfFreedom
  stdValue = np.sqrt(varianceValue)  # Calculate the standard deviation.
  # Return the calculation details.
  return {
    "Mean"                : meanValue,
    "SumSquaredDeviations": sumSquaredDeviations,
    "DegreesOfFreedom"    : degreesOfFreedom,
    "Variance"            : varianceValue,
    "StandardDeviation"   : stdValue,
    "IsSample"            : isSample
  }


# Define the example observations.
exampleObservations = [0.82, 0.85, 0.81, 0.84, 0.83]

# Calculate sample variance.
sampleResult = CalculateVarianceManually(
  exampleObservations,  # The list of observations to analyze.
  isSample=True,  # Indicates sample variance calculation (ddof=1).
)
# Print the sample variance results.
print("Sample Variance (ddof=1):")
print("- Mean:", round(sampleResult["Mean"], 4))
print(
  "- Sum of Squared Deviations:",
  round(sampleResult["SumSquaredDeviations"], 6)
)
print("- Degrees of Freedom:", sampleResult["DegreesOfFreedom"])
print("- Variance:", round(sampleResult["Variance"], 6))
print("- Standard Deviation:", round(sampleResult["StandardDeviation"], 4))

# Calculate population variance.
popResult = CalculateVarianceManually(exampleObservations, isSample=False)
# Print the population variance results.
print("\nPopulation Variance (ddof=0):")
print("- Degrees of Freedom:", popResult["DegreesOfFreedom"])
print("- Variance:", round(popResult["Variance"], 6))
print("- Standard Deviation:", round(popResult["StandardDeviation"], 4))

print(
  "\nNumpy Sample Std:",
  round(np.std(exampleObservations, ddof=1), 4)
)
print(
  "Numpy Population Std:",
  round(np.std(exampleObservations, ddof=0), 4)
)
