def CalculateHarmonicMeanManually(observations):
  from scipy.stats import hmean
  # Check for non-positive values.
  hasNonPositive = any(x <= 0 for x in observations)
  isValid = not hasNonPositive  # Store the validity flag.
  sumReciprocals = 0.0  # Initialize the sum of reciprocals.
  # Calculate the observation count.
  observationCount = len(observations)
  # Iterate through each observation.
  for observation in observations:
    # Check if observation is valid.
    if (observation != 0):
      sumReciprocals += 1.0 / observation  # Add the reciprocal.
    else:
      isValid = False  # Set validity to false.
  # Calculate the harmonic mean.
  if (isValid and sumReciprocals > 0):
    # Compute the reciprocal of mean of reciprocals.
    harmonicMeanValue = observationCount / sumReciprocals
  else:
    harmonicMeanValue = float("nan")  # Set to NaN for invalid data.
  # Calculate using scipy.
  if (isValid):
    scipyHarmonicMean = hmean(observations)
  else:
    scipyHarmonicMean = float("nan")
  # Return the calculation details.
  return {
    "IsValid"          : isValid,
    "SumReciprocals"   : sumReciprocals,
    "ObservationCount" : observationCount,
    "HarmonicMean"     : harmonicMeanValue,
    "ScipyVerification": scipyHarmonicMean
  }


# Define the example positive observations.
positiveObservations = [0.82, 0.85, 0.81, 0.84, 0.83]

# Calculate the harmonic mean manually.
harMeanResult = CalculateHarmonicMeanManually(positiveObservations)
# Print the harmonic mean results.
print("Valid for Harmonic Mean:", harMeanResult["IsValid"])
print("Sum of Reciprocals:", round(harMeanResult["SumReciprocals"], 4))
print("Observation Count:", harMeanResult["ObservationCount"])
print("Harmonic Mean:", round(harMeanResult["HarmonicMean"], 4))
print("Scipy Verification:", round(harMeanResult["ScipyVerification"], 4))

# Compare with arithmetic and geometric means.
import numpy as np
from scipy.stats import gmean

arithmeticMean = np.mean(positiveObservations)
geometricMean = gmean(positiveObservations)
print("\nArithmetic Mean:", round(arithmeticMean, 4))
print("Geometric Mean:", round(geometricMean, 4))
print("Harmonic Mean:", round(harMeanResult["HarmonicMean"], 4))
print(
  "AM >= GM >= HM:",
  (
    (arithmeticMean >= geometricMean) and
    (geometricMean >= harMeanResult["HarmonicMean"])
  )
)
