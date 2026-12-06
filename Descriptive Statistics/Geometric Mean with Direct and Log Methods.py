import numpy as np
from scipy.stats import gmean


def CalculateGeometricMeanManually(observations):
  # Check for non-positive values.
  hasNonPositive = any(x <= 0 for x in observations)
  isValid = not hasNonPositive  # Store the validity flag.
  productValue = 1.0  # Initialize the product.
  # Calculate the observation count.
  observationCount = len(observations)
  # Iterate through each observation.
  for observation in observations:
    productValue *= observation  # Multiply the product.
  # Calculate the geometric mean.
  if (isValid):
    # Compute the nth root.
    geometricMeanValue = productValue ** (1.0 / observationCount)
    # Compute the mean of logs.
    meanOfLogs = np.mean(np.log(observations))
    # Exponentiate to get geometric mean.
    logGeometricMean = np.exp(meanOfLogs)
    scipyGeometricMean = gmean(observations)
  else:
    # Set to NaN for invalid data.
    logGeometricMean = float("nan")
    geometricMeanValue = float("nan")
    scipyGeometricMean = float("nan")
  # Return the calculation details.
  return {
    "IsValid"          : isValid,
    "Product"          : productValue,
    "ObservationCount" : observationCount,
    "GeometricMean"    : geometricMeanValue,
    "LogMethod"        : logGeometricMean,
    "ScipyVerification": scipyGeometricMean
  }


# Define the example positive observations.
positiveObservations = [0.82, 0.85, 0.81, 0.84, 0.83]

# Calculate the geometric mean manually.
geoMeanResult = CalculateGeometricMeanManually(positiveObservations)
# Print the geometric mean results.
print("Valid for Geometric Mean:", geoMeanResult["IsValid"])
print("Product:", round(geoMeanResult["Product"], 6))
print("Observation Count:", geoMeanResult["ObservationCount"])
print("Geometric Mean (Direct):", round(geoMeanResult["GeometricMean"], 4))
print("Geometric Mean (Log Method):", round(geoMeanResult["LogMethod"], 4))
print("Scipy Verification:", round(geoMeanResult["ScipyVerification"], 4))

# Compare with arithmetic mean.
arithmeticMean = np.mean(positiveObservations)
print("\nArithmetic Mean:", round(arithmeticMean, 4))
print("Geometric Mean:", round(geoMeanResult["GeometricMean"], 4))
print(
  "AM-GM Inequality Holds:",
  arithmeticMean >= geoMeanResult["GeometricMean"]
)
