def CalculateStandardizationManually(observations):
  # Import the required module.
  import numpy as np

  # Initialize the calculation results dictionary.
  calculationResults = {}

  # Calculate the sample size.
  sampleSize = len(observations)
  # Store the sample size.
  calculationResults["SampleSize"] = sampleSize

  # Calculate the mean manually using iterative summation.
  meanValue = sum(observations) / sampleSize
  # Store the mean value for reference.
  calculationResults["Mean"] = meanValue

  # Calculate the sum of squared deviations for variance computation.
  sumSquaredDeviations = sum((x - meanValue) ** 2 for x in observations)
  # Store the sum of squared deviations for diagnostic purposes.
  calculationResults["SumSquaredDeviations"] = sumSquaredDeviations

  # Calculate the sample variance using Bessel's correction (ddof=1).
  varianceValue = sumSquaredDeviations / (sampleSize - 1)
  # Store the variance value for reference.
  calculationResults["Variance"] = varianceValue

  # Calculate the standard deviation as the square root of variance.
  stdValue = np.sqrt(varianceValue)
  # Store the standard deviation for reference.
  calculationResults["StandardDeviation"] = stdValue

  # Calculate standardized values for each observation.
  standardizedValues = []
  # Iterate through each observation to apply the transformation.
  for observation in observations:
    # Check if standard deviation is non-zero to avoid division by zero.
    if (stdValue != 0):
      # Calculate the standardized value (Z-score).
      standardizedValue = (observation - meanValue) / stdValue
    else:
      # Set standardized value to zero if std is zero (constant data case).
      standardizedValue = 0.0
    # Append the standardized value to the results list.
    standardizedValues.append(standardizedValue)
  # Store the complete list of standardized values.
  calculationResults["StandardizedValues"] = standardizedValues

  # Verify the standardized mean equals zero (within numerical tolerance).
  standardizedMean = np.mean(standardizedValues)
  # Store the standardized mean for verification.
  calculationResults["StandardizedMean"] = standardizedMean

  # Verify the standardized standard deviation
  # equals one (within numerical tolerance).
  standardizedStd = np.std(standardizedValues, ddof=1)
  # Store the standardized standard deviation for verification.
  calculationResults["StandardizedStd"] = standardizedStd

  # Return the comprehensive calculation results dictionary.
  return calculationResults


# Define the example observations
# representing model accuracy across trials.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate standardization manually using the custom function.
results = CalculateStandardizationManually(exampleObservations)

# Print the manual calculation results with formatted output.
print("Manual Standardization Calculation:")
print("- Sample Size:", results["SampleSize"])
print("- Mean: {:.4f}".format(results["Mean"]))
print("- Sum of Squared Deviations: {:.6f}".format(
  results["SumSquaredDeviations"]
))
print("- Variance: {:.6f}".format(results["Variance"]))
print("- Standard Deviation: {:.4f}".format(
  results["StandardDeviation"]
))
print("- Standardized Values:", [
  round(x, 4) for x in results["StandardizedValues"]
])
print("- Standardized Mean: {:.10f}".format(
  results["StandardizedMean"]
))
print("- Standardized Std: {:.10f}".format(
  results["StandardizedStd"]
))

# Verify using scipy for consistency checking.
from scipy import stats

# Calculate Z-scores using scipy with ddof=1 for sample standardization.
scipyStandardized = stats.zscore(exampleObservations, ddof=1)

# Print the scipy verification results.
print("\nScipy Verification:")
print("- Standardized Values:", [
  round(x, 4) for x in scipyStandardized
])
print("- Match:", all(
  abs(
    results["StandardizedValues"][i] - scipyStandardized[i]
  ) < 0.0001
  for i in range(len(exampleObservations))
))
