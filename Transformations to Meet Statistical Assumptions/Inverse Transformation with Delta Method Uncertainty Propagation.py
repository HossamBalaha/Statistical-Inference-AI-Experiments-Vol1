import numpy as np


def CalculateInverseLogWithDeltaMethod(
    transformedMean, transformedStd, sampleSize
):
  calculationResults = {}  # Initialize the results' dictionary.
  # Store the transformed statistics.
  calculationResults["TransformedMean"] = transformedMean
  calculationResults["TransformedStd"] = transformedStd
  calculationResults["SampleSize"] = sampleSize
  # Calculate the inverse transformation (exponential for log).
  originalMeanEstimate = np.exp(transformedMean)
  # Store the original mean estimate.
  calculationResults["OriginalMeanEstimate"] = originalMeanEstimate
  # Calculate the derivative of the inverse transformation.
  # For log transform: g^-1(y) = exp(y), derivative = exp(y).
  inverseDerivative = np.exp(transformedMean)
  # Store the inverse derivative.
  calculationResults["InverseDerivative"] = inverseDerivative
  # Convert the transformed standard deviation to a standard error.
  transformedSE = transformedStd / np.sqrt(sampleSize)
  # Calculate the standard error on original scale using delta method.
  originalSEEstimate = abs(inverseDerivative) * transformedSE
  # Store the original standard error estimate.
  calculationResults["OriginalSEEstimate"] = originalSEEstimate
  # Calculate the 95% confidence interval on original scale.
  # Use normal approximation with the critical value for 95% confidence.
  zCritical = 1.96
  # Compute the lower confidence bound.
  lowerBound = originalMeanEstimate - zCritical * originalSEEstimate
  # Compute the upper confidence bound.
  upperBound = originalMeanEstimate + zCritical * originalSEEstimate
  # Store the confidence interval.
  calculationResults["CI95Lower"] = lowerBound
  calculationResults["CI95Upper"] = upperBound
  return calculationResults  # Return the calculation results.


# Define example transformed statistics from log-transformed data.
transformedMean = -0.1863
transformedStd = 0.0085
sampleSize = 10

# Calculate inverse transformation with delta method.
results = CalculateInverseLogWithDeltaMethod(
  transformedMean, transformedStd, sampleSize
)
# Print the inverse transformation results.
print("Inverse Log Transformation with Delta Method:")
print("- Transformed Mean: {:.4f}".format(results["TransformedMean"]))
print("- Transformed Std: {:.4f}".format(results["TransformedStd"]))
print("- Sample Size:", results["SampleSize"])
print(
  "- Original Mean Estimate: {:.4f}"
  .format(results["OriginalMeanEstimate"])
)
print(
  "- Inverse Derivative: {:.4f}"
  .format(results["InverseDerivative"])
)
print(
  "- Original SE Estimate (Delta Method): {:.4f}"
  .format(results["OriginalSEEstimate"])
)
print(
  "- 95% CI on Original Scale: [{:.4f}, {:.4f}]"
  .format(results["CI95Lower"], results["CI95Upper"])
)

# Verify using bootstrap resampling.
# Generate bootstrap samples on transformed scale.
np.random.seed(42)
nBootstrap = 10000
bootstrapMeans = []
# Resample with replacement.
for _ in range(nBootstrap):
  bootstrapSample = np.random.normal(
    transformedMean, transformedStd, sampleSize
  )
  bootstrapMeans.append(np.mean(bootstrapSample))
# Back-transform bootstrap means to original scale.
bootstrapOriginalMeans = [np.exp(m) for m in bootstrapMeans]
# Calculate bootstrap confidence interval.
bootstrapCI = np.percentile(bootstrapOriginalMeans, [2.5, 97.5])
# Print the bootstrap verification.
print("\nBootstrap Verification ({} resamples):".format(nBootstrap))
print(
  "- Bootstrap 95% CI: [{:.4f}, {:.4f}]"
  .format(bootstrapCI[0], bootstrapCI[1])
)
print(
  "- Delta Method CI: [{:.4f}, {:.4f}]"
  .format(results["CI95Lower"], results["CI95Upper"])
)
