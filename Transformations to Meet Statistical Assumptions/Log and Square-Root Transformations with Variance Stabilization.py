import numpy as np
from scipy import stats


def CalculateLogSqrtTransformationsManually(observations):
  calculationResults = {}  # Initialize the results' dictionary.
  # Check for non-positive values for log transformation.
  hasNonPositive = any(x <= 0 for x in observations)
  # Store the validity flag for log transformation.
  calculationResults["HasNonPositive"] = hasNonPositive
  # Store the boolean status for log transformation validity.
  calculationResults["IsValidForLog"] = not hasNonPositive
  # Calculate the original mean of the observations.
  originalMean = np.mean(observations)
  # Store the original mean in the dictionary.
  calculationResults["OriginalMean"] = originalMean
  # Calculate the original standard deviation with DOF equal to one.
  originalStd = np.std(observations, ddof=1)
  # Store the original standard deviation in the dictionary.
  calculationResults["OriginalStd"] = originalStd
  # Calculate the original CoV.
  if (originalMean != 0):
    # Compute the CoV as standard deviation divided by absolute mean.
    originalCov = originalStd / abs(originalMean)
  else:
    # Assign NaN if the mean is zero to avoid division by zero.
    originalCov = np.nan
  # Store the original CoV in the dictionary.
  calculationResults["OriginalCoV"] = originalCov
  # Apply log transformation to valid observations.
  if (not hasNonPositive):
    # Calculate log-transformed values using a list comprehension.
    logTransformed = [np.log(x) for x in observations]
    # Store the log-transformed values in the dictionary.
    calculationResults["LogTransformed"] = logTransformed
    # Calculate the transformed mean.
    transformedMean = np.mean(logTransformed)
    # Store the transformed mean in the dictionary.
    calculationResults["LogTransformedMean"] = transformedMean
    # Calculate the transformed standard deviation.
    transformedStd = np.std(logTransformed, ddof=1)
    # Store the transformed standard deviation in the dictionary.
    calculationResults["LogTransformedStd"] = transformedStd
    # Calculate the transformed CoV.
    if (transformedMean != 0):
      # Compute the transformed CoV.
      transformedCov = transformedStd / abs(transformedMean)
    else:
      # Assign NaN if the transformed mean is zero.
      transformedCov = np.nan
    # Store the transformed CoV in the dictionary.
    calculationResults["LogTransformedCoV"] = transformedCov
    # Calculate the original skewness.
    originalSkewness = stats.skew(observations)
    # Calculate the transformed skewness.
    transformedSkewness = stats.skew(logTransformed)
    # Store the original skewness in the dictionary.
    calculationResults["OriginalSkewness"] = originalSkewness
    # Store the transformed skewness in the dictionary.
    calculationResults["LogTransformedSkewness"] = transformedSkewness
    # Calculate the absolute skewness reduction.
    skewnessReduction = originalSkewness - transformedSkewness
    # Store the skewness reduction in the dictionary.
    calculationResults["SkewnessReduction"] = skewnessReduction
  else:
    # Set transformed values to None for invalid data.
    calculationResults["LogTransformed"] = None
    # Set transformed mean to None.
    calculationResults["LogTransformedMean"] = None
    # Set transformed standard deviation to None.
    calculationResults["LogTransformedStd"] = None
    # Set transformed CoV to None.
    calculationResults["LogTransformedCoV"] = None
    # Set original skewness to None.
    calculationResults["OriginalSkewness"] = None
    # Set transformed skewness to None.
    calculationResults["LogTransformedSkewness"] = None
    # Set skewness reduction to None.
    calculationResults["SkewnessReduction"] = None
  # Apply square-root transformation to all observations.
  sqrtTransformed = [np.sqrt(x) for x in observations]
  # Store the square-root transformed values in the dictionary.
  calculationResults["SqrtTransformed"] = sqrtTransformed
  # Calculate the transformed mean for square-root.
  sqrtMean = np.mean(sqrtTransformed)
  # Store the square-root transformed mean in the dictionary.
  calculationResults["SqrtTransformedMean"] = sqrtMean
  # Calculate the square-root transformed standard deviation.
  sqrtStd = np.std(sqrtTransformed, ddof=1)
  # Store the square-root transformed standard deviation in the dictionary.
  calculationResults["SqrtTransformedStd"] = sqrtStd
  # Calculate the square-root transformed CoV.
  if (sqrtMean != 0):
    # Compute the square-root CoV.
    sqrtCov = sqrtStd / abs(sqrtMean)
  else:
    # Assign NaN if the square-root mean is zero.
    sqrtCov = np.nan
  # Store the square-root transformed CoV in the dictionary.
  calculationResults["SqrtTransformedCoV"] = sqrtCov
  return calculationResults  # Return the results' dictionary.


# Example of observations representing model accuracy across trials.
positiveObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]

# Calculate transformations manually using the defined function.
results = CalculateLogSqrtTransformationsManually(positiveObservations)

print("Log and Square-Root Transformation Results:")
print("- Valid for Log Transformation:", results["IsValidForLog"])
print("- Original Mean: {:.4f}".format(results["OriginalMean"]))
print("- Original Std: {:.4f}".format(results["OriginalStd"]))
print("- Original CoV: {:.4f}".format(results["OriginalCoV"]))
# Check if the log transformation is valid to print its specific results.
if (results["IsValidForLog"]):
  print("- Log-Tran. Mean: {:.4f}".format(results["LogTransformedMean"]))
  print("- Log-Tran. Std: {:.4f}".format(results["LogTransformedStd"]))
  print("- Log-Tran. CoV: {:.4f}".format(results["LogTransformedCoV"]))
  print("- Original Skewness: {:.4f}".format(results["OriginalSkewness"]))
  print(
    "- Log-Tran. Skewness: {:.4f}".format(results["LogTransformedSkewness"])
  )
  print(
    "- Skewness Reduction: {:.4f}".format(results["SkewnessReduction"])
  )
print("- Sqrt-Tran. Mean: {:.4f}".format(results["SqrtTransformedMean"]))
print("- Sqrt-Tran. Std: {:.4f}".format(results["SqrtTransformedStd"]))
print("- Sqrt-Tran. CoV: {:.4f}".format(results["SqrtTransformedCoV"]))
print(
  "- Log-Transformed Values:",
  [round(x, 4) for x in results["LogTransformed"]]
)
print(
  "- Sqrt-Transformed Values:",
  [round(x, 4) for x in results["SqrtTransformed"]]
)

print("\nNumpy Verification:")
print(
  "- Log-Transformed:",
  [round(x, 4) for x in np.log(positiveObservations)]
)
print(
  "- Sqrt-Transformed:",
  [round(x, 4) for x in np.sqrt(positiveObservations)]
)
