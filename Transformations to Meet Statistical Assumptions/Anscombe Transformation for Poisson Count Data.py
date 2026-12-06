import numpy as np


def CalculateAnscombeTransformationManually(counts):
  calculationResults = {}  # Initialize the results' dictionary.
  # Check for negative values.
  hasNegative = any(x < 0 for x in counts)
  # Store the validity flag.
  calculationResults["HasNegative"] = hasNegative
  calculationResults["IsValidForAnscombe"] = not hasNegative
  # Calculate original statistics.
  originalMean = np.mean(counts)
  originalVar = np.var(counts, ddof=1)
  # Store original statistics.
  calculationResults["OriginalMean"] = originalMean
  calculationResults["OriginalVar"] = originalVar
  # Apply Anscombe transformation.
  if (not hasNegative):
    transformedValues = [2 * np.sqrt(x + 3 / 8) for x in counts]
    # Store transformed values.
    calculationResults["TransformedValues"] = transformedValues
    # Calculate transformed statistics.
    transformedMean = np.mean(transformedValues)
    transformedVar = np.var(transformedValues, ddof=1)
    # Store transformed statistics.
    calculationResults["TransformedMean"] = transformedMean
    calculationResults["TransformedVar"] = transformedVar
    # Calculate variance ratio (approximately 1/mean for Poisson data).
    if (originalVar > 0):
      varianceRatio = transformedVar / originalVar
    else:
      varianceRatio = np.nan
    # Store variance ratio.
    calculationResults["VarianceRatio"] = varianceRatio
    # Compare with simple square-root transformation.
    sqrtTransformed = [np.sqrt(x) for x in counts]
    sqrtVar = np.var(sqrtTransformed, ddof=1)
    # Store comparison.
    calculationResults["SqrtTransformedVar"] = sqrtVar
    calculationResults["AnscombeVsSqrtVarianceRatio"] = (
      transformedVar / sqrtVar if sqrtVar > 0 else np.nan
    )
  else:
    # Set transformed values to None for invalid data.
    calculationResults["TransformedValues"] = None
    calculationResults["TransformedMean"] = None
    calculationResults["TransformedVar"] = None
    calculationResults["VarianceRatio"] = None
    calculationResults["SqrtTransformedVar"] = None
    calculationResults["AnscombeVsSqrtVarianceRatio"] = None
  return calculationResults  # Return the calculation results.


# Example count observations (e.g., error counts, event frequencies).
observations = [3, 7, 2, 12, 5, 8, 4, 10, 6, 9]

# Calculate Anscombe transformation manually.
results = CalculateAnscombeTransformationManually(observations)
# Print the transformation results.
print("Anscombe Transformation Results:")
print("- Valid for Anscombe:", results["IsValidForAnscombe"])
print("- Original Mean: {:.4f}".format(results["OriginalMean"]))
print("- Original Variance: {:.4f}".format(results["OriginalVar"]))
print("- Transformed Mean: {:.4f}".format(results["TransformedMean"]))
print("- Transformed Variance: {:.4f}".format(results["TransformedVar"]))
if (results["VarianceRatio"] is not None):
  print(
    "- Variance Ratio (Transformed/Original): {:.4f}"
    .format(results["VarianceRatio"])
  )
print(
  "- Anscombe vs. Sqrt Variance Ratio: {:.4f}"
  .format(
    results["AnscombeVsSqrtVarianceRatio"])
)
print("- Transformed Values:", [
  round(x, 4) for x in results["TransformedValues"]
])

# Verify using numpy.
print("\nNumpy Verification:")
print("- Anscombe Values:", [
  round(2 * np.sqrt(x + 3 / 8), 4) for x in observations
])
