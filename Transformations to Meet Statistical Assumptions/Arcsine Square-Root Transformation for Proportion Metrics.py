import numpy as np
from scipy import stats


def CalculateArcsineSqrtTransformationManually(proportions):
  calculationResults = {}  # Initialize the results' dictionary.
  # Check for values outside [0, 1].
  hasOutOfBounds = any(x < 0 or x > 1 for x in proportions)
  # Store the validity flag.
  calculationResults["HasOutOfBounds"] = hasOutOfBounds
  calculationResults["IsValidForArcsine"] = not hasOutOfBounds
  # Calculate the original statistics.
  originalMean = np.mean(proportions)
  originalVar = np.var(proportions, ddof=1)
  # Store the original mean and variance.
  calculationResults["OriginalMean"] = originalMean
  calculationResults["OriginalVar"] = originalVar
  # Apply arcsine square-root transformation.
  if (not hasOutOfBounds):
    transformedValues = [np.arcsin(np.sqrt(x)) for x in proportions]
    # Store the transformed values.
    calculationResults["TransformedValues"] = transformedValues
    # Calculate transformed statistics.
    transformedMean = np.mean(transformedValues)
    transformedVar = np.var(transformedValues, ddof=1)
    # Store transformed statistics.
    calculationResults["TransformedMean"] = transformedMean
    calculationResults["TransformedVar"] = transformedVar
    # Obtain variance ratio (describes the scale change, not stabilization).
    if (originalVar > 0):
      varianceRatio = transformedVar / originalVar
    else:
      varianceRatio = np.nan
    # Store variance ratio.
    calculationResults["VarianceRatio"] = varianceRatio
    # Calculate skewness reduction.
    originalSkewness = stats.skew(proportions)
    transformedSkewness = stats.skew(transformedValues)
    # Store skewness values.
    calculationResults["OriginalSkewness"] = originalSkewness
    calculationResults["TransformedSkewness"] = transformedSkewness
  else:
    # Set transformed values to None for invalid data.
    calculationResults["TransformedValues"] = None
    calculationResults["TransformedMean"] = None
    calculationResults["TransformedVar"] = None
    calculationResults["VarianceRatio"] = None
    calculationResults["OriginalSkewness"] = None
    calculationResults["TransformedSkewness"] = None
  return calculationResults  # Return the calculation results.


# Define example proportion observations (e.g., accuracy, precision).
observations = [
  0.72, 0.78, 0.65, 0.81, 0.74, 0.69, 0.76, 0.70
]

# Calculate arcsine square-root transformation manually.
results = CalculateArcsineSqrtTransformationManually(observations)
# Print the transformation results.
print("Arcsine Square-Root Transformation Results:")
print("- Valid for Arcsine:", results["IsValidForArcsine"])
print("- Original Mean: {:.4f}".format(results["OriginalMean"]))
print("- Original Variance: {:.6f}".format(results["OriginalVar"]))
print("- Transformed Mean: {:.4f}".format(results["TransformedMean"]))
print("- Transformed Variance: {:.6f}".format(results["TransformedVar"]))
if (results["VarianceRatio"] is not None):
  print(
    "- Variance Ratio (Transformed/Original): {:.4f}"
    .format(results["VarianceRatio"])
  )
print("- Original Skewness: {:.4f}".format(results["OriginalSkewness"]))
print(
  "- Transformed Skewness: {:.4f}".format(results["TransformedSkewness"])
)
print("- Transformed Values:", [
  round(x, 4) for x in results["TransformedValues"]
])

# Verify using numpy.
print("\nNumpy Verification:")
print("- Transformed Values:", [
  round(np.arcsin(np.sqrt(x)), 4) for x in observations
])
