import numpy as np


def CalculateFreemanTukeyTransformationManually(successes, trials):
  calculationResults = {}  # Initialize the results' dictionary.
  # Validate inputs.
  isValid = all(
    0 <= s <= t and t > 0
    for s, t in zip(successes, trials)
  )
  # Store the validity flag.
  calculationResults["IsValid"] = isValid
  calculationResults["Successes"] = successes
  calculationResults["Trials"] = trials
  if (isValid):
    # Calculate proportions.
    proportions = [s / t for s, t in zip(successes, trials)]
    calculationResults["Proportions"] = proportions
    transformedValues = []  # Apply Freeman-Tukey transformation.
    for s, t in zip(successes, trials):
      term1 = np.arcsin(np.sqrt(s / (t + 1)))
      term2 = np.arcsin(np.sqrt((s + 1) / (t + 1)))
      transformedValues.append(term1 + term2)
    # Store transformed values.
    calculationResults["TransformedValues"] = transformedValues
    # Calculate transformed statistics.
    transformedMean = np.mean(transformedValues)
    transformedVar = np.var(transformedValues, ddof=1)
    # Store transformed statistics.
    calculationResults["TransformedMean"] = transformedMean
    calculationResults["TransformedVar"] = transformedVar
    # Compare with simple arcsine transformation.
    arcsineValues = [np.arcsin(np.sqrt(p)) for p in proportions]
    arcsineVar = np.var(arcsineValues, ddof=1)
    # Store comparison.
    calculationResults["ArcsineVar"] = arcsineVar
    calculationResults["FTvsArcsineVarianceRatio"] = (
      transformedVar / arcsineVar if arcsineVar > 0 else np.nan
    )
  else:
    # Set transformed values to None for invalid data.
    calculationResults["TransformedValues"] = None
    calculationResults["TransformedMean"] = None
    calculationResults["TransformedVar"] = None
    calculationResults["ArcsineVar"] = None
    calculationResults["FTvsArcsineVarianceRatio"] = None
  return calculationResults  # Return the calculation results.


# Define example binomial data (successes, trials).
successes = [15, 23, 8, 31, 19, 12, 27, 20]
# Equal sample sizes for illustration.
trials = [50, 50, 50, 50, 50, 50, 50, 50]

# Calculate Freeman-Tukey transformation manually.
results = CalculateFreemanTukeyTransformationManually(successes, trials)
# Print the transformation results.
print("Freeman-Tukey Transformation Results:")
print("- Valid:", results["IsValid"])
print("- Proportions:", [
  round(p, 4) for p in results["Proportions"]
])
print("- Transformed Mean: {:.4f}".format(results["TransformedMean"]))
print("- Transformed Variance: {:.6f}".format(results["TransformedVar"]))
print("- Arcsine Variance: {:.6f}".format(results["ArcsineVar"]))
print(
  "- FT vs. Arcsine Variance Ratio: {:.4f}"
  .format(results["FTvsArcsineVarianceRatio"])
)
print("- Transformed Values:", [
  round(x, 4) for x in results["TransformedValues"]
])

# Verify using numpy.
print("\nNumpy Verification (first value):")
s, t = successes[0], trials[0]
ftManual = (
    np.arcsin(np.sqrt(s / (t + 1))) +
    np.arcsin(np.sqrt((s + 1) / (t + 1)))
)
print("- Manual FT: {:.4f}".format(ftManual))
print("- Match:", abs(ftManual - results["TransformedValues"][0]) < 1e-10)
