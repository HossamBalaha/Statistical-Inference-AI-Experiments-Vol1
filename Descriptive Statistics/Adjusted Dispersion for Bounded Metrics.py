def CalculateBoundedDispersion(
  observations,
  method="arcsine"
):
  # Import the required modules.
  import numpy as np
  from scipy import stats
  # Convert to numpy array and validate bounds.
  data = np.asarray(observations)
  if (np.any(data < 0) or np.any(data > 1)):
    raise ValueError(
      "All observations must be in [0, 1] "
      "for bounded dispersion measures"
    )
  results = {} # Initialize results dictionary.
  results["Observations"] = data.tolist()
  results["n"] = len(data)
  results["Mean"] = np.mean(data) # Compute standard dispersion measures.
  results["Std"] = np.std(data, ddof=1)  # Sample standard deviation.
  results["CoV"] = (
    results["Std"] / results["Mean"]
    if (results["Mean"] != 0) else np.nan
  )  # Coefficient of variation (relative dispersion).
  # Compute adjusted dispersion based on method.
  if (method == "arcsine"):
    # Arcsine square-root transformation.
    transformed = np.arcsin(np.sqrt(data))
    results["TransformedStd"] = np.std(transformed, ddof=1)
    # Back-transform SD approximation (delta method).
    deriv = 1 / (2 * np.sqrt(results["Mean"] * (1 - results["Mean"])))
    results["ApproxOriginalStd"] = (
      results["TransformedStd"] / deriv
      if (deriv != 0) else np.nan
    )
    results["Method"] = "Arcsine square-root transformation"
    results["TransformedData"] = transformed.tolist()
  elif (method == "beta"):
    # Fit Beta distribution and report parametric dispersion.
    # Add small epsilon to avoid boundary issues in MLE.
    epsilon = 1e-6
    boundedData = np.clip(data, epsilon, 1 - epsilon)
    alpha, beta, loc, scale = stats.beta.fit(
      boundedData, floc=0, fscale=1
    )
    results["BetaAlpha"] = alpha
    results["BetaBeta"] = beta
    # Beta variance formula.
    results["BetaVariance"] = (
      (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
    )
    results["BetaStd"] = np.sqrt(results["BetaVariance"])
    results["Method"] = (
      f"Beta distribution (alpha={alpha:.2f}, beta={beta:.2f})"
    )
    results["TransformedData"] = boundedData.tolist()
  elif (method == "relative"):
    # Coefficient of dispersion (MAD about median / median).
    medianVal = np.median(data)
    madMedian = np.mean(np.abs(data - medianVal))
    results["COD"] = (
      madMedian / medianVal if (medianVal != 0) else np.nan
    )
    results["Method"] = "Coefficient of dispersion (MAD/median)"
    results["TransformedData"] = data.tolist()
  else:
    results["Method"] = "Standard (no adjustment)"
    results["TransformedData"] = data.tolist()
  # Compute boundary-aware IQR fences.
  q1 = np.percentile(data, 25)
  q3 = np.percentile(data, 75)
  iqr = q3 - q1  # Interquartile range.
  # Adjust multiplier near boundaries.
  if (q1 < 0.1 or q3 > 0.9):
    # Conservative near boundaries to avoid excessive outliers.
    multiplier = 1.0
  else:
    multiplier = 1.5  # Standard multiplier for IQR fences.
  results["Q1"] = q1  # First quartile.
  results["Q3"] = q3  # Third quartile.
  results["IQR"] = iqr  # Interquartile range.
  # Respect lower and upper bounds.
  results["LowerFence"] = max(0, q1 - multiplier * iqr)
  results["UpperFence"] = min(1, q3 + multiplier * iqr)
  results["FenceMultiplier"] = multiplier
  # Identify outliers.
  outliers = data[
    (data < results["LowerFence"]) |
    (data > results["UpperFence"])
    ]  # Outliers outside the adjusted fences.
  results["Outliers"] = outliers.tolist()
  results["OutlierCount"] = len(outliers)
  return results # Return results.


# Example 1: Accuracy values (moderate dispersion, away from boundaries).
accuracyData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
accResult = CalculateBoundedDispersion(accuracyData, method="arcsine")
print("Accuracy Dispersion (Arcsine Method):")
print("Data points before and after transformation:")
for original, transformed in zip(
  accResult["Observations"], accResult["TransformedData"]
):
  print(f"Original: {original:.4f}, Transformed: {transformed:.4f}")
print(
  "- Mean:", round(accResult["Mean"], 4),
  "Std:", round(accResult["Std"], 4)
)
print("- Transformed Std:", round(accResult["TransformedStd"], 4))
print(
  "- Approx Original Std (back-transformed):",
  round(accResult["ApproxOriginalStd"], 4)
)
print(
  "- IQR Fences (multiplier=", round(accResult["FenceMultiplier"], 4),
  "): [", round(accResult["LowerFence"], 4),
  ",", round(accResult["UpperFence"], 4), "]"
)
print("- Outliers:", accResult["Outliers"])

# Example 2: High-accuracy values (clustered near upper boundary).
highAccData = [
  0.95, 0.97, 0.94, 0.98, 0.96,
  0.93, 0.99, 0.95, 0.96, 0.97
]
highResult = CalculateBoundedDispersion(highAccData, method="beta")
print("\nHigh-Accuracy Dispersion (Beta Method):")
print("Data points before and after transformation:")
for original, transformed in zip(
  highResult["Observations"], highResult["TransformedData"]
):
  print(f"Original: {original:.4f}, Transformed: {transformed:.4f}")
print(
  "- Mean:", round(highResult["Mean"], 4),
  "Std:", round(highResult["Std"], 4)
)
print(
  "- Beta Parameters: alpha:", round(highResult["BetaAlpha"], 2),
  "beta:", round(highResult["BetaBeta"], 2))

print("- Beta Std:", round(highResult["BetaStd"], 4))
print(
  "- IQR Fences (multiplier=", round(highResult["FenceMultiplier"], 4),
  "): [", round(highResult["LowerFence"], 4),
  ",", round(highResult["UpperFence"], 4), "]"
)
print("- Outliers:", highResult["Outliers"])
