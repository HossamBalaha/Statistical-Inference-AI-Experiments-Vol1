def SelectAppropriateMean(observations, metricType="additive"):
  # Import the required modules.
  import numpy as np
  from scipy.stats import gmean, hmean
  # Initialize results dictionary.
  results = {}
  results["MetricType"] = metricType
  results["Observations"] = observations
  # Compute arithmetic mean (always valid).
  results["ArithmeticMean"] = np.mean(observations)
  # Check positivity for geometric/harmonic means.
  allPositive = np.all(np.asarray(observations) > 0)
  results["AllPositive"] = allPositive
  if (allPositive):
    # Compute geometric mean.
    results["GeometricMean"] = gmean(observations)
    # Compute harmonic mean.
    results["HarmonicMean"] = hmean(observations)
    # Compute AM-GM-HM inequality verification.
    am = results["ArithmeticMean"]
    gm = results["GeometricMean"]
    hm = results["HarmonicMean"]
    results["AM_GM_HM_Holds"] = (am >= gm >= hm)
  else:
    results["GeometricMean"] = np.nan
    results["HarmonicMean"] = np.nan
    results["AM_GM_HM_Holds"] = np.nan
  # Recommend primary mean based on metric type.
  if (metricType == "additive"):
    results["RecommendedMean"] = "Arithmetic"
    results["RecommendedValue"] = results["ArithmeticMean"]
  elif (metricType == "multiplicative"):
    results["RecommendedMean"] = "Geometric"
    results["RecommendedValue"] = results["GeometricMean"]
  elif (metricType == "rate-ratio"):
    results["RecommendedMean"] = "Harmonic"
    results["RecommendedValue"] = results["HarmonicMean"]
  elif (metricType == "bounded-proportion"):
    # For bounded [0,1] metrics, geometric often preferred.
    results["RecommendedMean"] = "Geometric"
    results["RecommendedValue"] = results["GeometricMean"]
  else:
    results["RecommendedMean"] = "Arithmetic (default)"
    results["RecommendedValue"] = results["ArithmeticMean"]
  # Return results.
  return results


# Example 1: F1 scores (rate/ratio metric).
f1Scores = [
  0.82, 0.85, 0.78, 0.88, 0.81,
  0.79, 0.86, 0.83, 0.80, 0.84
]
f1Result = SelectAppropriateMean(f1Scores, metricType="rate-ratio")
print("F1 Score Aggregation (Harmonic Mean Recommended):")
print("- Recommended Mean Type:", f1Result["RecommendedMean"])
print("- Arithmetic:", round(f1Result["ArithmeticMean"], 4))
print("- Geometric:", round(f1Result["GeometricMean"], 4))
print("- Harmonic:", round(f1Result["HarmonicMean"], 4))
print("- AM-GM-HM Inequality Holds?", f1Result["AM_GM_HM_Holds"])

# Example 2: BLEU scores (multiplicative aggregation).
bleuScores = [
  28.4, 31.2, 26.8, 33.1, 29.5,
  27.9, 30.8, 28.9, 32.4, 29.1
]
bleuResult = SelectAppropriateMean(bleuScores, metricType="multiplicative")
print("\nBLEU Score Aggregation (Geometric Mean Recommended):")
print("- Recommended Mean Type:", bleuResult["RecommendedMean"])
print("- Arithmetic:", round(bleuResult["ArithmeticMean"], 4))
print("- Geometric:", round(bleuResult["GeometricMean"], 4))
print("- Harmonic:", round(bleuResult["HarmonicMean"], 4))
print("- AM-GM-HM Inequality Holds?", bleuResult["AM_GM_HM_Holds"])

# Example 3: Accuracy (additive metric).
accuracyValues = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
accResult = SelectAppropriateMean(accuracyValues, metricType="additive")
print("\nAccuracy Aggregation (Arithmetic Mean Recommended):")
print("- Recommended Mean Type:", accResult["RecommendedMean"])
print("- Arithmetic:", round(accResult["ArithmeticMean"], 4))
print("- Geometric:", round(accResult["GeometricMean"], 4))
print("- Harmonic:", round(accResult["HarmonicMean"], 4))
print("- AM-GM-HM Inequality Holds?", accResult["AM_GM_HM_Holds"])

# Example 4: Proportion of correct predictions (bounded metric).
proportionValues = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
]
propResult = SelectAppropriateMean(
  proportionValues, metricType="bounded-proportion"
)
print("\nProportion Aggregation (Geometric Mean Recommended):")
print("- Recommended Mean Type:", propResult["RecommendedMean"])
print("- Arithmetic:", round(propResult["ArithmeticMean"], 4))
print("- Geometric:", round(propResult["GeometricMean"], 4))
print("- Harmonic:", round(propResult["HarmonicMean"], 4))
print("- AM-GM-HM Inequality Holds?", propResult["AM_GM_HM_Holds"])
