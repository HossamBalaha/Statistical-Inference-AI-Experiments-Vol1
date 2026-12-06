import numpy as np
from scipy.stats import bartlett


def CalculateBartlettsTestConceptually(groups):
  # Initialize the results' dictionary.
  results = {}
  # Store the number of groups.
  k = len(groups)
  results["GroupCount"] = k
  # Compute the sample size for each group.
  ni = [len(g) for g in groups]
  results["SampleSizes"] = ni
  # Compute the total sample size.
  N = sum(ni)
  results["TotalSampleSize"] = N
  # Compute the sample variance (ddof=1) for each group.
  siSq = [np.var(g, ddof=1) for g in groups]
  results["GroupVariances"] = [round(v, 5) for v in siSq]
  # Compute the pooled variance.
  spSq = sum((n - 1) * s_sq for n, s_sq in zip(ni, siSq)) / (N - k)
  results["PooledVariance"] = round(spSq, 5)
  # Compute the numerator of the test statistic.
  term1 = (N - k) * np.log(spSq)
  term2 = sum((n - 1) * np.log(s_sq) for n, s_sq in zip(ni, siSq))
  numerator = term1 - term2
  results["Numerator"] = round(numerator, 5)
  # Compute the small-sample correction factor.
  sumInv = sum(1 / (n - 1) for n in ni)
  C = 1 + (1 / (3 * (k - 1))) * (sumInv - 1 / (N - k))
  results["CorrectionFactor"] = round(C, 5)
  # Compute the Bartlett Chi-squared statistic.
  chi2Stat = numerator / C
  results["Chi2_Statistic"] = round(chi2Stat, 4)
  # Verify using SciPy's Bartlett's test.
  bartlettStat, bartlettP = bartlett(*groups)
  results["Scipy_Statistic"] = round(bartlettStat, 4)
  results["Scipy_pValue"] = round(bartlettP, 4)
  # Determine if homoscedasticity is met.
  results["HomoscedasticityMet"] = (bartlettP > 0.05)
  # Return the populated results dictionary.
  return results


# Define three example groups of accuracy scores.
groupA = [0.82, 0.83, 0.81, 0.84, 0.83]
groupB = [0.72, 0.74, 0.71, 0.73, 0.05]
groupC = [0.79, 0.81, 0.80, 0.82, 0.80]

# Group the raw scores for validation.
trialGroups = [groupA, groupB, groupC]

# Calculate Bartlett's test conceptually.
results = CalculateBartlettsTestConceptually(trialGroups)

# Print the Bartlett's test results.
print("Bartletts Test Results:")
print("- Group Count:", results["GroupCount"])
print("- Group Variances:", results["GroupVariances"])
print("- Pooled Variance:", results["PooledVariance"])
print("- Numerator:", results["Numerator"])
print("- Correction Factor:", results["CorrectionFactor"])
print("- Manual Chi2-Statistic:", results["Chi2_Statistic"])
print("- SciPy Chi2-Statistic:", results["Scipy_Statistic"])
print("- P-Value:", results["Scipy_pValue"])
print(
  "- Homoscedasticity Met (alpha=0.05):",
  results["HomoscedasticityMet"]
)
