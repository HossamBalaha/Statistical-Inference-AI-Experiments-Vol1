import numpy as np
from scipy.stats import levene


def CalculateLevenesTestConceptually(groups):
  # Initialize the results dictionary.
  results = {}
  # Store the number of groups.
  results["GroupCount"] = len(groups)
  # Compute the median for each group.
  medians = [np.median(g) for g in groups]
  # Store the medians.
  results["Medians"] = medians
  # Calculate absolute deviations from group medians.
  absDevs = [np.abs(np.array(g) - med) for g, med in zip(groups, medians)]
  # Store the absolute deviations as lists.
  results["AbsoluteDeviations"] = [dev.tolist() for dev in absDevs]
  # Compute the mean of absolute deviations for each group.
  groupMeans = [np.mean(dev) for dev in absDevs]
  # Concatenate all deviations to compute the grand mean.
  allDevs = np.concatenate(absDevs)
  # Compute the grand mean.
  grandMean = np.mean(allDevs)
  # Store the group means.
  results["GroupMeans"] = groupMeans
  # Store the grand mean.
  results["GrandMean"] = grandMean
  # Compute the total sample size and number of groups.
  N = len(allDevs)
  k = len(groups)
  # Compute the sum of squares between groups.
  ssb = sum(
    len(g) * (gm - grandMean) ** 2
    for g, gm in zip(groups, groupMeans)
  )
  # Compute the sum of squares within groups.
  ssw = sum(
    np.sum((dev - gm) ** 2)
    for dev, gm in zip(absDevs, groupMeans)
  )
  # Store the sum of squares.
  results["SSB"] = ssb
  results["SSW"] = ssw
  # Compute mean squares.
  msb = ssb / (k - 1)
  msw = ssw / (N - k)
  # Compute the Levene F-statistic.
  fStat = msb / msw
  # Store the F-statistic.
  results["F_Statistic"] = fStat
  # Verify using SciPy's Levene test with median center.
  levStat, levP = levene(*groups, center="median")
  # Store the SciPy results.
  results["Scipy_Statistic"] = levStat
  results["Scipy_pValue"] = levP
  # Determine if homoscedasticity is met.
  results["HomoscedasticityMet"] = (levP > 0.05)
  # Return the populated results dictionary.
  return results


# Define three example groups of accuracy scores.
groupA = [0.82, 0.83, 0.81, 0.84, 0.83]
groupB = [0.72, 0.74, 0.71, 0.73, 0.05]
groupC = [0.79, 0.81, 0.80, 0.82, 0.80]

# Group the raw scores for validation.
trialGroups = [groupA, groupB, groupC]

# Calculate Levene's test conceptually.
results = CalculateLevenesTestConceptually(trialGroups)

# Print the Levene's test results.
print("Levenes Test Results (Brown-Forsythe):")
print("- Group Count:", results["GroupCount"])
print("- Group Medians:", [round(m, 4) for m in results["Medians"]])
print(
  "- Group Means of Deviations:",
  [round(m, 4) for m in results["GroupMeans"]]
)
print("- Grand Mean:", round(results["GrandMean"], 4))
print("- SSB:", round(results["SSB"], 5))
print("- SSW:", round(results["SSW"], 5))
print("- Manual F-Statistic:", round(results["F_Statistic"], 4))
print("- SciPy F-Statistic:", round(results["Scipy_Statistic"], 4))
print("- P-Value:", round(results["Scipy_pValue"], 4))
print(
  "- Homoscedasticity Met (alpha=0.05):",
  results["HomoscedasticityMet"]
)
