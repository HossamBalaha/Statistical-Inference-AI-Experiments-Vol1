def CalculateGrubbsTestManually(observations, alpha=0.05):
  # Import the required modules.
  import numpy as np
  from scipy import stats
  # Convert observations to numpy array.
  data = np.asarray(observations)
  n = len(data)
  # Calculate mean and standard deviation.
  meanValue = np.mean(data)
  stdValue = np.std(data, ddof=1)
  # Compute Grubbs' test statistic.
  deviations = np.abs(data - meanValue)
  G = np.max(deviations) / stdValue
  # Identify the suspected outlier.
  outlierIdx = np.argmax(deviations)
  suspectedOutlier = data[outlierIdx]
  # Compute the critical value using t-distribution.
  tCrit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
  Gcrit = (
    ((n - 1) / np.sqrt(n)) *
    np.sqrt(tCrit ** 2 / (n - 2 + tCrit ** 2))
  )
  # Return the calculation results.
  return {
    "SampleSize"      : n,
    "Mean"            : meanValue,
    "Std"             : stdValue,
    "GrubbsStatistic" : G,
    "CriticalValue"   : Gcrit,
    "TCritical"       : tCrit,
    "Alpha"           : alpha,
    "SuspectedOutlier": suspectedOutlier,
    "OutlierIndex"    : outlierIdx,
    "RejectNull"      : G > Gcrit,
    "Conclusion"      : (
      "Outlier detected"
      if (G > Gcrit) else "No outlier detected"
    )
  }


# Define example observations with one extreme value.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.50
]

# Run Grubbs' test.
result = CalculateGrubbsTestManually(exampleData, alpha=0.05)

# Print results.
print("Grubbs Test Results:")
print("- Sample Size:", result["SampleSize"])
print("- Mean: {:.4f}".format(result["Mean"]))
print("- Std: {:.4f}".format(result["Std"]))
print("- Grubbs Statistic (G): {:.4f}".format(result["GrubbsStatistic"]))
print("- Critical Value (G_crit): {:.4f}".format(result["CriticalValue"]))
print("- t Critical Value (t_crit): {:.4f}".format(result["TCritical"]))
print("- Significance Level (alpha): {:.2f}".format(result["Alpha"]))
print("- Suspected Outlier: {:.4f}".format(result["SuspectedOutlier"]))
print("- Conclusion:", result["Conclusion"])
