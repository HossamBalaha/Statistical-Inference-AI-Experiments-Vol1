import numpy as np

from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper

stats = DescriptiveStatisticsHelper()

# Define the example trial results.
trialResults = np.array([
  0.82, 0.85, 0.81, 0.84, 0.83,
  0.79, 0.86, 0.80, 0.82, 0.84
])

# Compute distributional diagnostics.
diagnostics = {
  "Mean"           : stats.ArithmeticMean(trialResults),
  "Median"         : stats.Median(trialResults),
  "Std"            : stats.StandardDeviation(trialResults, ddof=1),
  "Skewness"       : stats.Skewness(trialResults),
  "Excess Kurtosis": stats.Kurtosis(trialResults, fisher=True),
  "IQR"            : stats.IQR(trialResults),
  "Min"            : stats.Min(trialResults),
  "Max"            : stats.Max(trialResults),
  "AllPositive"    : np.all(trialResults > 0)
}

# Identify outliers using IQR fences.
q1 = stats.Percentile(trialResults, 25)
q3 = stats.Percentile(trialResults, 75)
iqr = q3 - q1
lowerFence = q1 - 1.5 * iqr
upperFence = q3 + 1.5 * iqr
outliers = trialResults[
  (trialResults < lowerFence) | (trialResults > upperFence)
  ]
diagnostics["LowerFence"] = lowerFence
diagnostics["UpperFence"] = upperFence
diagnostics["Outliers"] = outliers
diagnostics["OutlierCount"] = len(outliers)

# Print diagnostics.
print("=== Distributional Diagnostics ===")
for key, value in diagnostics.items():
  if (isinstance(value, np.ndarray)):
    print(f"{key}: {value}")
  else:
    print(
      f"{key}: {value:.4f}"
      if (isinstance(value, float)) else f"{key}: {value}"
    )
