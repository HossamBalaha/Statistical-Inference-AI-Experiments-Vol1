import numpy as np
from scipy import stats


def CalculateZScoresManually(observations):
  # Initialize the calculation results dictionary.
  calculationResults = {}
  # Calculate the sample size.
  sampleSize = len(observations)
  # Store the sample size.
  calculationResults["SampleSize"] = sampleSize
  # Calculate the mean manually.
  meanValue = sum(observations) / sampleSize
  calculationResults["Mean"] = meanValue  # Store the mean value.
  # Calculate the variance manually with ddof=1.
  sumSquaredDeviations = sum((x - meanValue) ** 2 for x in observations)
  # Store the sum of squared deviations.
  calculationResults["SumSquaredDeviations"] = sumSquaredDeviations
  # Calculate the sample variance.
  varianceValue = sumSquaredDeviations / (sampleSize - 1)
  # Store the variance value.
  calculationResults["Variance"] = varianceValue
  # Calculate the standard deviation.
  stdValue = np.sqrt(varianceValue)
  # Store the standard deviation.
  calculationResults["StandardDeviation"] = stdValue
  # Calculate Z-scores for each observation.
  zScores = []
  # Iterate through each observation.
  for observation in observations:
    # Calculate the Z-score.
    zScore = (observation - meanValue) / stdValue
    zScores.append(zScore)  # Append the Z-score.
  calculationResults["ZScores"] = zScores  # Store the Z-scores.
  # Identify outliers using |z| > 3 threshold.
  outliers = [
    observations[i]
    for i in range(sampleSize)
    if (abs(zScores[i]) > 3)
  ]
  # Store the outliers.
  calculationResults["Outliers"] = outliers
  # Store the outlier count.
  calculationResults["OutlierCount"] = len(outliers)
  # Return the calculation results.
  return calculationResults


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83, 0.79,
  0.86, 0.80, 0.82, 0.50, 0.88, 0.87,
  0.90, 0.91, 0.92, 0.93, 0.94, 0.95
]

# Calculate Z-scores manually.
manualZScoreResults = CalculateZScoresManually(exampleObservations)
# Print the manual calculation results.
print("Manual Z-Score Calculation:")
print("- Sample Size:", manualZScoreResults["SampleSize"])
print("- Mean: {:.4f}".format(manualZScoreResults["Mean"]))
print(
  "- Sum of Squared Deviations: {:.6f}".format(
    manualZScoreResults["SumSquaredDeviations"]
  )
)
print("- Variance: {:.6f}".format(manualZScoreResults["Variance"]))
print("- Std: {:.4f}".format(manualZScoreResults["StandardDeviation"]))
print("- Z-Scores:", [round(z, 4) for z in manualZScoreResults["ZScores"]])
print("- Outliers (|z| > 3):", manualZScoreResults["Outliers"])
print("- Outlier Count:", manualZScoreResults["OutlierCount"])

# Verify using scipy.
# Calculate Z-scores using scipy.
scipyZScores = stats.zscore(exampleObservations, ddof=1)
# Print the scipy verification.
print("\nScipy Verification:", [round(z, 4) for z in scipyZScores])
print(
  "Match:",
  all(abs(manualZScoreResults["ZScores"][i] - scipyZScores[i]) < 0.0001
      for i in range(len(exampleObservations)))
)
