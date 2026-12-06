def CalculateModifiedZScoresManually(observations):
  calculationResults = {}  # Initialize the results' dictionary.
  sampleSize = len(observations) # Calculate the sample size.
  # Store the sample size.
  calculationResults["SampleSize"] = sampleSize
  # Calculate the median manually.
  sortedObservations = sorted(observations)
  # Check if sample size is odd.
  if (sampleSize % 2 == 1):
    # Get the middle value for odd sample size.
    medianValue = sortedObservations[sampleSize // 2]
  else:
    # Get the two middle values for even sample size.
    lowerMiddle = sortedObservations[sampleSize // 2 - 1]
    # Get the upper middle value.
    upperMiddle = sortedObservations[sampleSize // 2]
    # Calculate the average of two middle values.
    medianValue = (lowerMiddle + upperMiddle) / 2.0
  # Store the median value.
  calculationResults["Median"] = medianValue
  # Calculate absolute deviations from median.
  absoluteDeviations = [abs(x - medianValue) for x in observations]
  # Store the absolute deviations.
  calculationResults["AbsoluteDeviations"] = absoluteDeviations
  # Calculate the median absolute deviation.
  sortedAbsoluteDeviations = sorted(absoluteDeviations)
  # Check if sample size is odd.
  if (sampleSize % 2 == 1):
    # Get the middle value for odd sample size.
    madValue = sortedAbsoluteDeviations[sampleSize // 2]
  else:
    # Get the two middle values for even sample size.
    lowerMiddle = sortedAbsoluteDeviations[sampleSize // 2 - 1]
    # Get the upper middle value.
    upperMiddle = sortedAbsoluteDeviations[sampleSize // 2]
    # Calculate the average of two middle values.
    madValue = (lowerMiddle + upperMiddle) / 2.0
  # Store the median absolute deviation value.
  calculationResults["MAD"] = madValue
  # Calculate modified Z-scores for each observation.
  modifiedZScores = []
  # Iterate through each observation.
  for observation in observations:
    # Check if MAD is non-zero.
    if (madValue != 0):
      # Calculate the modified Z-score with 0.6745 factor.
      modifiedZScore = 0.6745 * (observation - medianValue) / madValue
    else:
      modifiedZScore = 0.0  # Set modified Z-score to zero if MAD is 0.
    # Append the modified Z-score.
    modifiedZScores.append(modifiedZScore)
  # Store the modified Z-scores.
  calculationResults["ModifiedZScores"] = modifiedZScores
  # Identify outliers using |modified z| > 3.5 threshold.
  outliers = [
    observations[i]
    for i in range(sampleSize)
    if (abs(modifiedZScores[i]) > 3.5)
  ]
  # Store the outliers.
  calculationResults["Outliers"] = outliers
  # Store the outlier count.
  calculationResults["OutlierCount"] = len(outliers)
  # Return the calculation results.
  return calculationResults


# Define the example observations.
exampleObservations = [
  0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.50
]

# Calculate modified Z-scores manually.
results = CalculateModifiedZScoresManually(exampleObservations)
# Print the manual calculation results.
print("Manual Modified Z-Score Calculation:")
print("- Sample Size:", results["SampleSize"])
print("- Median: {:.4f}".format(results["Median"]))
print(
  "- Absolute Deviations:",
  [round(ad, 4) for ad in results["AbsoluteDeviations"]]
)
print("- Median Absolute Deviation: {:.4f}".format(results["MAD"]))
print(
  "- Modified Z-Scores:",
  [round(mz, 4) for mz in results["ModifiedZScores"]]
)
print("- Outliers (|modified z| > 3.5):", results["Outliers"])
print("- Outlier Count:", results["OutlierCount"])

# Verify using statsmodels.
from statsmodels.robust import mad

# Calculate the median absolute deviation using statsmodels.
# c=1.0 returns the raw (unscaled) MAD to match the manual calculation.
statsmodelsMAD = mad(exampleObservations, c=1.0)
# Print the statsmodels verification.
print("\nStatsmodels MAD Verification: {:.4f}".format(statsmodelsMAD))
print(
  "Match:",
  abs(results["MAD"] - statsmodelsMAD) < 0.0001
)
