# Import the DescriptiveStatisticsHelper from Chapter 2.
from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper


# Define the function to compute descriptive summary statistics.
def ComputeDescriptiveSummary(rawScores):
  # Initialize the descriptive statistics helper.
  obj = DescriptiveStatisticsHelper()
  summaryResults = {}  # Initialize the summary dictionary.
  # Calculate the mean.
  summaryResults["Mean"] = obj.ArithmeticMean(rawScores)
  # Calculate the median.
  summaryResults["Median"] = obj.Median(rawScores)
  # Calculate the standard deviation with Bessel's correction.
  summaryResults["StdDev"] = obj.StandardDeviation(rawScores, ddof=1)
  # Calculate the interquartile range.
  summaryResults["IQR"] = obj.IQR(rawScores)
  # Calculate the Fisher skewness.
  summaryResults["Skewness"] = obj.Skewness(rawScores)
  return summaryResults  # Return the results' dictionary.


# Define explicit raw scores from Table 6.1.
baseScores = [0.41, 0.42, 0.40, 0.43, 0.41, 0.44, 0.42, 0.45, 0.48, 0.50]
resnetScores = [0.72, 0.74, 0.71, 0.73, 0.75, 0.72, 0.74, 0.05, 0.02, 0.08]
vitScores = [0.79, 0.81, 0.80, 0.82, 0.80, 0.81, 0.79, 0.82, 0.80, 0.81]

# Compute descriptive summaries for each model.
baselineSummary = ComputeDescriptiveSummary(baseScores)
resnetSummary = ComputeDescriptiveSummary(resnetScores)
vitSummary = ComputeDescriptiveSummary(vitScores)

# Print the descriptive summaries.
print("Case 1 - Phase 1: Descriptive Statistics Summary")
print(
  "- Baseline CNN - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(
    baselineSummary["Mean"],
    baselineSummary["Median"],
    baselineSummary["Skewness"]
  )
)
print(
  "               - StdDev: {:.4f}, IQR: {:.4f}"
  .format(
    baselineSummary["StdDev"],
    baselineSummary["IQR"]
  )
)
print(
  "- ResNet-50    - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(
    resnetSummary["Mean"],
    resnetSummary["Median"],
    resnetSummary["Skewness"]
  )
)
print(
  "               - StdDev: {:.4f}, IQR: {:.4f}"
  .format(
    resnetSummary["StdDev"],
    resnetSummary["IQR"]
  )
)
print(
  "- ViT          - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(
    vitSummary["Mean"],
    vitSummary["Median"],
    vitSummary["Skewness"]
  )
)
print(
  "               - StdDev: {:.4f}, IQR: {:.4f}"
  .format(
    vitSummary["StdDev"],
    vitSummary["IQR"]
  )
)
