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
  return summaryResults  # Return the populated summary dictionary.


# Define explicit raw perplexity scores from Table 6.3.
basePpl = [95, 102, 98, 105, 99, 101, 97, 104, 100, 110]
instructPpl = [35, 38, 36, 40, 37, 39, 35, 42, 38, 36]
prexPpl = [22, 25, 24, 26, 23, 25, 24, 27, 15000.0, 22000.0]

# Compute descriptive summaries for each alignment stage.
baseSummary = ComputeDescriptiveSummary(basePpl)
insSummary = ComputeDescriptiveSummary(instructPpl)
prexSummary = ComputeDescriptiveSummary(prexPpl)

# Print the descriptive summaries.
print("Case 3 - Phase 1: Descriptive Statistics Summary")
print(
  "- Base     - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(
    baseSummary["Mean"],
    baseSummary["Median"],
    baseSummary["Skewness"]
  )
)
print(
  "            StdDev: {:.4f}, IQR: {:.4f}"
  .format(baseSummary["StdDev"], baseSummary["IQR"])
)
print(
  "- Instruct - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(insSummary["Mean"], insSummary["Median"], insSummary["Skewness"])
)
print(
  "            StdDev: {:.4f}, IQR: {:.4f}"
  .format(insSummary["StdDev"], insSummary["IQR"])
)
print(
  "- LLM      - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(
    prexSummary["Mean"],
    prexSummary["Median"],
    prexSummary["Skewness"]
  )
)
print(
  "            StdDev: {:.4f}, IQR: {:.4f}"
  .format(prexSummary["StdDev"], prexSummary["IQR"])
)
