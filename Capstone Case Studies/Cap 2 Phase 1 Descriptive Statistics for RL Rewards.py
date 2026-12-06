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


# Define explicit raw rewards from Table 6.2.
rlRewardsPPO = [140, 155, 148, 160, 152, 145, 158, 150, 147, 162]
rlRewardsSAC = [175, 180, 178, 182, 176, 185, 179, 181, -450.0, -520.0]

# Compute descriptive summaries for each algorithm.
ppoSummary = ComputeDescriptiveSummary(rlRewardsPPO)
sacSummary = ComputeDescriptiveSummary(rlRewardsSAC)

# Print the descriptive summaries.
print("Case 2 - Phase 1: Descriptive Statistics Summary")
print(
  "- PPO - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(ppoSummary["Mean"], ppoSummary["Median"], ppoSummary["Skewness"])
)
print(
  "        StdDev: {:.4f}, IQR: {:.4f}"
  .format(ppoSummary["StdDev"], ppoSummary["IQR"])
)
print(
  "- SAC - Mean: {:.4f}, Median: {:.4f}, Skewness: {:.4f}"
  .format(sacSummary["Mean"], sacSummary["Median"], sacSummary["Skewness"])
)
print(
  "        StdDev: {:.4f}, IQR: {:.4f}"
  .format(sacSummary["StdDev"], sacSummary["IQR"])
)
