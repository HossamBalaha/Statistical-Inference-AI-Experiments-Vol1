import numpy as np

from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper

# Set the random seed for reproducibility of results.
np.random.seed(42)
# Instantiate the helper class.
statsHelper = DescriptiveStatisticsHelper()

# Create example 3D trial array (trials x datasets x metrics).
nTrials = 10  # Number of trials.
nDatasets = 3  # Number of datasets.
nMetrics = 2  # Number of metrics.
trialData = np.random.uniform(
  0.75,  # Lower bound of uniform distribution.
  0.90,  # Upper bound of uniform distribution.
  size=(nTrials, nDatasets, nMetrics)
)

# (axis=0): Compute statistics across trials for each dataset and metric.
# (axis=1): Compute statistics across datasets for each trial and metric.
# (axis=2): Compute statistics across metrics for each trial and dataset.
# (axis=None): Compute statistics across all elements in the array.
meanAcrossTrials = statsHelper.ArithmeticMean(trialData, axis=0)
# Compute standard deviation across trials with sample ddof.
stdAcrossTrials = statsHelper.StandardDeviation(
  trialData,
  axis=0,  # Compute across trials.
  ddof=1,  # Use sample standard deviation for unbiased estimate.
)
# Compute skewness to assess distribution shape across trials.
skewAcrossTrials = statsHelper.Skewness(
  trialData,
  axis=0,  # Compute across trials.
)
# Compute robust trimmed mean for outlier resistance.
trimmedAcrossTrials = statsHelper.TrimmedMean(
  trialData,
  proportion=0.1,
  axis=0,  # Compute across trials.
)

# Print shape transformations.
print("Original Shape:", trialData.shape)
print("Mean Shape (axis=0):", meanAcrossTrials.shape)
print("Std Shape (axis=0):", stdAcrossTrials.shape)
# Compute relative variability across datasets (axis=1).
covAcrossDatasets = statsHelper.CoefficientOfVariation(
  trialData,
  axis=1,  # Compute across datasets.
)
print("CoV Shape (axis=1):", covAcrossDatasets.shape)
# Verify AM-GM inequality via dispersion ratio.
dispersionRatio = statsHelper.DispersionRatio(trialData, axis=0)
print("Dispersion Ratio >= 1:", np.all(dispersionRatio >= 1.0))
