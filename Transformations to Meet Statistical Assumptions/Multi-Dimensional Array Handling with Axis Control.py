import numpy as np
from TransformationHelper import TransformationHelper

# Set the random seed for reproducibility of results.
np.random.seed(42)
obj = TransformationHelper()  # Instantiate the helper class.

# Create example 3D trial array with skewed positive values:
# (trials x datasets x metrics).
nTrials = 10  # Number of trials.
nDatasets = 3  # Number of datasets.
nMetrics = 2  # Number of metrics.
# Generate skewed positive data using log-normal distribution.
trialData = np.random.lognormal(
  mean=0, sigma=0.3, size=(nTrials, nDatasets, nMetrics)
)

# Apply Yeo-Johnson transformation across trials (axis=0)
# with optimal lambda estimation.
transformedData, estimatedLambda = obj.YeoJohnsonTransform(
  trialData, axis=0, lmbda=None
)

# Validate transformation effectiveness for first
# dataset-metric combination.
validation = obj.ValidateTransformationEffectiveness(
  trialData[:, 0, 0], transformedData[:, 0, 0]
)

print("Original Shape:", trialData.shape)
print("Transformed Shape:", transformedData.shape)
print("Estimated Lambda:", round(estimatedLambda, 4))

print("\nTransformation Validation (Dataset 0, Metric 0):")
print("- Original Skewness: {:.4f}".format(validation["OriginalSkewness"]))
print(
  "- Transformed Skewness: {:.4f}"
  .format(validation["TransformedSkewness"])
)
print(
  "- Skewness Reduction: {:.4f}".format(validation["SkewnessReduction"])
)
print("- Normality Improved:", validation["NormalityImproved"])

# Apply inverse transformation with delta method uncertainty propagation.
transformedMean = np.mean(transformedData[:, 0, 0])
transformedStd = np.std(transformedData[:, 0, 0], ddof=1)
originalSE = obj.DeltaMethodSE(
  transformedMean, transformedStd,
  transformType="yeo-johnson", lmbda=estimatedLambda
)
print("\nUncertainty Propagation:")
print("- Transformed Mean: {:.4f}".format(transformedMean))
print("- Transformed Std: {:.4f}".format(transformedStd))
print(
  "- Approximate Original SE (Delta Method): {:.4f}".format(originalSE)
)
