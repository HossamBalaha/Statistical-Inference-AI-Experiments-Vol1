# Import the numpy module.
import numpy as np

# Import the DescriptiveStatisticsHelper from Chapter 2.
from DescriptiveStatisticsHelper import DescriptiveStatisticsHelper
# Import the TransformationHelper from Chapter 5.
from TransformationHelper import TransformationHelper


# Define the function to apply the Yeo-Johnson pipeline.
def ApplyYeoJohnsonPipeline(rawScores):
  obj = TransformationHelper()
  ds = DescriptiveStatisticsHelper()
  results = {}  # Initialize the results' dictionary.
  # Apply the Yeo-Johnson transformation using the helper.
  transformedScores, optimalLambda = obj.YeoJohnsonTransform(rawScores)
  # Calculate the skewness of the transformed scores using the helper.
  transformedSkewness = ds.Skewness(transformedScores)
  # Store the estimated lambda parameter.
  results["OptimalLambda"] = optimalLambda
  # Store the transformed scores.
  results["TransformedScores"] = transformedScores
  # Store the post-transformation skewness.
  results["TransformedSkewness"] = transformedSkewness
  return results  # Return the results' dictionary.


# Define explicit raw scores from Table 6.1.
baseScores = [0.41, 0.42, 0.40, 0.43, 0.41, 0.44, 0.42, 0.45, 0.48, 0.50]
resnetPreprocessed = {
  "WinsorizedScores": np.array(
    [0.72, 0.74, 0.71, 0.73, 0.75, 0.72, 0.74, 0.71, 0.71, 0.71]
  )
}  # From Phase 3 Winsorization results.
vitScores = [0.79, 0.81, 0.80, 0.82, 0.80, 0.81, 0.79, 0.82, 0.80, 0.81]

# Apply the Yeo-Johnson transformation to all three models.
baselineTransformed = ApplyYeoJohnsonPipeline(baseScores)
resnetTransformed = ApplyYeoJohnsonPipeline(
  resnetPreprocessed["WinsorizedScores"]
)
vitTransformed = ApplyYeoJohnsonPipeline(vitScores)

# Print the transformation results.
print("Case 1 - Phase 4: Yeo-Johnson Transformation Results")
print(
  "- Baseline CNN - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    baselineTransformed["OptimalLambda"],
    baselineTransformed["TransformedSkewness"]
  )
)
print(
  "- ResNet-50    - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    resnetTransformed["OptimalLambda"],
    resnetTransformed["TransformedSkewness"]
  )
)
print(
  "- ViT          - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    vitTransformed["OptimalLambda"],
    vitTransformed["TransformedSkewness"]
  )
)
print(
  "- Transformed Baseline Scores:",
  [round(x, 10) for x in baselineTransformed["TransformedScores"]]
)
print(
  "- Transformed ResNet-50 Scores:",
  [round(x, 10) for x in resnetTransformed["TransformedScores"]]
)
print(
  "- Transformed ViT Scores:",
  [round(x, 10) for x in vitTransformed["TransformedScores"]]
)
