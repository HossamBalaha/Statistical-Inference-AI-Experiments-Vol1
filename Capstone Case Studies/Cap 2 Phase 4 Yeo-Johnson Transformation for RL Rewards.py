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
  results = {}  # Initialize the transformation results dictionary.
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


rlRewardsPPO = [140, 155, 148, 160, 152, 145, 158, 150, 147, 162]
sacPreprocessed = {
  "WinsorizedScores": np.array(
    [175, 180, 178, 182, 176, 185, 179, 181, 175, 175]
  )
}  # From Phase 3 Winsorization results.
# Apply the Yeo-Johnson transformation to the PPO rewards.
ppoTransformed = ApplyYeoJohnsonPipeline(rlRewardsPPO)
# Apply the Yeo-Johnson transformation to the preprocessed SAC rewards.
sacTransformed = ApplyYeoJohnsonPipeline(
  sacPreprocessed["WinsorizedScores"]
)

# Print the RL transformation results.
print("Case 2 - Phase 4: Yeo-Johnson Transformation Results")
print(
  "- PPO - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    ppoTransformed["OptimalLambda"],
    ppoTransformed["TransformedSkewness"]
  )
)
print(
  "- SAC - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    sacTransformed["OptimalLambda"],
    sacTransformed["TransformedSkewness"]
  )
)
print(
  "- Transformed PPO Scores: {}"
  .format(ppoTransformed["TransformedScores"])
)
print(
  "- Transformed SAC Scores: {}"
  .format(sacTransformed["TransformedScores"])
)
