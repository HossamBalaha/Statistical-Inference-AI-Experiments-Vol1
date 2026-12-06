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


# Define explicit raw perplexity scores from Table 6.3.
basePpl = [95, 102, 98, 105, 99, 101, 97, 104, 100, 110]
instructPpl = [35, 38, 36, 40, 37, 39, 35, 42, 38, 36]
prexPpl = [22, 25, 24, 26, 23, 25, 24, 27, 15000.0, 22000.0]
prexPreprocessed = {
  "WinsorizedScores": np.array(
    [23, 25, 24, 26, 23, 25, 24, 27, 27, 27]
  )
}

# Apply the Yeo-Johnson transformation to the PPO perplexity scores.
baseTransformed = ApplyYeoJohnsonPipeline(basePpl)
instructTransformed = ApplyYeoJohnsonPipeline(instructPpl)
# Apply the Yeo-Johnson transformation to the preprocessed scores.
prexTransformed = ApplyYeoJohnsonPipeline(
  prexPreprocessed["WinsorizedScores"]
)

# Print the LLM transformation results.
print("Case 3 - Phase 4: Yeo-Johnson Transformation Results")
print(
  "- Base - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    baseTransformed["OptimalLambda"],
    baseTransformed["TransformedSkewness"]
  )
)
print(
  "- Instruct - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    instructTransformed["OptimalLambda"],
    instructTransformed["TransformedSkewness"]
  )
)
print(
  "- LLM - Lambda: {:.4f}, Post-Skewness: {:.4f}"
  .format(
    prexTransformed["OptimalLambda"],
    prexTransformed["TransformedSkewness"]
  )
)
print(
  "- Transformed Base Scores: {}"
  .format(baseTransformed["TransformedScores"])
)
print(
  "- Transformed Instruct Scores: {}"
  .format(instructTransformed["TransformedScores"])
)
print(
  "- Transformed LLM Scores: {}"
  .format(prexTransformed["TransformedScores"])
)
