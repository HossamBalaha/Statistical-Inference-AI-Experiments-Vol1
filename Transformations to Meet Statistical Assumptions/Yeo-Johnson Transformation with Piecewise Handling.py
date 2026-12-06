import numpy as np
from scipy import stats
from scipy.stats import yeojohnson


def CalculateYeoJohnsonTransformationManually(
    observations, lambdaValue=1.0
):
  calculationResults = {}  # Initialize the results' dictionary.
  # Store the lambda value in the dictionary.
  calculationResults["Lambda"] = lambdaValue
  # Store the sample size in the dictionary.
  calculationResults["SampleSize"] = len(observations)
  # Initialize the list for transformed values.
  transformedValues = []
  # Iterate through each observation.
  for observation in observations:
    # Check if observation is non-negative.
    if (observation >= 0):
      # Check if lambda is not zero.
      if (lambdaValue != 0):
        # Apply the non-negative power transformation.
        transformedValue = (
            ((observation + 1) ** lambdaValue - 1) / lambdaValue
        )
      else:
        # Apply the log transformation for lambda equals zero.
        transformedValue = np.log(observation + 1)
    else:
      # Check if lambda is not two.
      if (lambdaValue != 2):
        # Apply the negative power transformation.
        transformedValue = (
            -((-observation + 1) ** (2 - lambdaValue) - 1) /
            (2 - lambdaValue)
        )
      else:
        # Apply the log transformation for lambda equals two.
        transformedValue = -np.log(-observation + 1)
    # Append the transformed value to the list.
    transformedValues.append(transformedValue)
  # Store the transformed values in the dictionary.
  calculationResults["TransformedValues"] = transformedValues
  # Calculate the original skewness of the data.
  originalSkewness = stats.skew(observations)
  # Store the original skewness in the dictionary.
  calculationResults["OriginalSkewness"] = originalSkewness
  # Calculate the transformed skewness of the data.
  transformedSkewness = stats.skew(transformedValues)
  # Store the transformed skewness in the dictionary.
  calculationResults["TransformedSkewness"] = transformedSkewness
  # Calculate the absolute skewness reduction.
  skewnessReduction = originalSkewness - transformedSkewness
  # Store the skewness reduction in the dictionary.
  calculationResults["SkewnessReduction"] = skewnessReduction
  return calculationResults  # Return the results' dictionary.


# Define the example observations with mixed signs.
mixedSignObservations = [
  -0.20, -0.10, 0.00, 0.10, 0.20,
  0.30, 0.40, 0.50, 0.60, 0.70
]

# Calculate Yeo-Johnson transformation with a fixed lambda of 1.0.
results = CalculateYeoJohnsonTransformationManually(
  mixedSignObservations, lambdaValue=1.0
)
print("Yeo-Johnson Transformation Results (lambda = 1.0):")
print("- Lambda:", results["Lambda"])
print("- Sample Size:", results["SampleSize"])
print("- Original Observations:", mixedSignObservations)
print(
  "- Transformed Values:",
  [round(x, 4) for x in results["TransformedValues"]]
)
print("- Original Skewness: {:.4f}".format(results["OriginalSkewness"]))
print(
  "- Transformed Skewness: {:.4f}".format(results["TransformedSkewness"])
)
print("- Skewness Reduction: {:.4f}".format(results["SkewnessReduction"]))

# Verify using scipy for optimal lambda estimation.
scipyTransformed, scipyLambda = yeojohnson(mixedSignObservations)
print(
  "\nScipy Verification (optimal lambda = {:.4f}):".format(scipyLambda)
)
print(
  "- Transformed Values:",
  [round(x, 4) for x in scipyTransformed]
)
