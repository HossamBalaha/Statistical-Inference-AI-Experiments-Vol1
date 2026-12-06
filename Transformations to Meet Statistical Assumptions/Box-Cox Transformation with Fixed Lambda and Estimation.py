import numpy as np
from scipy import stats
from scipy.stats import boxcox


# Define the function to calculate Box-Cox transformation manually.
def CalculateBoxCoxManually(observations, lambdaValue):
  calculationResults = {}  # Initialize the results' dictionary.
  # Check for non-positive values in the observations.
  hasNonPositive = any(x <= 0 for x in observations)
  # Store the validity flag in the dictionary.
  calculationResults["HasNonPositive"] = hasNonPositive
  # Store the boolean status for Box-Cox validity.
  calculationResults["IsValidForBoxCox"] = not hasNonPositive
  # Store the provided lambda value.
  calculationResults["Lambda"] = lambdaValue
  # Apply Box-Cox transformation to valid observations.
  if (not hasNonPositive):
    transformedValues = []  # Initialize the list for transformed values.
    # Iterate through each observation.
    for observation in observations:
      # Check if lambda is not zero.
      if (lambdaValue != 0):
        # Apply the power transformation formula.
        transformedValue = (observation ** lambdaValue - 1) / lambdaValue
      else:
        # Apply the natural log transformation for lambda equals zero.
        transformedValue = np.log(observation)
      # Append the transformed value to the list.
      transformedValues.append(transformedValue)
    # Store the transformed values in the dictionary.
    calculationResults["TransformedValues"] = transformedValues
    # Calculate the mean of the transformed values.
    transformedMean = np.mean(transformedValues)
    # Store the transformed mean in the dictionary.
    calculationResults["TransformedMean"] = transformedMean
    # Calculate the standard deviation of the transformed values.
    transformedStd = np.std(transformedValues, ddof=1)
    # Store the transformed standard deviation in the dictionary.
    calculationResults["TransformedStd"] = transformedStd
  else:
    # Set transformed values to None for invalid data.
    calculationResults["TransformedValues"] = None
    # Set transformed mean to None.
    calculationResults["TransformedMean"] = None
    # Set transformed standard deviation to None.
    calculationResults["TransformedStd"] = None
  return calculationResults  # Return the results' dictionary.


# Define the function to apply Box-Cox with automatic lambda estimation.
def ApplyBoxCoxWithMLE(observations):
  # Convert the input observations to a numpy array.
  dataArray = np.asarray(observations)
  # Check for strictly positive values required by Box-Cox.
  if (np.any(dataArray <= 0)):
    # Raise a value error if non-positive values are found.
    raise ValueError("Box-Cox requires strictly positive values.")
  # Apply the Box-Cox transformation and estimate optimal lambda.
  transformedData, lambdaEstimate = boxcox(dataArray)
  # Calculate the original skewness of the data.
  originalSkewness = stats.skew(dataArray)
  # Calculate the transformed skewness of the data.
  transformedSkewness = stats.skew(transformedData)
  mleResults = {}  # Initialize the results dictionary for MLE estimation.
  # Store the original data as a list.
  mleResults["OriginalData"] = dataArray.tolist()
  # Store the transformed data as a list.
  mleResults["TransformedData"] = transformedData.tolist()
  # Store the estimated lambda value.
  mleResults["LambdaEstimate"] = lambdaEstimate
  # Store the original skewness.
  mleResults["OriginalSkewness"] = originalSkewness
  # Store the transformed skewness.
  mleResults["TransformedSkewness"] = transformedSkewness
  # Calculate and store the absolute skewness reduction.
  mleResults["SkewnessReduction"] = originalSkewness - transformedSkewness
  return mleResults  # Return the MLE results dictionary.


# Define example positively skewed loss values.
lossValues = [0.12, 0.15, 0.11, 0.18, 0.14, 0.22, 0.13, 0.16, 0.19, 0.45]

# Calculate manual transformation with a fixed lambda of 0.5.
manualResults = CalculateBoxCoxManually(lossValues, lambdaValue=0.5)
print("Manual Box-Cox (lambda = 0.5):")
print(
  "- Transformed Values (first 5):",
  [round(x, 4) for x in manualResults["TransformedValues"][:5]]
)

# Apply Box-Cox transformation with automatic MLE.
mleResults = ApplyBoxCoxWithMLE(lossValues)
print("\nMLE Box-Cox Results:")
print(
  "- Estimated Lambda: {:.4f}".format(mleResults["LambdaEstimate"])
)
print(
  "- Original Skewness: {:.4f}".format(mleResults["OriginalSkewness"])
)
print(
  "- Transformed Skewness: {:.4f}"
  .format(mleResults["TransformedSkewness"])
)
print(
  "- Skewness Reduction: {:.4f}".format(mleResults["SkewnessReduction"])
)