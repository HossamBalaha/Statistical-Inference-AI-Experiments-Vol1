import numpy as np
from scipy import stats


def ApplyInverseNormalTransformationManually(observations):
  # Convert the input observations to a numpy array.
  dataArray = np.asarray(observations)
  sampleSize = len(dataArray)  # Determine the sample size.
  # Compute the ranks using the average method for ties.
  ranks = stats.rankdata(dataArray, method="average")
  # Convert the ranks to cumulative probabilities.
  probabilities = (ranks - 0.5) / sampleSize
  # Apply the inverse normal CDF (probit function).
  transformedData = stats.norm.ppf(probabilities)
  # Verify normality post-transformation by calculating skewness.
  postSkewness = stats.skew(transformedData)
  # Calculate the excess kurtosis post-transformation.
  postExcessKurtosis = stats.kurtosis(transformedData, fisher=True)
  calculationResults = {}  # Initialize the results' dictionary.
  # Store the original data as a list.
  calculationResults["OriginalData"] = dataArray.tolist()
  # Store the computed ranks as a list.
  calculationResults["Ranks"] = ranks.tolist()
  # Store the cumulative probabilities as a list.
  calculationResults["Probabilities"] = probabilities.tolist()
  # Store the transformed data as a list.
  calculationResults["TransformedData"] = transformedData.tolist()
  # Store the post-transformation skewness.
  calculationResults["PostSkewness"] = postSkewness
  # Store the post-transformation excess kurtosis.
  calculationResults["PostExcessKurtosis"] = postExcessKurtosis
  return calculationResults  # Return the results' dictionary.


# Define the example skewed accuracy values.
skewedData = [
  0.79, 0.80, 0.81, 0.82, 0.82,
  0.83, 0.84, 0.85, 0.86, 0.95
]

# Apply the inverse normal transformation manually.
results = ApplyInverseNormalTransformationManually(skewedData)

print("Inverse Normal Transformation Results:")
print("- Original Skewness: {:.4f}".format(stats.skew(skewedData)))
print(
  "- Post-Transformation Skewness: {:.4f}"
  .format(results["PostSkewness"])
)
print(
  "- Post-Transformation Excess Kurtosis: {:.4f}"
  .format(results["PostExcessKurtosis"])
)
print(
  "- Transformed Values:",
  [round(x, 4) for x in results["TransformedData"]]
)
