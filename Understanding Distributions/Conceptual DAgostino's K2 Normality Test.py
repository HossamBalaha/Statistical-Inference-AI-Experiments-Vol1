def CalculateDAgostinoK2Conceptually(data):
  # Import the required modules.
  import numpy as np
  from scipy import stats
  results = {}  # Initialize the D'Agostino results dictionary.
  results["SampleSize"] = len(data)  # Store the sample size.
  # Check if sample size is appropriate for D'Agostino's test.
  if (len(data) < 20):
    results["Recommended"] = False  # Set the test as not recommended.
    results["Reason"] = (
      "Sample size should be at least 20 for D'Agostino's K2 test"
    )  # Set the reason.
    return results  # Return the results.
  results["Recommended"] = True  # Set the test as recommended.
  skewValue = stats.skew(data)  # Calculate the skewness.
  results["Skewness"] = skewValue  # Store the skewness.
  # Calculate the kurtosis.
  kurtValue = stats.kurtosis(data, fisher=True)
  results["Kurtosis"] = kurtValue  # Store the kurtosis.
  # Perform the actual D'Agostino's K2 test using scipy.
  dagostinoStatistic, dagostinoPValue = stats.normaltest(data)
  # Store the test statistic.
  results["TestStatistic"] = dagostinoStatistic
  results["PValue"] = dagostinoPValue  # Store the p-value.
  isNormal = dagostinoPValue > 0.05  # Determine if data is normal.
  results["IsNormal"] = isNormal  # Store the normality assessment.
  return results  # Return the D'Agostino results.


# Define the example data.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84,
  0.81, 0.85, 0.80, 0.83, 0.82, 0.79, 0.86, 0.81, 0.84, 0.83,
  0.80, 0.82, 0.84, 0.81, 0.85, 0.80, 0.83, 0.82, 0.79, 0.86,
  0.81, 0.84, 0.83, 0.80, 0.82, 0.84, 0.81, 0.85, 0.80, 0.83
]

# Calculate D'Agostino's K2 test conceptually.
results = CalculateDAgostinoK2Conceptually(exampleData)
print("Test Results:")
print("- Sample Size:", results["SampleSize"])
print("- Recommended:", results["Recommended"])
if (results["Recommended"]):
  # Print the test results.
  print("- Skewness:", round(results["Skewness"], 3))
  print("- Kurtosis:", round(results["Kurtosis"], 3))
  print("- Test Statistic:", round(results["TestStatistic"], 3))
  print("- P-Value:", round(results["PValue"], 4))
  print("- Is Normal:", results["IsNormal"])
else:
  print("- Reason:", results["Reason"])
