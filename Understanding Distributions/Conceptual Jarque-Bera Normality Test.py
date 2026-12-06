def CalculateJarqueBeraConceptually(data):
  # Import the required modules.
  import numpy as np
  from scipy import stats
  results = {}  # Initialize the Jarque-Bera results dictionary.
  results["SampleSize"] = len(data)  # Store the sample size.
  # Check if sample size is appropriate for Jarque-Bera test.
  if (len(data) < 30):
    results["Recommended"] = False  # Set the test as not recommended.
    # Set the reason.
    results["Reason"] = (
      "Sample size should be at least 30 for Jarque-Bera test"
    )
    return results  # Return the results.
  results["Recommended"] = True  # Set the test as recommended.
  # Calculate the skewness (biased estimator for JB formula).
  n = len(data)
  meanValue = np.mean(data)
  m2 = np.mean((data - meanValue) ** 2)  # Biased variance.
  m3 = np.mean((data - meanValue) ** 3)
  m4 = np.mean((data - meanValue) ** 4)
  skewValue = m3 / (m2 ** 1.5)  # Skewness.
  kurtValue = m4 / (m2 ** 2) - 3  # Excess kurtosis.
  # Store the moments.
  results["Skewness"] = skewValue
  results["Kurtosis"] = kurtValue
  # Calculate the Jarque-Bera statistic manually.
  manualJBStatistic = (n / 6) * (skewValue ** 2 + (kurtValue ** 2) / 4)
  results["ManualStatistic"] = manualJBStatistic
  # Perform the actual Jarque-Bera test using scipy.
  jbStatistic, jbPValue = stats.jarque_bera(data)
  # Store the test statistic and p-value.
  results["TestStatistic"] = jbStatistic
  results["PValue"] = jbPValue
  isNormal = jbPValue > 0.05  # Determine if data is normal.
  results["IsNormal"] = isNormal
  return results  # Return the Jarque-Bera results.


# Define the example data.
exampleData = [
  0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84,
  0.81, 0.85, 0.80, 0.83, 0.82, 0.79, 0.86, 0.81, 0.84, 0.83,
  0.80, 0.82, 0.84, 0.81, 0.85, 0.80, 0.83, 0.82, 0.79, 0.86,
  0.81, 0.84, 0.83, 0.80, 0.82, 0.84, 0.81, 0.85, 0.80, 0.83
]

# Calculate Jarque-Bera test conceptually.
results = CalculateJarqueBeraConceptually(exampleData)
# Print the Jarque-Bera results.
print("Jarque-Bera Test Results:")
print("- Sample Size", results["SampleSize"])
print("- Recommended", results["Recommended"])
if (results["Recommended"]):
  # Print the test results.
  print("- Skewness", round(results["Skewness"], 4))
  print("- Kurtosis", round(results["Kurtosis"], 4))
  print("- Test Statistic", round(results["TestStatistic"], 4))
  print("- Manual Statistic", round(results["ManualStatistic"], 4))
  print("- P-Value", round(results["PValue"], 4))
  print("- Is Normal", results["IsNormal"])
else:
  # Print the reason.
  print("- Reason", results["Reason"])
