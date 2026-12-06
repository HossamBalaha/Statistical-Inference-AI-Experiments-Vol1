def CalculateKolmogorovSmirnovConceptually(
    data, theoreticalDistribution="norm"
):
  import numpy as np
  from scipy import stats
  ksResults = {}  # Initialize the Kolmogorov-Smirnov results dictionary.
  ksResults["SampleSize"] = len(data)  # Store the sample size.
  # Store the theoretical distribution.
  ksResults["TheoreticalDistribution"] = theoreticalDistribution
  # Perform the actual Kolmogorov-Smirnov test using scipy.
  if (theoreticalDistribution == "norm"):
    # Estimate the mean and standard deviation from the data.
    meanVal = np.mean(data)
    stdVal = np.std(data, ddof=1)
    # Standardize so the comparison is against the fitted normal, not N(0,1).
    standardizedData = (np.asarray(data) - meanVal) / stdVal
    # KS on standardized data (Lilliefors caveat for estimated parameters).
    ksStatistic, ksPValue = stats.kstest(standardizedData, "norm")
  else:
    # Perform the one-sample KS test against specified distribution.
    ksStatistic, ksPValue = stats.kstest(data, theoreticalDistribution)
  ksResults["TestStatistic"] = ksStatistic  # Store the test statistic.
  ksResults["PValue"] = ksPValue  # Store the p-value.
  # Determine if data fits the theoretical distribution.
  fitsDistribution = ksPValue > 0.05
  # Store the fit assessment.
  ksResults["FitsDistribution"] = fitsDistribution
  return ksResults  # Return the Kolmogorov-Smirnov results.


# Define the example data.
exampleData = [0.82, 0.85, 0.81, 0.84, 0.83, 0.79, 0.86, 0.80, 0.82, 0.84]

# Calculate Kolmogorov-Smirnov test conceptually.
ksResults = CalculateKolmogorovSmirnovConceptually(
  exampleData,
  theoreticalDistribution="norm"
)
# Print the Kolmogorov-Smirnov results.
print("Kolmogorov-Smirnov Test Results:")
print("- Sample Size:", ksResults["SampleSize"])
print("- Theoretical Distribution:", ksResults["TheoreticalDistribution"])
print("- Test Statistic:", round(ksResults["TestStatistic"], 4))
print("- P-Value:", round(ksResults["PValue"], 4))
print("- Fits Distribution:", ksResults["FitsDistribution"])
