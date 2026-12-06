# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {}  # Initialize the results' dictionary.
  shapiroPValues = []  # A list to store the Shapiro-Wilk p-values.
  # Iterate through each raw group to test normality.
  for groupName, scores in rawGroups.items():
    # Compute the Shapiro-Wilk test statistic and p-value.
    stat, pValue = shapiro(scores)
    shapiroPValues.append(pValue)  # Store the p-value in the list.
    # Store the individual Shapiro-Wilk p-value.
    validationResults[f"{groupName}_Shapiro_p"] = pValue
  # Determine if all normality assumptions are met.
  normalityMet = all((p > 0.05) for p in shapiroPValues)
  # Store the overall readiness flag for Welch's ANOVA.
  validationResults["ReadyForWelchANOVA"] = normalityMet
  return validationResults  # Return the results' dictionary.


# Define explicit raw perplexity scores from Table 6.3.
basePpl = [95, 102, 98, 105, 99, 101, 97, 104, 100, 110]
instructPpl = [35, 38, 36, 40, 37, 39, 35, 42, 38, 36]
prexPpl = [22, 25, 24, 26, 23, 25, 24, 27, 15000.0, 22000.0]

# Group the raw perplexity scores for validation.
rawGroups = {
  "Base"    : basePpl,
  "Instruct": instructPpl,
  "LLM"     : prexPpl
}
# Validate the parametric assumptions.
validationResultsPhase2 = ValidateParametricAssumptions(rawGroups)

# Print the validation results.
print("Case 3 - Phase 2: Raw Data Parametric Assumption Validation")
print(
  "- Base Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["Base_Shapiro_p"])
)
print(
  "- Instruct Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["Instruct_Shapiro_p"])
)
print(
  "- LLM Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["LLM_Shapiro_p"])
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase2["ReadyForWelchANOVA"])
)
