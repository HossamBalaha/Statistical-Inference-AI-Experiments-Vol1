# Import the scipy stats module for normality testing.
from scipy.stats import shapiro


# Define the function to validate parametric assumptions.
def ValidateParametricAssumptions(rawGroups):
  validationResults = {}  # Initialize the results' dictionary.
  # Initialize a list to store the Shapiro-Wilk p-values.
  shapiroPValues = []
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


# Define explicit raw rewards from Table 6.2.
rlRewardsPPO = [140, 155, 148, 160, 152, 145, 158, 150, 147, 162]
rlRewardsSAC = [175, 180, 178, 182, 176, 185, 179, 181, -450.0, -520.0]

# Group the raw scores for validation.
rawGroups = {"PPO": rlRewardsPPO, "SAC": rlRewardsSAC}
# Validate the parametric assumptions.
validationResultsPhase2 = ValidateParametricAssumptions(rawGroups)

# Print the validation results.
print("Case 2 - Phase 2: Raw Data Parametric Assumption Validation")
print(
  "- PPO Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["PPO_Shapiro_p"])
)
print(
  "- SAC Shapiro-Wilk p-value: {:.4f}"
  .format(validationResultsPhase2["SAC_Shapiro_p"])
)
print(
  "- Ready for Welchs ANOVA: {}"
  .format(validationResultsPhase2["ReadyForWelchANOVA"])
)
