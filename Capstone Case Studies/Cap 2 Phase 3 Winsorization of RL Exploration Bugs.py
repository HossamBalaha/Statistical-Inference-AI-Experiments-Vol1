# Import the numpy module.
import numpy as np
# Import the scipy stats module for Winsorization.
from scipy.stats import mstats


# Define the function to apply Winsorization.
def ApplyWinsorization(
    rawScores, lowerLimit=0.10, upperLimit=0.10
):
  preprocessingResults = {}  # Initialize the results' dictionary.
  # Apply the Winsorization using scipy's mstats.
  winsorizedScores = mstats.winsorize(
    rawScores,
    limits=[lowerLimit, upperLimit]
  )
  # Store the original minimum value.
  preprocessingResults["OriginalMin"] = np.min(rawScores)
  # Store the Winsorized minimum value.
  preprocessingResults["WinsorizedMin"] = np.min(winsorizedScores)
  # Store the Winsorized scores.
  preprocessingResults["WinsorizedScores"] = np.array(winsorizedScores)
  return preprocessingResults  # Return the results' dictionary.


# Define explicit raw rewards from Table 6.2.
rlRewardsSAC = np.array(
  [175, 180, 178, 182, 176, 185, 179, 181, -450.0, -520.0]
)

# Apply Winsorization to the SAC scores to handle exploration bugs.
sacPreprocessed = ApplyWinsorization(
  rlRewardsSAC, lowerLimit=0.20, upperLimit=0.00
)

# Print the RL preprocessing results.
print("Case 2 - Phase 3: Winsorization of RL Exploration Bugs")
print(
  "- SAC Original Minimum: {:.2f}"
  .format(sacPreprocessed["OriginalMin"])
)
print(
  "- SAC Winsorized Minimum: {:.2f}"
  .format(sacPreprocessed["WinsorizedMin"])
)
print(
  "- SAC Winsorized Scores: {}"
  .format(sacPreprocessed["WinsorizedScores"])
)
