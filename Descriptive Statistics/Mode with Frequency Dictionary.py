def CalculateModeManually(observations):
  frequencyDict = {}  # Initialize the frequency dictionary.
  # Count the frequency of each observation.
  for observation in observations:
    # Check if observation exists in dictionary.
    if (observation in frequencyDict):
      frequencyDict[observation] += 1  # Increment the frequency.
    else:
      frequencyDict[observation] = 1  # Initialize the frequency.
  # Find the maximum frequency.
  maxFrequency = max(frequencyDict.values())
  # Find all values with maximum frequency.
  modes = [
    key for key, value in frequencyDict.items()
    if (value == maxFrequency)
  ]
  # Return the calculation details.
  return {
    "FrequencyDict": frequencyDict,
    "MaxFrequency" : maxFrequency,
    "Modes"        : modes,
    "IsUnimodal"   : len(modes) == 1
  }


# Define the example discrete observations.
discreteObservations = [
  1, 2, 2, 3, 2, 4, 3, 2, 1, 2, 3, 4, 2, 1, 2, 3, 2,
  4, 3, 2, 1, 2, 3, 2, 4, 3, 2, 1, 2, 3, 2, 4, 3, 2,
  1, 2, 3, 2, 4, 3, 2, 1, 2, 3, 2, 4, 3, 2, 1, 2, 3,
]
# Calculate the mode manually.
modeResult = CalculateModeManually(discreteObservations)
for key, value in modeResult.items():
  print(f"{key}: {value}")  # Print the results.

import numpy as np

# Verify using numpy for integer data.
numpyMode = np.argmax(np.bincount(discreteObservations))
print(f"Numpy Verification: {numpyMode}")
