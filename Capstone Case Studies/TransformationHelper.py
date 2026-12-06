import numpy as np
from scipy import stats
from scipy.stats import boxcox, yeojohnson


class TransformationHelper(object):
  """
  Unified interface for applying transformations to meet
  parametric assumptions. Supports variance stabilization,
  skewness correction, and boundary handling.
  """

  def LogTransform(self, data, axis=None, addConstant=0.0):
    """Apply log transformation with optional constant for non-positive values."""
    data = np.asarray(data)
    if (addConstant > 0):
      transformedData = np.log(data + addConstant)
    else:
      transformedData = np.log(data)
    return transformedData

  def SqrtTransform(self, data, axis=None):
    """Apply square-root transformation for variance stabilization."""
    data = np.asarray(data)
    return np.sqrt(data)

  def BoxCoxTransform(self, data, axis=None, lmbda=None):
    """Apply Box-Cox transformation with optional lambda parameter."""
    data = np.asarray(data)
    if (lmbda is None):
      # Estimate global lambda from flattened data if axis is specified.
      if (axis is not None):
        _, lmbda = boxcox(data.flatten())
      else:
        transformedData, lmbda = boxcox(data)
        return transformedData, lmbda

    # Apply transformation with fixed lambda (vectorized for N-D arrays).
    if (lmbda != 0):
      transformedData = (data ** lmbda - 1) / lmbda
    else:
      transformedData = np.log(data)
    return transformedData, lmbda

  def YeoJohnsonTransform(self, data, axis=None, lmbda=None):
    """Apply Yeo-Johnson transformation handling zero/negative values."""
    data = np.asarray(data)
    if (lmbda is None):
      # Estimate global lambda from flattened data if axis is specified.
      if (axis is not None):
        _, lmbda = yeojohnson(data.flatten())
      else:
        transformedData, lmbda = yeojohnson(data)
        return transformedData, lmbda

    # Apply with fixed lambda using vectorized piecewise formula.
    transformedData = np.zeros_like(data, dtype=float)
    # Handle non-negative values.
    nonNegativeMask = data >= 0
    if (np.any(nonNegativeMask)):
      if (lmbda != 0):
        transformedData[nonNegativeMask] = (
            ((data[nonNegativeMask] + 1) ** lmbda - 1) / lmbda
        )
      else:
        transformedData[nonNegativeMask] = np.log(
          data[nonNegativeMask] + 1
        )
    # Handle negative values.
    negativeMask = data < 0
    if (np.any(negativeMask)):
      if (lmbda != 2):
        transformedData[negativeMask] = -(
            (-data[negativeMask] + 1) ** (2 - lmbda) - 1
        ) / (2 - lmbda)
      else:
        transformedData[negativeMask] = -np.log(
          -data[negativeMask] + 1
        )
    return transformedData, lmbda

  def ArcsineSqrtTransform(self, data, axis=None):
    """Apply arcsine square-root transformation for proportion metrics."""
    data = np.asarray(data)
    # Validate bounds.
    if (np.any(data < 0) or np.any(data > 1)):
      return np.full_like(data, np.nan)
    return np.arcsin(np.sqrt(data))

  def FishersZTransform(self, correlations, axis=None):
    """Apply Fisher's z-transformation for correlation coefficients."""
    correlations = np.asarray(correlations)
    # Validate correlation range.
    if (np.any(correlations <= -1) or np.any(correlations >= 1)):
      return np.full_like(correlations, np.nan)
    return 0.5 * np.log((1 + correlations) / (1 - correlations))

  def InverseFishersZTransform(self, zValues, axis=None):
    """Apply inverse Fisher's z-transformation to return to correlation scale."""
    zValues = np.asarray(zValues)
    return np.tanh(zValues)

  def AnscombeTransform(self, counts, axis=None):
    """Apply Anscombe transformation for Poisson-distributed count data."""
    counts = np.asarray(counts)
    if (np.any(counts < 0)):
      return np.full_like(counts, np.nan)
    return 2 * np.sqrt(counts + 3 / 8)

  def FreemanTukeyTransform(self, successes, trials, axis=None):
    """Apply Freeman-Tukey transformation for binomial proportions."""
    successes = np.asarray(successes)
    trials = np.asarray(trials)
    # Validate inputs.
    if (
        np.any(successes < 0) or
        np.any(successes > trials) or
        np.any(trials <= 0)
    ):
      return np.full_like(successes, np.nan, dtype=float)
    term1 = np.arcsin(np.sqrt(successes / (trials + 1)))
    term2 = np.arcsin(np.sqrt((successes + 1) / (trials + 1)))
    return term1 + term2

  def TukeyLadderTransform(self, data, power, axis=None):
    """Apply Tukey's ladder of powers transformation."""
    data = np.asarray(data)
    if (power <= 0 and np.any(data <= 0)):
      return np.full_like(data, np.nan)
    if (power != 0):
      return data ** power
    else:
      return np.log(data)

  def ProfileLikelihoodCI(
      self, data,
      alpha=0.05,
      lambdaGrid=None
  ):
    """Compute profile likelihood confidence interval for Box-Cox lambda. Returns optimal lambda and confidence bounds."""
    data = np.asarray(data)
    if (np.any(data <= 0)):
      return np.nan, np.nan, np.nan
    if (lambdaGrid is None):
      lambdaGrid = np.linspace(-2, 2, 400)
    # Compute log-likelihood for each lambda.
    logLikelihoods = []
    for lmbda in lambdaGrid:
      if (lmbda != 0):
        transformed = (data ** lmbda - 1) / lmbda
      else:
        transformed = np.log(data)
      n = len(transformed)
      logDetJacobian = (lmbda - 1) * np.sum(np.log(data))
      logVar = np.log(np.var(transformed, ddof=1))
      logLik = -n / 2 * logVar + logDetJacobian
      logLikelihoods.append(logLik)
    logLikelihoods = np.array(logLikelihoods)
    # Find optimal lambda.
    optimalIdx = np.argmax(logLikelihoods)
    optimalLambda = lambdaGrid[optimalIdx]
    maxLogLik = logLikelihoods[optimalIdx]
    # Compute confidence interval threshold.
    threshold = maxLogLik - 0.5 * stats.chi2.ppf(1 - alpha, df=1)
    # Find CI bounds.
    ciMask = logLikelihoods >= threshold
    if (np.any(ciMask)):
      ciLambdas = lambdaGrid[ciMask]
      lowerLambda = np.min(ciLambdas)
      upperLambda = np.max(ciLambdas)
    else:
      lowerLambda = np.nan
      upperLambda = np.nan
    return optimalLambda, lowerLambda, upperLambda

  def InverseLogTransform(self, transformedData, axis=None):
    """Apply inverse log transformation (exponential) to return to original scale."""
    transformedData = np.asarray(transformedData)
    return np.exp(transformedData)

  def RankIntTransform(self, data, axis=None):
    """Apply rank-based inverse normal transformation."""
    data = np.asarray(data)
    # Compute ranks using the average method for ties.
    ranks = stats.rankdata(data, method="average")
    # Convert ranks to cumulative probabilities.
    sampleSize = len(data)
    probabilities = (ranks - 0.5) / sampleSize
    # Apply the inverse normal CDF (probit function).
    transformedData = stats.norm.ppf(probabilities)
    # Return the transformed data.
    return transformedData

  def DeltaMethodSE(
      self, transformedMean, transformedSE,
      transformType="log", lmbda=None
  ):
    """Approximate standard error on original scale using delta method."""
    # Check if the transformation type is log.
    if (transformType == "log"):
      # Calculate the derivative for the log inverse (exp).
      derivative = np.exp(transformedMean)
    # Check if the transformation type is sqrt.
    elif (transformType == "sqrt"):
      # Calculate the derivative for the sqrt inverse (y^2).
      derivative = 2 * transformedMean
    # Check if the transformation type is yeo-johnson.
    elif (transformType == "yeo-johnson"):
      # Require lambda for Yeo-Johnson derivative calculation.
      if (lmbda is None):
        raise ValueError("Lambda required for Yeo-Johnson delta method.")
      # Calculate derivative for non-negative transformed mean.
      if (transformedMean >= 0):
        if (lmbda != 0):
          derivative = (lmbda * transformedMean + 1) ** (1.0 / lmbda - 1)
        else:
          derivative = np.exp(transformedMean)
      # Calculate derivative for negative transformed mean.
      else:
        if (lmbda != 2):
          derivative = (
              (-(2 - lmbda) * transformedMean + 1)
              ** (1.0 / (2 - lmbda) - 1)
          )
        else:
          derivative = np.exp(-transformedMean)
    else:
      # Set derivative to 1.0 for identity transformation.
      derivative = 1.0
    # Apply the delta method approximation.
    originalSE = abs(derivative) * transformedSE
    # Return the approximate original standard error.
    return originalSE

  def ValidateTransformationEffectiveness(
      self, originalData, transformedData, axis=None
  ):
    """Assess transformation effectiveness by comparing skewness and kurtosis. Returns dictionary with pre/post diagnostics."""
    originalData = np.asarray(originalData)
    transformedData = np.asarray(transformedData)
    diagnostics = {}
    # Calculate original skewness and kurtosis.
    diagnostics["OriginalSkewness"] = stats.skew(originalData, axis=axis)
    diagnostics["OriginalKurtosis"] = stats.kurtosis(
      originalData, axis=axis, fisher=True
    )
    # Calculate transformed skewness and kurtosis.
    diagnostics["TransformedSkewness"] = stats.skew(
      transformedData, axis=axis
    )
    diagnostics["TransformedKurtosis"] = stats.kurtosis(
      transformedData, axis=axis, fisher=True
    )
    # Calculate skewness reduction.
    diagnostics["SkewnessReduction"] = (
        diagnostics["OriginalSkewness"] -
        diagnostics["TransformedSkewness"]
    )
    # Assess normality improvement.
    diagnostics["NormalityImproved"] = (
        abs(diagnostics["TransformedSkewness"]) <
        abs(diagnostics["OriginalSkewness"])
    )
    return diagnostics
