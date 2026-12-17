"""
A/B Testing & Causal Inference Toolkit

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standard_normal_cdf
import math
import numpy as np

def standard_normal_cdf(z):
    # TODO: return P(Z <= z) for a standard normal Z, supporting float or numpy array input
    f = np.vectorize(math.erf)
    phi = 0.5 * (1 + f(z / np.sqrt(2)))
    return phi

# Step 2 - standard_normal_ppf
import math

# Acklam inverse normal CDF coefficients
_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
       1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
       6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
       3.754408661907416e+00]

def _horner(coeffs, x):
    ans = 0
    for coef in coeffs:
        ans = ans * x + coef
    return ans

def standard_normal_ppf(p):
    """Return z such that Phi(z) = p for p in (0, 1)."""
    # TODO: implement a rational approximation to the inverse standard normal CDF
    p_low = 0.02425
    p_high = 1 - p_low 

    if p <= 0:
        return -math.inf
    elif p >= 1:
        return math.inf
    
    if p <= p_low:
        q = math.sqrt(-2 * math.log(p))
        z = _horner(_C, q) / _horner(_D + [1.0], q)
    elif p_low <= p <= p_high:
        q = p - 0.5
        r = q ** 2
        z = q * _horner(_A, r) / _horner(_B + [1.0], r)
    elif p >= p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        z = - _horner(_C, q) / _horner(_D + [1.0], q)

    return z

# Step 3 - pooled_proportion
def pooled_proportion(successes_a, total_a, successes_b, total_b):
    # TODO: Compute the pooled success proportion across two groups for the null of equal rates.
    return (successes_a + successes_b) / (total_a + total_b)

# Step 4 - pooled_standard_error
import math

def pooled_standard_error(pooled_p, total_a, total_b):
    """Standard error of the difference in two proportions under the pooled null."""
    # TODO: compute sqrt( p*(1-p) * (1/n_a + 1/n_b) ) using the pooled proportion.
    return math.sqrt(pooled_p * (1 - pooled_p) * (1 / total_a + 1 / total_b))

# Step 5 - two_proportion_z_statistic
def two_proportion_z_statistic(p_a, p_b, pooled_se):
    # TODO: return the z-statistic for a two-proportion test using p_b - p_a and pooled_se
    return (p_b - p_a) / pooled_se

# Step 6 - two_sided_p_value
def two_sided_p_value(z):
    # TODO: convert a z-statistic into a two-sided p-value under the standard normal
    return 2 * (1 - standard_normal_cdf(abs(z)))

# Step 7 - unpooled_standard_error
def unpooled_standard_error(successes_a, total_a, successes_b, total_b):
    # TODO: return the unpooled SE of the difference between two sample proportions.
    p_a = successes_a / total_a
    p_b = successes_b / total_b
    var_a = p_a * (1 - p_a) / total_a
    var_b = p_b * (1 - p_b) / total_b
    se_unpooled = math.sqrt(var_a + var_b)
    return se_unpooled

# Step 8 - confidence_interval_from_se
def confidence_interval_from_se(point_estimate, standard_error, confidence_level):
    # TODO: build a two-sided normal-approximation CI (lower, upper) from estimate and SE
    p = (1 + confidence_level) / 2
    z = standard_normal_ppf(p)
    margin = z * standard_error
    return (point_estimate - margin, point_estimate + margin)

# Step 9 - required_sample_size_per_variant
import math

def required_sample_size_per_variant(baseline_rate, minimum_detectable_effect, alpha, power):
    # TODO: return the minimum per-variant sample size for a two-proportion z-test at given alpha and power.
    p1 = baseline_rate
    p2 = p1 + minimum_detectable_effect
    p_average = (p1 + p2) / 2
    z_a = standard_normal_ppf(1 - alpha / 2)
    z_p = standard_normal_ppf(power)
    n = (z_a * math.sqrt(2 * p_average * (1 - p_average)) + z_p * math.sqrt(p1 * (1 - p1) + p2* (1 - p2))) ** 2 / minimum_detectable_effect ** 2
    return math.ceil(n)

# Step 10 - statistical_power
import math

def statistical_power(sample_size_per_variant, baseline_rate, effect_size, alpha):
    # TODO: return the power of a two-proportion z-test for the given design
    p1 = baseline_rate
    p2 = p1 + effect_size
    p_average = (p1 + p2) / 2
    n = sample_size_per_variant

    se0 = math.sqrt(2 * p_average * (1 - p_average) / n)
    se1 = math.sqrt( p1 * (1 - p1) / n + p2 * (1- p2) / n)
    z_a = standard_normal_ppf(1 - alpha / 2)
    power = standard_normal_cdf((abs(p2 - p1) - z_a * se0) / se1)
    
    return power

# Step 11 - chi_square_statistic
def chi_square_statistic(observed_counts, expected_counts):
    # TODO: return the Pearson chi-square statistic comparing observed to expected counts.
    observed_counts = np.asarray(observed_counts, dtype=float)
    expected_counts = np.asarray(expected_counts, dtype=float)

    return np.sum((observed_counts - expected_counts) ** 2 / expected_counts)

# Step 12 - sample_ratio_mismatch_check
import math
import numpy as np

def sample_ratio_mismatch_check(observed_counts, expected_ratios, alpha):
    # TODO: return dict with 'chi_square', 'p_value', 'srm_detected' for the two-group SRM test
    observed_counts = np.asarray(observed_counts, dtype=float)
    expected_ratios = np.asarray(expected_ratios, dtype=float)
    expected_counts = np.sum(observed_counts) * expected_ratios
    chi_square = chi_square_statistic(observed_counts, expected_counts)
    p_value = 2 * (1 - standard_normal_cdf(np.sqrt(chi_square)))
    srm_detected = p_value < alpha
    return {"chi_square": chi_square,
            "p_value": p_value,
            "srm_detected": srm_detected,
            }

# Step 13 - bonferroni_correction
import numpy as np

def bonferroni_correction(p_values, alpha):
    # TODO: return a boolean numpy array marking which p-values are significant after Bonferroni.
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    if m != 0:
        threshold = p_values <= alpha / m
        return threshold
    else:   
        edgecase = np.zeros(0, dtype=bool)
        return edgecase

# Step 14 - benjamini_hochberg_correction
import numpy as np

def benjamini_hochberg_correction(p_values, alpha):
    """Return a boolean array marking BH-significant hypotheses at level alpha."""
    # TODO: apply the Benjamini-Hochberg FDR procedure and return a mask in original order.
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    p_sort = np.argsort(p_values)
    sorted_p = p_values[p_sort]
    ranks = np.arange(1, m + 1)
    mask = ranks * alpha / m >= sorted_p
    if np.any(mask) == True:
        k = np.max(np.where(mask)[0])
    else:
        k = -1 # this marks nothing as significant in final_mask
    final_mask = np.zeros(m, dtype=bool)
    final_mask[p_sort[:k+1]] = True
    return final_mask

# Step 15 - group_mean_change
def group_mean_change(pre_outcomes, post_outcomes):
    # TODO: return mean(post_outcomes) - mean(pre_outcomes) as a float
    pre_outcomes = np.asarray(pre_outcomes, dtype=float)
    post_outcomes = np.asarray(post_outcomes, dtype=float)
    post_mean = np.mean(post_outcomes)
    pre_mean = np.mean(pre_outcomes)
    return float(post_mean - pre_mean)

# Step 16 - difference_in_differences_simple
def difference_in_differences_simple(treated_pre, treated_post, control_pre, control_post):
    # TODO: return treated group's pre->post change minus control group's pre->post change.
    treated_pre_mean = group_mean_change(treated_pre, treated_post)
    control_pre_mean = group_mean_change(control_pre, control_post)
    return treated_pre_mean - control_pre_mean

# Step 17 - build_did_design_matrix
def build_did_design_matrix(treatment_indicator, post_indicator):
    # TODO: return an (n, 4) matrix with columns [intercept, treatment, post, treatment*post].
    treatment_indicator = np.asarray(treatment_indicator, dtype=float)
    post_indicator = np.asarray(post_indicator, dtype=float)
    n = len(treatment_indicator)
    intercept_col = np.ones(n)
    interaction = intercept_col * treatment_indicator * post_indicator
    return np.column_stack([intercept_col, treatment_indicator, post_indicator, interaction])

# Step 18 - ols_normal_equations
def ols_normal_equations(design_matrix, outcomes):
    # TODO: Fit an OLS regression by solving the normal equations and return the coefficient vector.
    X = design_matrix
    y = outcomes
    A = X.T @ X
    b = X.T @ y
    beta = np.linalg.solve(A, b)
    return beta

# Step 19 - did_effect_from_regression
def did_effect_from_regression(treatment_indicator, post_indicator, outcomes):
    # TODO: fit DiD via OLS and return the interaction coefficient as a float.
    y = outcomes
    X = build_did_design_matrix(treatment_indicator, post_indicator)
    interaction_coef = ols_normal_equations(X, y)[3]
    return float(interaction_coef)

# Step 20 - fit_synthetic_control_weights
def fit_synthetic_control_weights(treated_pre, donor_pre, num_iterations=5000, learning_rate=0.01):
    # TODO: fit non-negative donor weights that sum to 1 so donor_pre @ w approximates treated_pre.
    theta = np.zeros(donor_pre.shape[1])
    
    for i in range(num_iterations):
        exp_w = np.exp(theta)
        w = exp_w / sum(exp_w)
        r = donor_pre @ w - treated_pre
        grad = (donor_pre.T @ r)
        g_theta = w * (grad - np.dot(w, grad))
        theta = theta - learning_rate * g_theta
    return w

# Step 21 - synthetic_control_effect
def synthetic_control_effect(treated_post, donor_post, weights):
    # TODO: build synthetic series, per-period gap, and average post-period effect
    treated_post =np.asarray(treated_post, dtype=float)
    donor_post = np.asarray(donor_post, dtype=float)
    synthetic = np.dot(donor_post, weights)
    gap = treated_post - synthetic
    average_effect = np.mean(gap)

    return {"synthetic": synthetic,
            "gap": gap,
            "average_effect": average_effect}

# Step 22 - ship_decision
def ship_decision(primary_result, guardrail_results):
    # TODO: Combine primary and guardrail outcomes into a ship/no-ship decision dict.
    effect = primary_result["effect"]
    p_value = primary_result["p_value"]
    alpha = primary_result["alpha"]
    
    if p_value >= alpha:
        return {"ship": False,
                "reason": "primary metric not significant",
                }
    elif effect <= 0:
        return {"ship": False,
                "reason": "primary metric effect not positive",
                }
    else:
        for i, g in enumerate(guardrail_results):
            significant = g["p_value"] < g["alpha"]
            if g["harm_direction"] == "negative":
                harmed = g["effect"] < 0
            elif g["harm_direction"] == "positive":
                harmed = g["effect"] > 0
            if significant and harmed:
                return {"ship": False,
                        "reason": f'guardrail {i} harmed',
                        }
    return {"ship": True,
            "reason": "ship",
            }

