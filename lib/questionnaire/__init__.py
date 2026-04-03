from typing import Dict
from lib.models.risk_profiles import RiskProfiles


def calculate_portfolio_weights(
    investment_horizon_years: int,
    primary_goal: str,
    risk_appetite_drawdown: int,
    age: int,
) -> Dict[RiskProfiles, float]:
    """
    Calculate portfolio weights based on questionnaire answers.

    Parameters:
    -----------
    investment_horizon_years : int
        Investment horizon in years (e.g., 1-3, 3-5, 5-10, 10+)
    primary_goal : str
        Primary investment goal: "Capital Preservation", "Income Generation", "Balanced Growth", "Aggressive Growth", "Maximum Returns"
    risk_appetite_drawdown : int
        Self-assessed tolerance for drawdown as percentage (e.g., 5, 10, 15, 20, 25+)
    age : int
        Age of the investor

    Returns:
    --------
    Dict[RiskProfiles, float]
        Dictionary mapping each risk profile to its weight (should sum to 1.0)
    """
    # Initialize scores for each category (0-100 scale)
    # Horizon score (40% weight)
    if investment_horizon_years >= 10:
        horizon_score = 100
    elif investment_horizon_years >= 5:
        horizon_score = 60
    elif investment_horizon_years >= 3:
        horizon_score = 30
    else:  # 1-3 years
        horizon_score = 10

    # Goal score (30% weight)
    goal_scores = {
        "Capital Preservation": 0,
        "Income Generation": 20,
        "Balanced Growth": 50,
        "Aggressive Growth": 80,
        "Maximum Returns": 100,
    }
    goal_score = goal_scores.get(primary_goal, 50)

    # Risk appetite score (20% weight)
    # Tolerance for drawdown - higher tolerance = higher score
    if risk_appetite_drawdown >= 25:
        risk_score = 100
    elif risk_appetite_drawdown >= 15:
        risk_score = 70
    elif risk_appetite_drawdown >= 10:
        risk_score = 40
    elif risk_appetite_drawdown >= 5:
        risk_score = 15
    else:
        risk_score = 0

    # Age score (10% weight) - younger = higher score (more risk capacity)
    if age < 30:
        age_score = 100
    elif age < 40:
        age_score = 80
    elif age < 50:
        age_score = 50
    elif age < 60:
        age_score = 25
    else:  # 60+
        age_score = 0

    # Calculate final risk score (0-100)
    final_score = (
        horizon_score * 0.4 + goal_score * 0.3 + risk_score * 0.2 + age_score * 0.1
    )

    # Map final score to portfolio weights
    # Score ranges and corresponding weight distributions:
    # 0-20: Mostly VL, some L
    # 21-40: Mix of VL, L, N
    # 41-60: Mix of L, N, H
    # 61-80: Mix of N, H, VH
    # 81-100: Mostly VH, some H

    weights = {
        RiskProfiles.very_low: 0.0,
        RiskProfiles.low: 0.0,
        RiskProfiles.neutral: 0.0,
        RiskProfiles.high: 0.0,
        RiskProfiles.very_high: 0.0,
    }

    if final_score <= 20:
        # Very Low risk profile
        weights[RiskProfiles.very_low] = 0.6
        weights[RiskProfiles.low] = 0.4
    elif final_score <= 40:
        # Low to Neutral
        weights[RiskProfiles.very_low] = 0.2
        weights[RiskProfiles.low] = 0.5
        weights[RiskProfiles.neutral] = 0.3
    elif final_score <= 60:
        # Neutral to Moderate
        weights[RiskProfiles.low] = 0.3
        weights[RiskProfiles.neutral] = 0.5
        weights[RiskProfiles.high] = 0.2
    elif final_score <= 80:
        # High risk profile
        weights[RiskProfiles.neutral] = 0.2
        weights[RiskProfiles.high] = 0.6
        weights[RiskProfiles.very_high] = 0.2
    else:
        # Very High risk profile (81-100)
        weights[RiskProfiles.high] = 0.3
        weights[RiskProfiles.very_high] = 0.7

    return weights
