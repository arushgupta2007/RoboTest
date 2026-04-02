from pydantic import BaseModel, Field, model_validator


class StaticMetrics(BaseModel):
    total_return: float
    annualized_returns: float
    max_drawdown: float
    sharpe_ratio: float
    skewness: float
    kurtosis: float
