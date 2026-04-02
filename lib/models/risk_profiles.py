from enum import Enum


class RiskProfiles(str, Enum):
    very_low = "ALP-VL"
    low = "ALP-L"
    neutral = "ALP-N"
    high = "ALP-H"
    very_high = "ALP-VH"
