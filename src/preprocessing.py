"""Data preprocessing, quality auditing, and leakage-safe pipeline utilities.

Implements the approved preprocessing specification for the HCL Sales
Intelligence & Revenue Forecasting project without modifying the original raw
CSV file:

1. Read-only raw data loading with SHA-256 integrity verification.
2. Exact duplicate removal with full traceability on ``deal_id``.
3. Verified categorical text standardization (preserving the ``BFSI`` acronym).
4. Currency-text parsing for ``deal_amount_quoted`` without unsupported FX
   conversion; original numeric scale is preserved and format counts are logged.
5. Delimiter-aware date parsing using only verified unambiguous rules;
   ambiguous ``DD-DD-YYYY`` / ``DD/DD/YYYY`` dates (both parts <= 12) are kept
   unresolved (``NaT``) and exported to ``outputs/metrics/ambiguous_dates_audit.csv``.
6. Negative impossible values in ``deal_amount_quoted``,
   ``company_size_employees``, and ``sales_cycle_days`` are replaced with
   ``NaN`` (rows preserved); positive fractional counts in employee count and
   sales cycle days are rounded to the nearest integer.
7. High-value outliers in ``deal_amount_quoted`` and ``company_size_employees``
   are NOT capped or rescaled; audit-only IQR outlier flags are attached.
8. Inconsistent ``Won``/``Lost`` revenue records are retained unmodified with
   an audit-only flag excluded from all model features.
9. Missing values remain ``NaN`` in ``data/processed/sales_deals_cleaned.csv``;
   imputation and scaling happen strictly inside train-fitted scikit-learn
   pipelines to prevent data leakage.
10. Explicit feature-exclusion and prediction-time availability assessments
    guard against target and post-outcome leakage.

Run directly to generate processed outputs and validation reports:

    python -m src.preprocessing
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

# ---------------------------------------------------------------------------
# Verified categorical mappings & domain reference sets
# ---------------------------------------------------------------------------

INDUSTRY_MAP: dict[str, str] = {
    "bfsi": "BFSI",
    "education": "Education",
    "healthcare": "Healthcare",
    "manufacturing": "Manufacturing",
    "retail": "Retail",
    "technology": "Technology",
}

COMPETITOR_MAP: dict[str, str] = {
    "yes": "Yes",
    "no": "No",
}

LEAD_SOURCE_TYPO_MAP: dict[str, str] = {
    "Outboud": "Outbound",
    "Referal": "Referral",
}

CANONICAL_CATEGORIES: dict[str, set[str]] = {
    "industry": {"BFSI", "Education", "Healthcare", "Manufacturing", "Retail", "Technology"},
    "competitor_involved": {"Yes", "No"},
    "lead_source": {"Event", "Inbound", "Outbound", "Partner", "Referral"},
    "deal_stage": {"Closed", "Negotiation", "Proposal", "Prospecting", "Qualification"},
    "region": {"APAC", "Europe", "LATAM", "MEA", "North America"},
    "product_category": {"Hardware", "Services", "Software", "Subscription"},
    "renewal_flag": {"No", "Yes"},
    "quarter": {"Q1", "Q2", "Q3", "Q4"},
    "deal_won": {"Lost", "Won"},
}

# ---------------------------------------------------------------------------
# Explicit feature exclusions & prediction-time leakage assessment
# ---------------------------------------------------------------------------

IDENTIFIER_COLUMNS: tuple[str, ...] = ("deal_id", "sales_rep_id")

AUDIT_ONLY_COLUMNS: tuple[str, ...] = (
    "date_of_deal_creation",
    "date_of_deal_creation_parsed",
    "deal_amount_raw_format",
    "flag_date_ambiguous",
    "flag_deal_amount_was_negative",
    "flag_deal_amount_iqr_outlier",
    "flag_company_size_was_negative",
    "flag_company_size_was_fractional",
    "flag_company_size_iqr_outlier",
    "flag_sales_cycle_was_negative",
    "flag_sales_cycle_was_fractional",
    "flag_revenue_outcome_inconsistent",
)

# Columns raising real-world post-outcome / end-of-cycle availability concerns
POST_OUTCOME_RISK_COLUMNS: tuple[str, ...] = (
    "deal_stage",
    "sales_cycle_days",
    "customer_satisfaction_score",
)

FEATURE_AVAILABILITY_ASSESSMENT: dict[str, dict[str, str]] = {
    "deal_stage": {
        "risk_level": "high",
        "strict_pre_outcome_action": "exclude",
        "rationale": (
            "Includes 'Closed' stage, which in real-world CRM pipelines reflects "
            "end-of-cycle/outcome status and would not be known at early-pipeline "
            "scoring time (even though synthetic win rates across stages here are "
            "nearly uniform at ~42.6%-44.6%)."
        ),
    },
    "sales_cycle_days": {
        "risk_level": "high",
        "strict_pre_outcome_action": "exclude",
        "rationale": (
            "Total days from creation to close is only finalized once a deal closes "
            "(post-outcome). Production pre-close models should substitute "
            "elapsed days open as of the scoring snapshot."
        ),
    },
    "customer_satisfaction_score": {
        "risk_level": "high",
        "strict_pre_outcome_action": "exclude",
        "rationale": (
            "Post-transaction CSAT surveys are post-outcome. Historical account "
            "CSAT could legitimately exist for renewal deals only, but this dataset "
            "populates the score on non-renewal deals as well."
        ),
    },
    "discount_offered_percent": {
        "risk_level": "moderate_conditional",
        "strict_pre_outcome_action": "retain_with_caveat",
        "rationale": (
            "Offered discount is generally known during Proposal/Negotiation "
            "before outcome, though final approved discount can change at close. "
            "Retained for quote/proposal-stage scoring with explicit caveat; drop "
            "if scoring strictly at lead creation before pricing."
        ),
    },
}

# Pre-compiled date regexes
_RE_ISO_DASH = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_ISO_SLASH = re.compile(r"^\d{4}/\d{2}/\d{2}$")
_RE_DD_MM_DASH = re.compile(r"^(\d{2})-(\d{2})-(\d{4})$")
_RE_DD_MM_SLASH = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_RE_NAMED_MONTH = re.compile(r"^\d{2} [A-Za-z]{3} \d{4}$")


# ---------------------------------------------------------------------------
# Integrity & loading helpers
# ---------------------------------------------------------------------------

def compute_sha256(file_path: Path) -> str:
    """Compute uppercase hexadecimal SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_raw_data(file_path: Path | None = None) -> pd.DataFrame:
    """Load the raw CSV without altering the original file.

    Args:
        file_path: Path to the raw CSV file. Defaults to ``config.RAW_DATA_FILE``.

    Returns:
        Raw DataFrame loaded with original string fidelity for mixed columns.
    """
    target_path = Path(file_path) if file_path is not None else config.RAW_DATA_FILE
    if not target_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {target_path}")
    # Preserve raw deal_amount_quoted and date strings verbatim before parsing
    return pd.read_csv(
        target_path,
        dtype={
            "deal_id": "string",
            "deal_amount_quoted": "string",
            "date_of_deal_creation": "string",
        },
        keep_default_na=True,
    )


# ---------------------------------------------------------------------------
# Parsing & cleaning helpers
# ---------------------------------------------------------------------------

def _classify_currency_format(raw_value: Any) -> str:
    """Classify the original textual format of a ``deal_amount_quoted`` cell."""
    if pd.isna(raw_value):
        return "missing"
    text = str(raw_value).strip()
    if text == "":
        return "missing"
    if "$" in text:
        return "usd_symbol"
    if "INR" in text.upper():
        return "inr_suffix"
    return "bare_numeric"


def _parse_currency_value(raw_value: Any) -> float:
    """Strip currency tokens, commas, and spaces without applying FX conversion.

    Empirical audit verified that bare floats, ``$``-formatted values, and
    ``INR``-formatted values share the same numeric scale (Won realized/quoted
    medians: 0.901, 0.909, 0.911). No unsupported FX rate is applied.
    """
    if pd.isna(raw_value):
        return np.nan
    text = str(raw_value).strip()
    if text == "":
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if cleaned in ("", "-", "."):
        return np.nan
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def _parse_verified_date(raw_value: Any) -> tuple[pd.Timestamp | pd.NaT, str, str | None, str | None]:
    """Parse date strings strictly using verified unambiguous format rules.

    Verified conventions (proven by unambiguous rows > 12 in the raw dataset):
    - ``YYYY-MM-DD``: ISO-8601.
    - ``YYYY/MM/DD``: year-first slash.
    - ``DD Mon YYYY``: explicit month abbreviation.
    - ``DD-MM-YYYY``: DMY when first component > 12 (260 rows first>12, 0 second>12).
    - ``MM/DD/YYYY``: MDY when second component > 12 (229 rows second>12, 0 first>12).

    Rows matching ``DD-DD-YYYY`` or ``DD/DD/YYYY`` with both parts <= 12 are NOT
    silently guessed; they return ``NaT`` along with both candidate parses.
    """
    if pd.isna(raw_value):
        return pd.NaT, "missing", None, None
    text = str(raw_value).strip()
    if text == "":
        return pd.NaT, "missing", None, None

    if _RE_ISO_DASH.match(text):
        return pd.Timestamp(datetime.strptime(text, "%Y-%m-%d")), "iso_dash_ymd", None, None
    if _RE_ISO_SLASH.match(text):
        return pd.Timestamp(datetime.strptime(text, "%Y/%m/%d")), "iso_slash_ymd", None, None
    if _RE_NAMED_MONTH.match(text):
        return pd.Timestamp(datetime.strptime(text, "%d %b %Y")), "named_month_dby", None, None

    m_dash = _RE_DD_MM_DASH.match(text)
    if m_dash:
        p1, p2 = int(m_dash.group(1)), int(m_dash.group(2))
        if p1 > 12 and p2 <= 12:
            return pd.Timestamp(datetime.strptime(text, "%d-%m-%Y")), "verified_dash_dmy", None, None
        if p2 > 12 and p1 <= 12:
            return pd.Timestamp(datetime.strptime(text, "%m-%d-%Y")), "verified_dash_mdy", None, None
        if p1 <= 12 and p2 <= 12:
            dmy = datetime.strptime(text, "%d-%m-%Y").strftime("%Y-%m-%d")
            mdy = datetime.strptime(text, "%m-%d-%Y").strftime("%Y-%m-%d")
            return pd.NaT, "ambiguous_dash", dmy, mdy
        return pd.NaT, "invalid_dash", None, None

    m_slash = _RE_DD_MM_SLASH.match(text)
    if m_slash:
        p1, p2 = int(m_slash.group(1)), int(m_slash.group(2))
        if p2 > 12 and p1 <= 12:
            return pd.Timestamp(datetime.strptime(text, "%m/%d/%Y")), "verified_slash_mdy", None, None
        if p1 > 12 and p2 <= 12:
            return pd.Timestamp(datetime.strptime(text, "%d/%m/%Y")), "verified_slash_dmy", None, None
        if p1 <= 12 and p2 <= 12:
            dmy = datetime.strptime(text, "%d/%m/%Y").strftime("%Y-%m-%d")
            mdy = datetime.strptime(text, "%m/%d/%Y").strftime("%Y-%m-%d")
            return pd.NaT, "ambiguous_slash", dmy, mdy
        return pd.NaT, "invalid_slash", None, None

    return pd.NaT, "unrecognized", None, None


def _compute_iqr_bounds(series: pd.Series) -> dict[str, float]:
    """Compute Q1, Q3, IQR, and 1.5*IQR fences on non-null values."""
    clean = series.dropna().astype(float)
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(q1 - 1.5 * iqr, 4),
        "upper_fence": round(q3 + 1.5 * iqr, 4),
    }


def _compute_missing_summary(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Return missing count and percentage per column."""
    total = len(df)
    summary: dict[str, dict[str, float | int]] = {}
    for col in df.columns:
        count = int(df[col].isna().sum())
        summary[col] = {
            "missing_count": count,
            "missing_pct": round((count / total * 100.0) if total else 0.0, 2),
        }
    return summary


# ---------------------------------------------------------------------------
# Main cleaning orchestration
# ---------------------------------------------------------------------------

def clean_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply all approved cleaning rules without mutating ``raw_df``.

    Returns:
        Tuple of:
        - ``cleaned_df``: Cleaned DataFrame retaining ``NaN``s, original targets,
          traceability identifiers, and clearly labeled audit-only flags.
        - ``ambiguous_dates_df``: Audit table of unresolved ambiguous date rows.
        - ``quality_log``: Structured dictionary of before/after cleaning stats.
    """
    df = raw_df.copy()

    # Standardize column names defensively (already lower_snake_case in raw CSV)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    raw_rows = int(len(df))
    raw_cols = int(df.shape[1])
    raw_missing = _compute_missing_summary(df)

    # 1. Exact duplicate removal (preserve first occurrence)
    exact_dup_mask = df.duplicated(keep="first")
    exact_dups_removed = int(exact_dup_mask.sum())
    df = df.loc[~exact_dup_mask].reset_index(drop=True)
    dedup_rows = int(len(df))

    # 2. Categorical standardization with verified mappings
    industry_raw_noncanon = int(
        (
            df["industry"].notna()
            & ~df["industry"].isin(CANONICAL_CATEGORIES["industry"])
        ).sum()
    )
    competitor_raw_noncanon = int(
        (
            df["competitor_involved"].notna()
            & ~df["competitor_involved"].isin(CANONICAL_CATEGORIES["competitor_involved"])
        ).sum()
    )
    lead_source_raw_typos = int(df["lead_source"].isin(LEAD_SOURCE_TYPO_MAP.keys()).sum())

    # Map industry using lowercase stripped key to preserve BFSI acronym
    df["industry"] = df["industry"].apply(
        lambda x: INDUSTRY_MAP.get(str(x).strip().lower(), str(x).strip())
        if pd.notna(x)
        else np.nan
    )
    df["competitor_involved"] = df["competitor_involved"].apply(
        lambda x: COMPETITOR_MAP.get(str(x).strip().lower(), str(x).strip())
        if pd.notna(x)
        else np.nan
    )
    df["lead_source"] = df["lead_source"].str.strip().replace(LEAD_SOURCE_TYPO_MAP)

    # Trim any stray whitespace defensively on remaining string categoricals
    for col in ("deal_stage", "region", "product_category", "renewal_flag", "quarter", "deal_won"):
        df[col] = df[col].astype("string").str.strip()

    # 3. Parse currency-formatted deal_amount_quoted (NO unsupported FX conversion)
    df["deal_amount_raw_format"] = df["deal_amount_quoted"].apply(_classify_currency_format)
    format_counts = df["deal_amount_raw_format"].value_counts().to_dict()
    orig_daq_missing = int(df["deal_amount_quoted"].isna().sum())

    parsed_daq = df["deal_amount_quoted"].apply(_parse_currency_value).astype(float)
    parse_introduced_nulls = int(parsed_daq.isna().sum()) - orig_daq_missing

    # Record negative deal amounts BEFORE converting them to NaN
    neg_daq_mask = parsed_daq.notna() & (parsed_daq < 0)
    neg_daq_ids = df.loc[neg_daq_mask, "deal_id"].astype(str).tolist()
    df["flag_deal_amount_was_negative"] = neg_daq_mask
    parsed_daq = parsed_daq.mask(neg_daq_mask, np.nan)
    df["deal_amount_quoted"] = parsed_daq

    # High-value IQR outlier flag ONLY — do NOT cap or divide!
    daq_bounds = _compute_iqr_bounds(df["deal_amount_quoted"])
    daq_outlier_mask = df["deal_amount_quoted"].notna() & (
        (df["deal_amount_quoted"] < daq_bounds["lower_fence"])
        | (df["deal_amount_quoted"] > daq_bounds["upper_fence"])
    )
    df["flag_deal_amount_iqr_outlier"] = daq_outlier_mask

    # Capture Won realized/quoted ratio across original raw formats for audit documentation
    won_pos_mask = (
        (df["deal_won"] == "Won")
        & df["deal_amount_quoted"].notna()
        & (df["deal_amount_quoted"] > 0)
    )
    format_ratio_check: dict[str, dict[str, float | int]] = {}
    for fmt_name in ("bare_numeric", "usd_symbol", "inr_suffix"):
        sub = df.loc[won_pos_mask & (df["deal_amount_raw_format"] == fmt_name)]
        if len(sub) > 0:
            ratios = sub["final_deal_revenue"] / sub["deal_amount_quoted"]
            format_ratio_check[fmt_name] = {
                "won_count": int(len(sub)),
                "median_quoted": round(float(sub["deal_amount_quoted"].median()), 2),
                "median_rev_to_quoted_ratio": round(float(ratios.median()), 4),
            }

    # 4. company_size_employees: negative -> NaN, round positive fractionals to Int64, flag IQR outliers (no cap)
    cse = pd.to_numeric(df["company_size_employees"], errors="coerce")
    neg_cse_mask = cse.notna() & (cse < 0)
    neg_cse_ids = df.loc[neg_cse_mask, "deal_id"].astype(str).tolist()
    df["flag_company_size_was_negative"] = neg_cse_mask
    cse = cse.mask(neg_cse_mask, np.nan)

    frac_cse_mask = cse.notna() & (cse % 1 != 0)
    frac_cse_ids = df.loc[frac_cse_mask, "deal_id"].astype(str).tolist()
    df["flag_company_size_was_fractional"] = frac_cse_mask

    # Compute IQR fence on cleaned non-negative values BEFORE rounding, do NOT cap
    cse_bounds = _compute_iqr_bounds(cse)
    cse_rounded = cse.round().astype("Int64")
    cse_outlier_mask = cse_rounded.notna() & (
        (cse_rounded.astype(float) < cse_bounds["lower_fence"])
        | (cse_rounded.astype(float) > cse_bounds["upper_fence"])
    )
    df["flag_company_size_iqr_outlier"] = cse_outlier_mask
    df["company_size_employees"] = cse_rounded

    # 5. sales_cycle_days: negative -> NaN, round positive fractionals to Int64
    scd = pd.to_numeric(df["sales_cycle_days"], errors="coerce")
    neg_scd_mask = scd.notna() & (scd < 0)
    neg_scd_ids = df.loc[neg_scd_mask, "deal_id"].astype(str).tolist()
    df["flag_sales_cycle_was_negative"] = neg_scd_mask
    scd = scd.mask(neg_scd_mask, np.nan)

    frac_scd_mask = scd.notna() & (scd % 1 != 0)
    frac_scd_ids = df.loc[frac_scd_mask, "deal_id"].astype(str).tolist()
    df["flag_sales_cycle_was_fractional"] = frac_scd_mask
    df["sales_cycle_days"] = scd.round().astype("Int64")

    # 6. Date parsing using verified unambiguous rules ONLY (never silently guess!)
    parsed_records = df["date_of_deal_creation"].apply(_parse_verified_date)
    df["date_of_deal_creation_parsed"] = pd.to_datetime(
        [rec[0] for rec in parsed_records], errors="coerce"
    )
    date_pattern_series = pd.Series([rec[1] for rec in parsed_records], index=df.index)
    possible_dmy = pd.Series([rec[2] for rec in parsed_records], index=df.index)
    possible_mdy = pd.Series([rec[3] for rec in parsed_records], index=df.index)

    ambiguous_mask = date_pattern_series.isin(("ambiguous_dash", "ambiguous_slash"))
    unresolved_mask = df["date_of_deal_creation_parsed"].isna()
    df["flag_date_ambiguous"] = ambiguous_mask

    # Reference date = max verified parsed date; unresolved ambiguous rows stay NaN
    verified_max_date = df["date_of_deal_creation_parsed"].max()
    days_diff = (verified_max_date - df["date_of_deal_creation_parsed"]).dt.days
    df["days_since_reference"] = days_diff.astype("Int64")

    # Build separate audit table for unresolved / ambiguous dates
    ambiguous_dates_df = pd.DataFrame(
        {
            "deal_id": df.loc[unresolved_mask, "deal_id"].astype(str),
            "date_of_deal_creation_raw": df.loc[unresolved_mask, "date_of_deal_creation"].astype(str),
            "detected_pattern": date_pattern_series.loc[unresolved_mask],
            "possible_dmy_iso": possible_dmy.loc[unresolved_mask],
            "possible_mdy_iso": possible_mdy.loc[unresolved_mask],
            "quarter": df.loc[unresolved_mask, "quarter"].astype(str),
            "reason": (
                "Both day and month <= 12; format convention verified on >12 rows "
                "cannot guarantee certainty on this individual record. Left NaT "
                "instead of silently guessing."
            ),
        }
    ).reset_index(drop=True)

    # 7. Won/Lost vs final_deal_revenue inconsistency audit flag (RETAIN ALL ROWS!)
    lost_pos_mask = (df["deal_won"] == "Lost") & (df["final_deal_revenue"] > 0)
    won_zero_mask = (df["deal_won"] == "Won") & (df["final_deal_revenue"] == 0)
    df["flag_revenue_outcome_inconsistent"] = lost_pos_mask | won_zero_mask

    # Ensure clean column ordering: original columns first, then engineered + audit flags
    original_cols = [c for c in raw_df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)]
    ordered_cols = (
        original_cols
        + ["date_of_deal_creation_parsed", "days_since_reference"]
        + [
            "deal_amount_raw_format",
            "flag_date_ambiguous",
            "flag_deal_amount_was_negative",
            "flag_deal_amount_iqr_outlier",
            "flag_company_size_was_negative",
            "flag_company_size_was_fractional",
            "flag_company_size_iqr_outlier",
            "flag_sales_cycle_was_negative",
            "flag_sales_cycle_was_fractional",
            "flag_revenue_outcome_inconsistent",
        ]
    )
    df = df[ordered_cols]

    # Collect comprehensive quality log (zero fabricated stats)
    quality_log: dict[str, Any] = {
        "row_counts": {
            "raw_rows": raw_rows,
            "raw_columns": raw_cols,
            "exact_duplicates_removed": exact_dups_removed,
            "cleaned_rows": int(len(df)),
            "cleaned_columns": int(df.shape[1]),
        },
        "missing_values_raw": raw_missing,
        "missing_values_cleaned": _compute_missing_summary(df),
        "categorical_standardization": {
            "industry_non_canonical_rows_fixed": industry_raw_noncanon,
            "industry_acronym_preserved": "BFSI",
            "competitor_involved_non_canonical_rows_fixed": competitor_raw_noncanon,
            "lead_source_typo_rows_fixed": lead_source_raw_typos,
            "lead_source_typo_map": LEAD_SOURCE_TYPO_MAP,
        },
        "deal_amount_quoted_cleaning": {
            "raw_format_counts_dedup": {str(k): int(v) for k, v in format_counts.items()},
            "fx_conversion_applied": False,
            "fx_note": (
                "No unsupported FX conversion applied. Bare floats, '$' values, and "
                "'INR' values share the same numeric scale empirically."
            ),
            "won_scale_verification_by_format": format_ratio_check,
            "parse_introduced_new_nulls": parse_introduced_nulls,
            "negative_values_replaced_with_nan": len(neg_daq_ids),
            "negative_deal_ids": neg_daq_ids,
            "iqr_stats_non_negative_uncapped": daq_bounds,
            "iqr_outlier_count_flagged_not_capped": int(daq_outlier_mask.sum()),
            "values_gt_2m_count_preserved": int((df["deal_amount_quoted"] > 2_000_000).sum()),
        },
        "company_size_employees_cleaning": {
            "negative_values_replaced_with_nan": len(neg_cse_ids),
            "negative_deal_ids": neg_cse_ids,
            "positive_fractional_values_rounded_to_int": len(frac_cse_ids),
            "positive_fractional_deal_ids": frac_cse_ids,
            "iqr_stats_non_negative_uncapped": cse_bounds,
            "iqr_outlier_count_flagged_not_capped": int(cse_outlier_mask.sum()),
        },
        "sales_cycle_days_cleaning": {
            "negative_values_replaced_with_nan": len(neg_scd_ids),
            "negative_deal_ids": neg_scd_ids,
            "positive_fractional_values_rounded_to_int": len(frac_scd_ids),
            "positive_fractional_deal_ids": frac_scd_ids,
        },
        "date_parsing": {
            "parsing_conventions_verified": {
                "YYYY-MM-DD": "ISO-8601 (unambiguous)",
                "YYYY/MM/DD": "Year-first slash (unambiguous)",
                "DD Mon YYYY": "Explicit month name (unambiguous)",
                "DD-MM-YYYY": "Parsed ONLY when first field > 12 (DMY verified on 260 rows; 0 MDY)",
                "MM/DD/YYYY": "Parsed ONLY when second field > 12 (MDY verified on 229 rows; 0 DMY)",
            },
            "pattern_counts_dedup": {
                str(k): int(v) for k, v in date_pattern_series.value_counts().items()
            },
            "verified_parsed_count": int(df["date_of_deal_creation_parsed"].notna().sum()),
            "unresolved_ambiguous_count": int(len(ambiguous_dates_df)),
            "verified_date_min": str(df["date_of_deal_creation_parsed"].min().date()),
            "verified_date_max": str(verified_max_date.date()),
            "reference_date_for_days_since_reference": str(verified_max_date.date()),
            "quarter_disambiguation_note": (
                "ISO YYYY-MM-DD dates match the 'quarter' column only ~25.2% of the "
                "time (random chance), so 'quarter' cannot resolve ambiguous dates."
            ),
        },
        "won_lost_revenue_inconsistency": {
            "rows_retained_unmodified": True,
            "lost_with_positive_revenue_count": int(lost_pos_mask.sum()),
            "lost_positive_revenue_median": round(
                float(df.loc[lost_pos_mask, "final_deal_revenue"].median()), 2
            ),
            "lost_positive_revenue_max": round(
                float(df.loc[lost_pos_mask, "final_deal_revenue"].max()), 2
            ),
            "won_with_zero_revenue_count": int(won_zero_mask.sum()),
            "total_flagged_inconsistent": int(df["flag_revenue_outcome_inconsistent"].sum()),
        },
        "target_distribution_cleaned": {
            "deal_won_counts": {str(k): int(v) for k, v in df["deal_won"].value_counts().items()},
            "final_deal_revenue_summary": {
                "min": round(float(df["final_deal_revenue"].min()), 2),
                "median": round(float(df["final_deal_revenue"].median()), 2),
                "mean": round(float(df["final_deal_revenue"].mean()), 2),
                "max": round(float(df["final_deal_revenue"].max()), 2),
            },
        },
        "lead_source_channel_summary_cleaned": _summarize_lead_sources(df),
        "leakage_and_feature_governance": {
            "identifier_columns_excluded": list(IDENTIFIER_COLUMNS),
            "audit_only_columns_excluded": list(AUDIT_ONLY_COLUMNS),
            "classification_cross_target_excluded": config.REGRESSION_TARGET,
            "regression_cross_target_excluded": config.CLASSIFICATION_TARGET,
            "post_outcome_risk_columns": list(POST_OUTCOME_RISK_COLUMNS),
            "prediction_time_assessment": FEATURE_AVAILABILITY_ASSESSMENT,
            "imputation_policy": (
                "NaNs are retained in data/processed/sales_deals_cleaned.csv. "
                "Imputation and scaling occur strictly inside train-fitted "
                "sklearn pipelines (build_preprocessor / build_modeling_splits)."
            ),
        },
    }

    return df, ambiguous_dates_df, quality_log


def _summarize_lead_sources(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Descriptive channel summary after typo standardization (no modeling)."""
    summary: dict[str, dict[str, float | int]] = {}
    for source, grp in df.groupby("lead_source", sort=True):
        won_cnt = int((grp["deal_won"] == "Won").sum())
        total = int(len(grp))
        summary[str(source)] = {
            "deals": total,
            "won": won_cnt,
            "win_rate_pct": round(won_cnt / total * 100.0, 2) if total else 0.0,
            "mean_final_deal_revenue": round(float(grp["final_deal_revenue"].mean()), 2),
        }
    return summary


# ---------------------------------------------------------------------------
# Feature governance & leakage-safe modeling pipeline builders
# ---------------------------------------------------------------------------

def get_feature_columns(
    df: pd.DataFrame,
    task: str,
    strict_pre_outcome: bool = True,
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_features, categorical_features)`` with leakage exclusions.

    Args:
        df: Cleaned DataFrame produced by :func:`clean_data`.
        task: Either ``"classification"`` or ``"regression"``.
        strict_pre_outcome: If ``True``, also exclude post-outcome-risk columns
            (``deal_stage``, ``sales_cycle_days``, ``customer_satisfaction_score``).

    Returns:
        Tuple of numeric column names and categorical column names.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    excluded: set[str] = set(IDENTIFIER_COLUMNS) | set(AUDIT_ONLY_COLUMNS)
    excluded.add(config.CLASSIFICATION_TARGET)
    excluded.add(config.REGRESSION_TARGET)
    if strict_pre_outcome:
        excluded.update(POST_OUTCOME_RISK_COLUMNS)

    candidate_cols = [c for c in df.columns if c not in excluded]
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in candidate_cols:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
    numeric_strategy: str = "median",
    categorical_strategy: str = "most_frequent",
) -> ColumnTransformer:
    """Build a leakage-safe sklearn ``ColumnTransformer`` fit only on train data.

    Args:
        numeric_features: Numeric column names to impute (and optionally scale).
        categorical_features: Categorical column names to impute and one-hot encode.
        scale_numeric: Apply ``StandardScaler`` after imputation (True for
            Logistic Regression, Linear Regression, KNN, Naive Bayes; False for trees).
        numeric_strategy: ``SimpleImputer`` strategy for numeric columns.
        categorical_strategy: ``SimpleImputer`` strategy for categorical columns.

    Returns:
        Unfitted ``ColumnTransformer``.
    """
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy=numeric_strategy))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=categorical_strategy)),
        (
            "encoder",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_features),
            ("cat", Pipeline(cat_steps), categorical_features),
        ],
        remainder="drop",
    )


def prepare_features(
    df: pd.DataFrame,
    task: str,
    strict_pre_outcome: bool = True,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Create leakage-free train/test splits and preserve ``deal_id`` separately.

    Returns raw-cleaned (unimputed) train/test DataFrames plus matching
    ``deal_id`` indices and feature lists so downstream modeling fits imputers
    and scalers strictly on training folds only.
    """
    numeric_cols, categorical_cols = get_feature_columns(
        df, task=task, strict_pre_outcome=strict_pre_outcome
    )
    feature_cols = numeric_cols + categorical_cols

    X = df[feature_cols].copy()
    deal_ids = df["deal_id"].copy()

    if task == "classification":
        y = df[config.CLASSIFICATION_TARGET].map({"Lost": 0, "Won": 1}).astype(int)
        stratify = y
    else:
        y = df[config.REGRESSION_TARGET].astype(float)
        stratify = None

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        deal_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "deal_id_train": id_train,
        "deal_id_test": id_test,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "strict_pre_outcome": strict_pre_outcome,
    }


# ---------------------------------------------------------------------------
# Validation checks
# ---------------------------------------------------------------------------

def validate_cleaned_data(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    ambiguous_dates_df: pd.DataFrame,
    expected_exact_dups: int,
    raw_sha_before: str,
    raw_sha_after: str,
) -> dict[str, Any]:
    """Run automated validation assertions and return pass/fail results."""
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Raw CSV integrity
    record(
        "raw_csv_sha256_unchanged",
        (raw_sha_before == raw_sha_after) and (raw_sha_before == config.RAW_DATA_SHA256),
        f"before={raw_sha_before}, after={raw_sha_after}",
    )

    # 2. Row count reconciliation
    expected_rows = len(raw_df) - expected_exact_dups
    record(
        "row_count_reconciled",
        len(cleaned_df) == expected_rows,
        f"raw={len(raw_df)} - exact_dups={expected_exact_dups} => expected={expected_rows}, actual={len(cleaned_df)}",
    )

    # 3. Duplicate IDs & exact duplicates
    dup_ids = int(cleaned_df["deal_id"].duplicated().sum())
    dup_rows = int(cleaned_df.duplicated().sum())
    record(
        "no_duplicate_deal_ids",
        dup_ids == 0 and cleaned_df["deal_id"].notna().all(),
        f"duplicate_deal_ids={dup_ids}, null_deal_ids={int(cleaned_df['deal_id'].isna().sum())}",
    )
    record(
        "no_exact_duplicate_rows",
        dup_rows == 0,
        f"exact_duplicate_rows={dup_rows}",
    )

    # 4. Won/Lost inconsistent rows preserved (not dropped)
    orig_dedup = raw_df.drop_duplicates(keep="first")
    orig_inconsistent = int(
        (
            ((orig_dedup["deal_won"] == "Lost") & (orig_dedup["final_deal_revenue"] > 0))
            | ((orig_dedup["deal_won"] == "Won") & (orig_dedup["final_deal_revenue"] == 0))
        ).sum()
    )
    cleaned_inconsistent = int(cleaned_df["flag_revenue_outcome_inconsistent"].sum())
    record(
        "inconsistent_won_lost_rows_retained",
        cleaned_inconsistent == orig_inconsistent,
        f"expected={orig_inconsistent}, actual={cleaned_inconsistent}",
    )

    # 5. No negative impossible values remain
    for col in ("deal_amount_quoted", "company_size_employees", "sales_cycle_days", "final_deal_revenue"):
        s = cleaned_df[col].dropna().astype(float)
        n_neg = int((s < 0).sum())
        record(f"no_negative_values_{col}", n_neg == 0, f"negative_count={n_neg}")

    # 6. No fractional values remain in integer-count columns
    for col in ("company_size_employees", "sales_cycle_days"):
        s = cleaned_df[col].dropna().astype(float)
        n_frac = int((s % 1 != 0).sum())
        record(f"integer_values_only_{col}", n_frac == 0, f"fractional_count={n_frac}")

    # 7. Currency column is strictly float dtype (no text symbols)
    record(
        "deal_amount_quoted_is_float",
        pd.api.types.is_float_dtype(cleaned_df["deal_amount_quoted"]),
        f"dtype={cleaned_df['deal_amount_quoted'].dtype}",
    )

    # 8. Canonical categories verified
    for col, allowed in CANONICAL_CATEGORIES.items():
        observed = set(cleaned_df[col].dropna().astype(str).unique())
        unexpected = sorted(observed - allowed)
        record(
            f"canonical_categories_{col}",
            len(unexpected) == 0,
            f"observed={sorted(observed)}, unexpected={unexpected}",
        )

    # 9. Ambiguous date audit count matches NaT count in parsed date column
    nat_count = int(cleaned_df["date_of_deal_creation_parsed"].isna().sum())
    amb_flag_count = int(cleaned_df["flag_date_ambiguous"].sum())
    record(
        "ambiguous_dates_audit_reconciled",
        nat_count == len(ambiguous_dates_df) == amb_flag_count,
        f"parsed_NaT={nat_count}, flag_true={amb_flag_count}, audit_file_rows={len(ambiguous_dates_df)}",
    )

    # 10. NaNs preserved (not pre-imputed) in cleaned CSV for the 6 missing-value columns
    expected_nan_cols = (
        "industry",
        "company_size_employees",
        "deal_amount_quoted",
        "sales_cycle_days",
        "customer_satisfaction_score",
        "decision_maker_engagement_score",
    )
    nan_counts = {c: int(cleaned_df[c].isna().sum()) for c in expected_nan_cols}
    record(
        "missing_values_retained_for_train_only_imputation",
        all(v > 0 for v in nan_counts.values()),
        f"nan_counts={nan_counts}",
    )

    # 11. Strict feature-exclusion leakage checks
    forbidden_shared = set(IDENTIFIER_COLUMNS) | set(AUDIT_ONLY_COLUMNS) | {
        config.CLASSIFICATION_TARGET,
        config.REGRESSION_TARGET,
    }
    for task in ("classification", "regression"):
        for strict in (True, False):
            num_f, cat_f = get_feature_columns(cleaned_df, task=task, strict_pre_outcome=strict)
            used = set(num_f + cat_f)
            leaked = sorted(used & forbidden_shared)
            if strict:
                leaked.extend(sorted(used & set(POST_OUTCOME_RISK_COLUMNS)))
            record(
                f"no_leakage_{task}_strict_{strict}",
                len(leaked) == 0,
                f"feature_count={len(used)}, leaked={leaked}",
            )

    # 12. Dtype snapshot included for traceability
    all_passed = all(c["passed"] for c in checks)
    return {
        "all_checks_passed": all_passed,
        "checks_passed_count": sum(1 for c in checks if c["passed"]),
        "checks_total_count": len(checks),
        "cleaned_dtypes": {col: str(dt) for col, dt in cleaned_df.dtypes.items()},
        "checks": checks,
    }


def save_processed_data(
    cleaned_df: pd.DataFrame,
    ambiguous_dates_df: pd.DataFrame,
    quality_report: dict[str, Any],
    cleaned_path: Path | None = None,
    ambiguous_path: Path | None = None,
    report_path: Path | None = None,
) -> dict[str, Path]:
    """Persist cleaned dataset, ambiguous-dates audit table, and JSON report."""
    config.ensure_directories()
    out_cleaned = Path(cleaned_path) if cleaned_path else config.CLEANED_DATA_FILE
    out_ambiguous = Path(ambiguous_path) if ambiguous_path else config.AMBIGUOUS_DATES_AUDIT_FILE
    out_report = Path(report_path) if report_path else config.DATA_QUALITY_REPORT_FILE

    cleaned_df.to_csv(out_cleaned, index=False)
    ambiguous_dates_df.to_csv(out_ambiguous, index=False)
    out_report.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")

    return {
        "cleaned_csv": out_cleaned,
        "ambiguous_dates_csv": out_ambiguous,
        "quality_report_json": out_report,
    }


def run_preprocessing_pipeline() -> dict[str, Any]:
    """Execute the full preprocessing, auditing, validation, and export workflow."""
    raw_path = config.RAW_DATA_FILE
    sha_before = compute_sha256(raw_path)

    raw_df = load_raw_data(raw_path)
    exact_dups = int(raw_df.duplicated(keep="first").sum())

    cleaned_df, ambiguous_dates_df, quality_log = clean_data(raw_df)

    sha_after = compute_sha256(raw_path)
    validation = validate_cleaned_data(
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        ambiguous_dates_df=ambiguous_dates_df,
        expected_exact_dups=exact_dups,
        raw_sha_before=sha_before,
        raw_sha_after=sha_after,
    )

    quality_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(raw_path),
        "raw_sha256_before": sha_before,
        "raw_sha256_after": sha_after,
        "raw_sha256_unchanged": sha_before == sha_after,
        "data_quality": quality_log,
        "validation": validation,
    }

    outputs = save_processed_data(cleaned_df, ambiguous_dates_df, quality_report)
    quality_report["output_files"] = {k: str(v) for k, v in outputs.items()}
    # Persist output_files path list inside the JSON report too
    outputs["quality_report_json"].write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )
    return quality_report


if __name__ == "__main__":
    report = run_preprocessing_pipeline()
    val = report["validation"]
    dq = report["data_quality"]
    print(f"RAW_ROWS={dq['row_counts']['raw_rows']}")
    print(f"EXACT_DUPS_REMOVED={dq['row_counts']['exact_duplicates_removed']}")
    print(f"CLEANED_ROWS={dq['row_counts']['cleaned_rows']}")
    print(f"CLEANED_COLS={dq['row_counts']['cleaned_columns']}")
    print(f"AMBIGUOUS_DATES_UNRESOLVED={dq['date_parsing']['unresolved_ambiguous_count']}")
    print(f"RAW_SHA256_UNCHANGED={report['raw_sha256_unchanged']}")
    print(f"VALIDATION_PASSED={val['all_checks_passed']} ({val['checks_passed_count']}/{val['checks_total_count']})")
    for chk in val["checks"]:
        if not chk["passed"]:
            print(f"  FAILED: {chk['check']} -> {chk['detail']}")
    print("OUTPUT_FILES:")
    for k, v in report["output_files"].items():
        print(f"  {k}: {v}")
