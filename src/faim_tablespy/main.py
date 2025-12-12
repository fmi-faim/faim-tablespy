import json
import pandas as pd
import re

from ngio import open_ome_zarr_container
from ngio.tables import FeatureTable
from pathlib import Path


def consolidate_tables(
        ome_zarr_path: Path,
        parent_table_name: str,
        child_table_name: str,
        column_config: Path,
        output_path: Path,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    # load column config
    with open(column_config, "r") as f:
        config = json.load(f)

    label_features = config["label_features"]
    channel_features = config["channel_features"]
    aggregation_label_features = config["aggregation_label_features"]
    aggregation_channel_features = config["aggregation_channel_features"]

    # load ome zarr container
    zarr_container = open_ome_zarr_container(ome_zarr_path)
    channel_labels = zarr_container.channel_labels

    # load parent table
    parent_table: FeatureTable = zarr_container.get_feature_table(parent_table_name)
    parent_df = parent_table.dataframe

    # remove reference label prefix from parent table columns
    remove_column_prefix(parent_df, f"{parent_table.reference_label}_")

    # process parent table
    long_parent_df = unpivot_table(
        df=parent_df,
        channel_features=channel_features,
        channel_labels=channel_labels,
        channel_labels_to_purge=[],
    )

    # filter columns of parent dataframe
    long_parent_df = long_parent_df[label_features + channel_features]

    # load child table
    child_table = zarr_container.get_feature_table(child_table_name)
    child_df = child_table.dataframe
    remove_column_prefix(child_df, f"{child_table.reference_label}_")
    parent_label = f"{parent_table.reference_label}_label"
    child_df = child_df[child_df[parent_label].notna()]

    long_child_df, _ = unpivot_table(
        df=child_df,
        channel_features=aggregation_channel_features,
        channel_labels=channel_labels,
        channel_labels_to_purge=[],
    )

    # filter columns of child dataframe
    long_child_df = long_child_df[aggregation_label_features + aggregation_channel_features + [parent_label]]

    # aggregate child table on aggregation features
    # aggregate by parent label and create single-level columns
    # also keep track of count per group (group size)
    grouped = long_child_df.groupby(parent_label, observed=True)
    # Use a function with groupby.apply that returns a labeled Series
    aggregation_df = grouped.apply(group_rule_aggregate, include_groups=False)
    aggregation_df["count"] = grouped.size()

    return long_parent_df, aggregation_df

def group_rule_aggregate(df: pd.DataFrame) -> pd.Series:
    """Aggregate an entire group DataFrame and return a labeled Series.
    Used with groupby.apply and include_groups=False to aggregate each group.

    Args:
        df (pd.DataFrame): DataFrame corresponding to a single group.
    Returns:
        pd.Series: Series with aggregated values for the group.
    
    - For numeric columns:
        - If column name ends with "_sum" or "_area", compute sum.
        - Otherwise, compute mean and std.
    - For non-numeric columns:
        - Keep the first value.
    """
    out = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if col.endswith(("_sum", "_area")):
                out[f"{col}[sum]"] = df[col].sum()
            else:
                stats = df[col].agg(['mean', 'std'])
                out[f"{col}[mean]"] = stats['mean']
                out[f"{col}[std]"] = stats['std']
        else:
            # For non-numeric, keep first value (handles empty group gracefully)
            out[col] = df[col].first()
    return pd.Series(out)


def remove_column_prefix(df: pd.DataFrame, prefix: str) -> None:
    """Remove a prefix from all column names in a dataframe."""
    df.columns = df.columns.str.removeprefix(prefix)


def unpivot_table(
        df: pd.DataFrame,
        channel_features: list[str],
        channel_labels: list[str],
    ) -> tuple[pd.DataFrame, list[str]]:
    """
    Unpivot a dataframe from wide to long format based on channel features and labels.
    Args:
        df (pd.DataFrame): Input dataframe in wide format.
        channel_features (list[str]): List of channel feature names to unpivot.
        channel_labels (list[str]): List of channel labels corresponding to the features.
    Returns:
        tuple[pd.DataFrame, list[str]]: Unpivoted dataframe in long format, and list of replicated columns.
    """

    long_df = pd.wide_to_long(
        df=df.reset_index(),
        stubnames=channel_features,
        i="label",
        j="channel",
        sep="_",
        suffix=r"(" + "|".join(re.escape(label) for label in channel_labels) + r")",
    )

    replicated_columns = list(set(df.columns) & set(long_df.columns))

    return long_df, replicated_columns
