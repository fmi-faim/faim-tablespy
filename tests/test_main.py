import numpy as np
import pandas as pd
import pytest
from faim_tablespy.main import unpivot_table, remove_column_prefix


@pytest.fixture
def example_dataframe():
    """Fixture that provides a hard-coded example dataframe."""
    return pd.DataFrame({
        "label": [1, 2, 3],
        "Objects_area": [100.0, 200.0, 150.0],
        "Objects_perimeter": [50.0, 80.0, 65.0],
        "Objects_intensity_ch1": [150.5, 200.3, 175.2],
        "Objects_intensity_ch2": [120.8, 180.5, 145.3],
        "Objects_intensity_ch3": [130.2, 190.1, 155.4],
        "Objects_solidity": [0.9, 0.85, 0.88],
        "is_border": [False, True, False],
    }).set_index("label")


def test_process_parent_table(example_dataframe):
    """Test process_parent_table with hard-coded example dataframe."""
    remove_column_prefix(example_dataframe, "Objects_")

    # Define label and channel features
    channel_features = ["intensity"]
    channel_labels = ["ch1", "ch2", "ch3"]
    
    # Call the function
    result_df, replicated_columns = unpivot_table(
        df=example_dataframe,
        channel_features=channel_features,
        channel_labels=channel_labels,
    )
    
    expected_replicated_columns = ["area", "perimeter", "solidity", "is_border"]
    assert set(replicated_columns) == set(expected_replicated_columns), "Replicated columns do not match expected."
    # Expected long format dataframe
    expected_index = pd.MultiIndex.from_tuples(
        [
            (1, "ch1"),
            (1, "ch2"),
            (1, "ch3"),
            (2, "ch1"),
            (2, "ch2"),
            (2, "ch3"),
            (3, "ch1"),
            (3, "ch2"),
            (3, "ch3"),
        ],
        names=["label", "channel"],
    )
    expected_data = {
        # replicated columns
        "area": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0, 150.0, 150.0, 150.0],
        "is_border": [False, False, False, True, True, True, False, False, False],
        "perimeter": [50.0, 50.0, 50.0, 80.0, 80.0, 80.0, 65.0, 65.0, 65.0],
        "solidity": [0.9, 0.9, 0.9, 0.85, 0.85, 0.85, 0.88, 0.88, 0.88],
        # unpivoted columns
        "intensity": [150.5, 120.8, 130.2, 200.3, 180.5, 190.1, 175.2, 145.3, 155.4],        
    }
    expected_df = pd.DataFrame(expected_data, index=expected_index)
    pd.testing.assert_frame_equal(result_df.sort_index(), expected_df.sort_index())
