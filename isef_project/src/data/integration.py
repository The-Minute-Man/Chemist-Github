"""
integration.py
Merges SuperCon Tc data with Materials Project structural data.
"""
import pandas as pd

def load_supercon_data(filepath):
    """
    Mock function to load SuperCon data.
    """
    print(f"Loading SuperCon data from {filepath}...")
    # Mock dataframe
    return pd.DataFrame({
        "formula": ["YBa2Cu3O7", "MgB2", "Mock_0", "Mock_10"],
        "tc": [92.0, 39.0, 5.0, 15.0]
    })

def merge_data(mp_data, supercon_df):
    """
    Merges the two datasets on chemical formula.
    This is a naive merge; in reality, finding the exact polymorph is harder.
    """
    print("Merging Materials Project and SuperCon data...")
    mp_df = pd.DataFrame(mp_data)
    merged = pd.merge(mp_df, supercon_df, on="formula", how="inner")
    print(f"Merge complete. Found {len(merged)} matches.")
    return merged

if __name__ == "__main__":
    # Example usage for testing
    from mp_scraper import scrape_materials

    mp_data = scrape_materials("mock_key", 100)
    supercon_data = load_supercon_data("mock_path.csv")

    final_dataset = merge_data(mp_data, supercon_data)
    print("Integration test complete.")
