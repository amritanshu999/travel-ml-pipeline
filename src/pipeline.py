import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def run_pipeline():
    print(" Loading raw travel data...")
    raw_path = "data/raw/global_tourism_travel_trends.csv"
    processed_path = "data/processed/cleaned_travel_data.csv"
    if not os.path.exists(raw_path):
        print(f" Error: File not found at {raw_path}")
        return
    df = pd.read_csv(raw_path)
    target_col = 'total_trip_spend_usd'
    print(f" Analyzing outliers for: '{target_col}'...")
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=df[target_col].dropna())
    plt.title(f'Outliers in {target_col}')
    print(" Showing boxplot... (Close the plot window to continue)")
    plt.show()
    z_scores = np.abs(stats.zscore(df[target_col].dropna()))
    outliers = np.where(z_scores > 3)[0]
    print(f" Total outliers detected in '{target_col}': {len(outliers)}")
    
    df_clean = df.copy()
    non_null_mask = df_clean[target_col].notnull()
    z_scores_full = np.abs(stats.zscore(df_clean.loc[non_null_mask, target_col]))
    valid_indices = df_clean.loc[non_null_mask][z_scores_full <= 3].index
    df_filtered = df_clean.loc[df_clean[target_col].isnull() | df_clean.index.isin(valid_indices)]
    print(f"Rows remaining after outlier removal: {df_filtered.shape[0]}")

    print("Running Sklearn Preprocessing Pipeline...")
    
    num_cols = ['num_travelers', 'duration_nights', 'advance_booking_days', 
                'budget_per_person_usd', 'total_trip_spend_usd', 
                'restaurant_spend_per_day_usd', 'attractions_visited', 'trip_rating']

    cat_cols = ['season', 'origin_country', 'destination_country', 'social_media_shared']

    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = Pipeline(steps=[
        ('col_transformer', ColumnTransformer(transformers=[
            ('num', num_transformer, num_cols),
            ('cat', cat_transformer, cat_cols)
        ]))
    ])

    processed_data = preprocessor.fit_transform(df_filtered)

    print(" Your data pipeline successfully runs!")
    print(f" Processed Data Shape (Rows, Columns): {processed_data.shape}")
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    pd.DataFrame(processed_data).to_csv(processed_path, index=False)
    print(f" Processed data successfully saved in: {processed_path}")

if __name__ == "__main__":
    run_pipeline()
