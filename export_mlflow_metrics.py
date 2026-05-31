import mlflow
import pandas as pd
import argparse

def export_mlflow_metrics_to_csv(tracking_uri, output_csv):
    print(f"Connecting to MLflow Tracking URI: {tracking_uri}")
    mlflow.set_tracking_uri(tracking_uri)
    
    # Fetch all experiments
    experiments = mlflow.search_experiments()
    experiment_ids = [exp.experiment_id for exp in experiments]
    
    if not experiment_ids:
        print("No experiments found in the MLflow tracking server.")
        return

    print(f"Found {len(experiment_ids)} experiments: {experiment_ids}")
    print("Extracting runs...")
    
    # Retrieve all runs across all retrieved experiments
    df_runs = mlflow.search_runs(experiment_ids=experiment_ids)
    
    if df_runs.empty:
        print("No runs found in the experiments.")
        return

    # Filter and categorize columns for a nicely formatted CSV
    # Extract specific column prefixes
    metrics_cols = sorted([c for c in df_runs.columns if c.startswith('metrics.')])
    params_cols = sorted([c for c in df_runs.columns if c.startswith('params.')])
    
    # Include standard metadata columns if they exist
    meta_cols_preferred = ['run_id', 'experiment_id', 'status', 'start_time', 'end_time']
    meta_cols = [c for c in meta_cols_preferred if c in df_runs.columns]
    
    # Combine selected columns into a new DataFrame
    formatted_df = df_runs[meta_cols + metrics_cols + params_cols]
    
    # Sort by start_time (latest runs first) if the column exists
    if 'start_time' in formatted_df.columns:
        formatted_df = formatted_df.sort_values(by='start_time', ascending=False)
    
    # Export to CSV
    formatted_df.to_csv(output_csv, index=False)
    print(f"Successfully exported {len(formatted_df)} runs to '{output_csv}'")
    
    # Optional preview
    print("\nPreview of extracted metrics:")
    if metrics_cols:
        print(formatted_df[meta_cols[:1] + metrics_cols].head(5).to_string(index=False))
    else:
        print("No metric columns found.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export MLflow metrics to CSV")
    
    # By default, use sqlite:///mlflow.db, but since you have an mlruns/ folder, 
    # you might also want to query the local file backend by using 'file:./mlruns'
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db",
                        help="MLflow tracking URI (default: sqlite:///mlflow.db)")
    parser.add_argument("--output", type=str, default="mlflow_metrics.csv",
                        help="Output CSV file path (default: mlflow_metrics.csv)")
    
    args = parser.parse_args()
    
    export_mlflow_metrics_to_csv(args.tracking_uri, args.output)
