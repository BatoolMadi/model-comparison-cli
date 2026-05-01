import argparse
import logging
import os
import sys
import pandas as pd

# استوردي من ملفك القديم
from model_comparison import (
    load_and_preprocess,
    define_models,
    run_cv_comparison,
    save_comparison_table
)

# -------------------------
# Logging Setup
# -------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# -------------------------
# CLI Arguments
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Model Comparison CLI Tool")

    parser.add_argument("--data-path", required=True,
                        help="Path to dataset CSV")

    parser.add_argument("--output-dir", default="./output",
                        help="Directory to save results")

    parser.add_argument("--n-folds", type=int, default=5,
                        help="Number of CV folds")

    parser.add_argument("--random-seed", type=int, default=42,
                        help="Random seed")

    parser.add_argument("--dry-run", action="store_true",
                        help="Validate pipeline without training")

    return parser.parse_args()

# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()

    logging.info("Starting Model Comparison CLI")

    # create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------------
    # Load Data
    # -------------------------
    try:
        X_train, X_test, y_train, y_test = load_and_preprocess(
            filepath=args.data_path,
            random_state=args.random_seed
        )
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        sys.exit(1)

    logging.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # -------------------------
    # DRY RUN
    # -------------------------
    if args.dry_run:
        logging.info("Running in DRY-RUN mode")

        logging.info(f"Data path: {args.data_path}")
        logging.info(f"Output dir: {args.output_dir}")
        logging.info(f"CV folds: {args.n_folds}")
        logging.info(f"Random seed: {args.random_seed}")

        logging.info(f"Class distribution:\n{y_train.value_counts()}")

        models = define_models()
        logging.info(f"Models to run: {list(models.keys())}")

        return

    # -------------------------
    # Define Models
    # -------------------------
    models = define_models()

    # -------------------------
    # Train & Evaluate
    # -------------------------
    logging.info("Running cross-validation...")

    results_df = run_cv_comparison(
        models,
        X_train,
        y_train,
        n_splits=args.n_folds,
        random_state=args.random_seed
    )

    # -------------------------
    # Save Results
    # -------------------------
    output_path = os.path.join(args.output_dir, "comparison_table.csv")

    save_comparison_table(results_df, output_path)

    logging.info(f"Results saved to {output_path}")

    logging.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()