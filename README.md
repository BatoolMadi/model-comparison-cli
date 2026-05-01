# Model Comparison CLI Tool

A command-line tool to compare multiple machine learning models using stratified cross-validation and save evaluation results.

---

## 📦 Installation

1. Clone the repository:

```bash
git clone <your-repo-url>
cd model-comparison-cli
Install dependencies:
pip install -r requirements.txt

### Usage

Run the script from the command line:

python compare_models.py --data-path data/telecom_churn.csv


### Arguments
Argument	Type	Description
--data-path	Required	Path to input dataset (CSV)
--output-dir	Optional (default: ./output)	Directory to save results
--n-folds	Optional (default: 5)	Number of cross-validation folds
--random-seed	Optional (default: 42)	Random seed for reproducibility
--dry-run	Flag	Validate pipeline without training

### Example Commands
✅Normal Run
python compare_models.py --data-path data/telecom_churn.csv
✅ Dry Run (No Training)
python compare_models.py --data-path data/telecom_churn.csv --dry-run


### Output

The script saves results to the specified output directory (default: ./output):

comparison_table.csv → Model performance metrics

### Features
Compare 6 machine learning models
Stratified 5-fold cross-validation
Logging instead of print statements
Dry-run mode for validation
Automatic output directory creation

### Error Handling
Exits with an error if dataset path is invalid
Validates input data before training

### Project Structure
model-comparison-cli/
│
├── compare_models.py
├── model_comparison.py
├── requirements.txt
├── README.md
└── output/

### Notes

This project demonstrates how to convert a notebook-based machine learning workflow into a production-ready CLI tool.