# Freight Rate Prediction Challenge

End-to-end machine learning pipeline for predicting truckload freight rates (`posted_rate`) across U.S. lanes, validated via chronological out-of-time backtesting and evaluated on 12,000 future loads (`2025-11-01` to `2025-12-31`).

## Repository Structure

```text
├── data/
│   ├── train_test.csv                      # 48,000 labeled historical loads (Jan–Oct 2025)
│   ├── validation.csv                      # 12,000 unlabeled target loads (Nov–Dec 2025)
│   ├── validation_predictions_template.csv # Submission template
│   └── december_chart_inputs.csv           # 31-day December 2025 fixed-lane schedule
├── src/
│   ├── features.py                         # Data cleaning, imputation & 42 spatial/temporal features
│   ├── validate.py                         # Expanding-window chronological holdout benchmark
│   ├── train_and_predict.py                # 3-seed GBDT ensemble training & prediction export
│   └── generate_report.py                  # Builds Freight_Rate_ML_Report.docx with chart
├── scorer_results/
│   └── candidate_december.png              # Generated December 2025 rate curve
├── score.py                                # Official validation & chart generation script
├── validation_predictions.csv              # Final 12,000 load predictions
├── requirements.txt                        # Python dependencies
└── README.md
