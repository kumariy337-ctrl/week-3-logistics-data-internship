# Predictive Modeling for Demand Forecasting in Logistics

## Project Overview
This project uses machine learning to predict monthly demand in logistics using historical supply-chain data.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Models Used
1. Linear Regression
2. Decision Tree Regressor

## Model Evaluation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4373.28 | 5725.93 | -0.7648 |
| Decision Tree | 4870.00 | 6065.97 | -0.9806 |

Linear Regression performed better than the Decision Tree in this experiment.

## Project Outputs
- Monthly demand visualization
- Actual vs. predicted demand comparison
- Model prediction results
- Detailed project report

## How to Run
1. Install the required libraries:
   `pip install pandas numpy matplotlib seaborn scikit-learn`
2. Place the dataset in the project folder.
3. Run `python demand_forecasting.py`.
4. Run `python model_training.py`.

## Conclusion
The project demonstrates data preprocessing, feature engineering, machine learning, and model evaluation for logistics demand forecasting.
