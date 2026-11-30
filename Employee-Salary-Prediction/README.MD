# Indian Employee Salary Prediction

A Machine Learning project that predicts the estimated annual salary of employees in India based on job title, role family, seniority, experience level, and city.

The project uses multiple regression algorithms, compares their performance, and automatically selects the best-performing model for salary prediction. A Streamlit web application provides an interactive interface for users.

## Project Demo

The application allows users to enter employee details and receive an estimated annual salary in Indian Rupees (INR).

**Sample Prediction:**

- Estimated Annual Salary: ₹5,77,701.04
- Selected Model: Random Forest Regressor

*Note: This is an estimated salary based on the dataset, not a guaranteed salary offer.*

## Project Objectives

- Analyze Indian employee salary data.
- Clean and preprocess the dataset.
- Perform feature engineering and categorical encoding.
- Train and compare multiple regression models.
- Evaluate model performance using regression metrics.
- Save the best-performing model.
- Deploy the model using Streamlit.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Visualization:** Matplotlib
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Visual Studio Code

## Dataset

The project uses an Indian salary dataset containing employee job and salary information.

**Important columns:**

| Column | Description |
|---|---|
| job_title | Employee job title |
| role_family | Job category |
| seniority | Employee seniority level |
| experience_band | Experience range |
| city | Employee work location |
| salary_mid_inr | Target salary in INR |

- Original records: 12,958
- Records after cleaning: 12,906
- Records retained after feature engineering: 12,906
- Target variable: `salary_mid_inr`

## Project Workflow

1. **Data Cleaning:** Handle missing values, duplicates, and invalid salary records.
2. **Feature Engineering:** Group rare categorical values and apply one-hot encoding.
3. **Model Training:** Train four regression algorithms.
4. **Model Evaluation:** Compare models using R², MAE, and RMSE.
5. **Best Model Selection:** Automatically save the best-performing model.
6. **Deployment:** Build an interactive Streamlit application.

## Machine Learning Algorithms

The following algorithms were trained and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

## Model Performance

The models were evaluated using an 80:20 train-test split.

| Model | R² Score | MAE (INR) |
|---|---:|---:|
| Linear Regression | 0.3272 | ₹5,86,988.46 |
| Decision Tree | 0.2877 | ₹5,85,021.14 |
| Random Forest | **0.3502** | ₹5,62,716.80 |
| XGBoost | 0.3361 | ₹5,62,627.63 |

**Selected Model: Random Forest Regressor**

Random Forest achieved the highest R² score among the four tested models.

- R² Score: 0.3502
- MAE: ₹5,62,716.80
- RMSE: ₹10,26,347.66

The evaluation results indicate that the model has room for improvement. Predictions should be treated as estimates.

## Project Structure

```text
Employee-Salary-Prediction/
│
├── app.py
│
├── data/
│   ├── salary_dataset.csv
│   ├── cleaned_salary.csv
│   └── processed_salary.csv
│
├── models/
│   ├── best_model.pkl
│   └── feature_columns.pkl
│
├── output/
│   ├── actual_vs_predicted.png
│   └── residual_plot.png
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluation.py
│
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd Employee-Salary-Prediction
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn xgboost matplotlib joblib streamlit
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## How to Use the Application

1. Open the Streamlit application.
2. Select the employee's job title.
3. Select the role family.
4. Choose the seniority level.
5. Select the experience band.
6. Choose the city.
7. Click **Predict Salary**.
8. View the estimated annual salary in INR.

## Model Evaluation Visualizations

The project generates the following evaluation plots:

- Actual vs Predicted Salary
- Residual Analysis

These visualizations help understand model performance and prediction errors.

## Future Improvements

- Improve model accuracy through hyperparameter tuning.
- Explore additional relevant employee features.
- Test advanced regression algorithms.
- Improve the Streamlit interface.
- Deploy the application to a cloud platform.

## Author

Developed as a Machine Learning project to demonstrate data preprocessing, feature engineering, regression modeling, model evaluation, and application deployment.

---

**Disclaimer:** Salary predictions are based on the available dataset and should not be considered official salary estimates or employment guarantees.