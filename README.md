# Ride-share Fare Prediction Using Machine Learning

## 1. Project Information

- **Student:** OM PATEL
- **University:** Rivier University
- **Program:** MS in Applied Artificial Intelligence
- **Course:** COMP-670-AH2 Big Data Systems
- **Semester:** Fall 2026
- **Professor:** Prof. Dr. Bhumip Khasnabish

## 2. Project Overview

This project uses machine learning to predict ride-share
fares based on pickup and drop-off locations, trip distance,
passenger count, and date and time information.

Two machine learning models are implemented and compared:

- Linear Regression
- Random Forest Regression

The project evaluates both models using five weighted
evaluation criteria to recommend the most suitable model.

## 3. Project Objectives

- Investigate and clean a large ride-share dataset.
- Perform data preprocessing and feature engineering.
- Calculate trip distance using the Haversine formula.
- Train and evaluate two machine learning models.
- Compare the advantages and disadvantages of both models.
- Evaluate model performance using five criteria.
- Visualize model performance and assessment results.
- Recommend the most suitable machine learning model.

## 4. Dataset Information

The original dataset contains 200,000 records and 9 columns.

### Dataset Source

- **Dataset Name:** Uber Fares Dataset
- **Published by:** Yasser H.
- **Platform:** Kaggle
- **License:** CC0 (Public Domain)
- **Source:** https://www.kaggle.com/datasets/yasserh/uber-fares-dataset

The original dataset was renamed from `uber.csv` to
`fare_prediction.csv` for this academic project.

The cleaned and processed datasets were generated using
Python during project development.

### Original Dataset Columns

| Column | Description |
|---|---|
| Unnamed: 0 | Original record index |
| key | Unique trip identifier |
| fare_amount | Trip fare amount |
| pickup_datetime | Pickup date and time |
| pickup_longitude | Pickup longitude |
| pickup_latitude | Pickup latitude |
| dropoff_longitude | Drop-off longitude |
| dropoff_latitude | Drop-off latitude |
| passenger_count | Number of passengers |

## 5. Technologies Used

- Python 3.13
- PyCharm
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Git
- GitHub

## 6. Project Workflow

1. Dataset investigation
2. Data cleaning and preprocessing
3. Feature engineering
4. Training and testing data preparation
5. Machine learning model training
6. Model performance evaluation
7. Overall model assessment
8. Final model recommendation
9. Result visualization

### Functional Flow

```mermaid
flowchart TD
    A[Original Dataset] --> B[Dataset Investigation]
    B --> C[Data Cleaning]
    C --> D[Feature Engineering]
    D --> E[Training and Testing Split]
    E --> F[Linear Regression]
    E --> G[Random Forest Regression]
    F --> H[Model Evaluation]
    G --> H
    H --> I[Overall Model Assessment]
    I --> J[Final Recommendation]
    J --> K[Result Visualization]
```

## 7. Data Cleaning and Preprocessing

The following operations were performed:

- Removed unnecessary columns.
- Removed missing values.
- Removed duplicate records.
- Removed invalid fare amounts.
- Filtered invalid passenger counts.
- Filtered invalid geographical coordinates.
- Converted pickup date and time into datetime format.
- Saved the cleaned dataset.

## 8. Feature Engineering

Additional features were generated to improve model
performance.

- Trip distance in kilometers using the Haversine formula
- Pickup hour
- Pickup day
- Pickup month
- Pickup year
- Day of the week
- Weekend indicator

The final dataset contains 12 input features used for
machine learning model training.

## 9. Machine Learning Models

### Linear Regression

Linear Regression predicts fare amounts by identifying
linear relationships between input features and the
target variable.

**Advantages:**

- Faster training
- Easy to understand and interpret
- Lower computational requirements
- Simple implementation

**Disadvantages:**

- Limited ability to capture complex relationships
- Sensitive to outliers
- Lower predictive performance compared with Random Forest
  in this project

### Random Forest Regression

Random Forest Regression combines multiple decision trees
to generate predictions and capture complex relationships
within the dataset.

**Advantages:**

- Better predictive performance in this project
- Captures nonlinear relationships
- Handles complex data patterns
- Combines multiple decision trees to improve predictions

**Disadvantages:**

- Longer training time
- Higher computational requirements
- More difficult to interpret
- More complex than Linear Regression

## 10. Model Evaluation Criteria

Both models were evaluated using five weighted criteria.

| Evaluation Criterion | Weight |
|---|---:|
| R2 Score | 30% |
| Mean Absolute Error (MAE) | 25% |
| Root Mean Squared Error (RMSE) | 20% |
| Training Speed | 15% |
| Interpretability | 10% |
| **Total** | **100%** |

The dataset was divided into:

- Training dataset: 80%
- Testing dataset: 20%

A random state of 42 was used for reproducibility.

## 11. Results and Final Recommendation

Random Forest Regression demonstrated better predictive
performance, while Linear Regression provided faster
training and greater interpretability.

Based on the five weighted evaluation criteria, Linear
Regression was recommended in the original project run.

Random Forest Regression may be preferred when predictive
performance is the primary requirement.

The detailed model evaluation results are available in:

- `model_comparison.csv`
- `model_assessment.csv`

Training times and overall assessment scores may vary
depending on the computer and execution environment.

## 12. Result Visualization

### Model Performance Comparison

![Model Performance Comparison](model_comparison.png)

### Overall Model Assessment

![Overall Model Assessment](overall_assessment.png)

## 13. Project Structure

```text
Ride_Share_Fare_Prediction/
|
|-- fare_prediction.py
|-- fare_prediction.csv
|-- cleaned_fare_prediction.csv
|-- processed_fare_prediction.csv
|-- model_comparison.csv
|-- model_assessment.csv
|-- model_comparison.png
|-- overall_assessment.png
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## 14. Project Files

| File | Description |
|---|---|
| fare_prediction.py | Complete Python source code |
| fare_prediction.csv | Original dataset |
| cleaned_fare_prediction.csv | Cleaned dataset |
| processed_fare_prediction.csv | Feature-engineered dataset |
| model_comparison.csv | Model performance results |
| model_assessment.csv | Overall model assessment results |
| model_comparison.png | Model performance comparison charts |
| overall_assessment.png | Overall model assessment chart |
| requirements.txt | Required Python libraries |
| .gitignore | Git file exclusion configuration |
| README.md | Project documentation |

## Windows Executable (.exe)

A packaged Windows 64-bit executable is available
for users who want to run the project without
installing Python or its required libraries.

- Version: v1.0.0
- Platform: Windows x64
- Package size: 103.09 MB
- Packaging tool: PyInstaller 6.22.3

### Download

[Download Windows Executable (ZIP)](https://github.com/ompatel-07/Ride_Share_Fare_Prediction/releases/download/v1.0.0/Fare_Prediction_Windows_x64.zip)

[View GitHub Release](https://github.com/ompatel-07/Ride_Share_Fare_Prediction/releases/tag/v1.0.0)

### Execution Instructions

1. Download the ZIP package.
2. Extract the entire ZIP file.
3. Open the Fare_Prediction folder.
4. Open PowerShell in that folder.
5. Execute the following command:

   `.\Fare_Prediction.exe`

6. Wait for the program to complete.
7. View the generated CSV files and charts inside
   the _internal folder.

### Important Notes

- No separate Python installation is required.
- The original dataset is included.
- Do not separate the executable from the _internal folder.
- The executable was successfully tested inside and
  outside the Python virtual environment on the
  development computer.
- Compatibility on other Windows computers has not
  yet been tested.
- Training times may vary depending on system performance.

## 15. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/ompatel-07/Ride_Share_Fare_Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd Ride_Share_Fare_Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the Project

```bash
python fare_prediction.py
```

The program automatically performs dataset investigation,
data cleaning, feature engineering, model training,
model evaluation, and result visualization.

The generated CSV files and charts are saved in the
project folder.

## 16. Future Improvements

- Hyperparameter tuning
- Additional machine learning models
- Cross-validation
- Larger datasets
- Real-time fare prediction
- Traffic and weather data integration
- Interactive prediction dashboard

## 17. Conclusion

This project demonstrates how machine learning and Big Data
analytics techniques can be applied to ride-share fare
prediction.

Both Linear Regression and Random Forest Regression were
successfully implemented and evaluated.

The project highlights the importance of data cleaning,
feature engineering, model evaluation, and selecting an
appropriate machine learning model based on predictive
performance, computational efficiency, and interpretability.

## 18. References

1. Kaggle - Uber Fares Dataset
   https://www.kaggle.com/datasets/yasserh/uber-fares-dataset

2. Python Documentation
   https://docs.python.org/3/

3. Pandas Documentation
   https://pandas.pydata.org/docs/

4. NumPy Documentation
   https://numpy.org/doc/

5. Scikit-learn Documentation
   https://scikit-learn.org/

6. Matplotlib Documentation
   https://matplotlib.org/

7. Creative Commons CC0 License
   https://creativecommons.org/publicdomain/zero/1.0/

## 19. Acknowledgment

AI assistance was used to support conceptual understanding,
code development, debugging, and project documentation.

## 20. Disclaimer

This project was developed for academic and educational
purposes as part of the Big Data Systems course at
Rivier University.

The dataset is listed under the CC0 Public Domain license.

This project is not affiliated with Uber and is not
intended for commercial fare prediction or production
deployment.
