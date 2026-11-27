# CodeAlpha_EDA_Titanic
**CodeAlpha Data Analytics Internship - Task 2: Exploratory Data Analysis**

## Objective
Explore the Titanic passenger dataset to find what influenced survival, check data quality, and test hypotheses statistically.

## What the script does
1. Lists the questions to answer before analysing
2. Inspects structure, data types and summary statistics
3. Finds missing values, duplicates and outliers (IQR rule)
4. Cleans a copy of the data (age filled by class and sex median)
5. Univariate and bivariate analysis with charts and a correlation matrix
6. Hypothesis tests: chi-square (sex, class), Welch t-test (fare), Mann-Whitney U (age)

## Key findings
- About 38% of passengers survived
- Women survived far more than men; 1st class far more than 3rd class
- Children had better survival than other age groups
- Fare is right-skewed with extreme outliers; age is about 20% missing

## How to run
```
pip install -r requirements.txt
python eda_titanic.py
```
Charts and the cleaned CSV are saved in `outputs/`.

**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy
