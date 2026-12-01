# final_project

# ✈️ FlightIQ Analytics

### Predict smarter. Travel better.

An interactive machine learning application for flight delay
prediction, aviation analytics, and explainable artificial intelligence.

## Project Overview

FlightIQ Analytics investigates how machine learning can be
used to predict flight arrival delays and support informed
decisions within the aviation industry.

The application provides two prediction modes:

- **Pre-Departure Prediction:** Estimates arrival delays using
  scheduled flight information and historical patterns.
- **Post-Departure Prediction:** Incorporates actual departure
  delay to generate more accurate arrival delay estimates.

The project evaluates traditional machine learning, deep
learning, foundation models, feature engineering, hyperparameter
optimization, and explainable AI.

## Business Case

Flight delays create significant challenges for passengers,
airlines, and airport operators, including:

- Increased operational costs
- Missed connecting flights
- Passenger dissatisfaction
- Inefficient resource allocation
- Scheduling disruptions

FlightIQ aims to support better travel planning and operational
decision-making through data-driven delay predictions.

### Target Audience

- Airlines and operational planning teams
- Airport operators
- Passengers and travel planners
- Aviation analysts and researchers

## Dataset

The project uses historical United States flight data from 2015.

| Dataset Statistic | Value |
|---|---:|
| Original sampled flights | 50,164 |
| Cleaned flights | 45,095 |
| Airlines | 14 |
| Origin airports | 314 |
| Average arrival delay | 5.18 minutes |
| Delayed flights | 19.53% |

### Data Sources

- flights_sample.csv
- airlines.csv
- airports.csv

Data cleaning and preprocessing were performed using Python
and Pandas.

## Application Features

### 1. Homepage

Introduces the business case, dataset, methodology, prediction
modes, final model results, and project limitations.

### 2. Data Visualization

Interactive visualizations explore historical flight delay
patterns, airline performance, airport performance, and
temporal trends.

### 3. Flight Prediction

Users can generate pre-departure arrival delay predictions
using multiple machine learning models.

The application automatically estimates flight distance and
scheduled duration from historical route information.

Input validation prevents unrealistic flight combinations.

### 4. Explainable AI

SHAP is used to investigate model behavior and identify
the features influencing flight delay predictions.

### 5. Hyperparameter Tuning

Gradient Boosting hyperparameters were optimized through
eight experiments tracked using Weights & Biases.

### 6. Live Flight Prediction

Users can manually enter a known actual departure delay
to generate an updated arrival delay prediction.

The application also estimates arrival time and the
amount of delay recovered during the flight.

This feature does not connect to a real-time flight API.

### 7. Model Performance

Compares traditional machine learning models, deep learning,
foundation models, statistical baselines, and advanced
feature engineering experiments.

## Machine Learning Models

The following models were investigated:

- Linear Regression
- Ridge Regression
- Random Forest
- Gradient Boosting
- Histogram Gradient Boosting
- Deep Neural Network
- TabPFN Foundation Model

Statistical baselines were included to determine whether
machine learning provided meaningful improvements over
simpler prediction methods.

## Feature Engineering

### Pre-Departure Features

- Airline
- Origin airport
- Destination airport
- Month
- Day
- Day of week
- Scheduled departure hour
- Scheduled arrival hour
- Scheduled flight duration
- Flight distance
- Weekend indicator

### Advanced Feature Engineering

Additional experiments investigated historical airline
and route performance.

### Post-Departure Features

The post-departure model additionally incorporates:

- Actual departure delay
- Scheduled average flight speed

Actual departure delay is only used in the post-departure
prediction mode because it is unavailable before departure.

## Foundation Model: TabPFN

TabPFN was evaluated as a pretrained foundation model
designed for tabular machine learning tasks.

Due to computational limitations, TabPFN was trained using
a subset of 1,000 observations.

Five machine learning models and a mean baseline were
evaluated on a common sample of 100 validation flights.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| TabPFN | 23.48 | 41.03 | 0.0198 |
| Random Forest | 23.57 | 39.39 | 0.0969 |
| Linear Regression | 23.90 | 40.60 | 0.0404 |
| Mean Baseline | 24.09 | 41.54 | -0.0047 |
| Deep Neural Network | 24.30 | 40.56 | 0.0425 |
| Gradient Boosting | 24.52 | 41.53 | -0.0039 |

TabPFN achieved the lowest MAE in this preliminary
comparison, while Random Forest achieved the highest R².

These results are preliminary validation results and
should not be interpreted as final test performance.

## Hyperparameter Optimization

Weights & Biases was used to track eight Gradient
Boosting hyperparameter experiments.

The following parameters were investigated:

- Number of estimators
- Learning rate
- Maximum tree depth

### Best Configuration

| Hyperparameter | Value |
|---|---:|
| Number of estimators | 50 |
| Learning rate | 0.05 |
| Maximum depth | 1 |

### Optimization Results

| Metric | Original Model | Tuned Model |
|---|---:|---:|
| MAE | 21.30 | 20.72 |
| RMSE | 35.77 | 35.41 |
| R² | -0.0521 | -0.0310 |

Hyperparameter optimization reduced MAE by approximately
2.76%.

Although tuning improved performance, the results
demonstrated the limitations of predicting exact arrival
delays using scheduled flight information alone.

## Explainable AI

SHAP (SHapley Additive exPlanations) was used to evaluate
feature contributions and improve model interpretability.

Important pre-departure features included:

- Scheduled arrival hour
- Scheduled departure hour
- Month
- Airline

Explainable AI provides insight into model behavior rather
than establishing causal relationships between features
and flight delays.

## Final Model Selection

Exploratory analysis identified a strong positive
correlation of approximately 0.947 between actual
departure delay and arrival delay.

This motivated the development of a separate
post-departure prediction model.

### Post-Departure Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 8.26 | 11.69 | 0.8873 |
| Random Forest | 8.54 | 13.00 | 0.8606 |
| Gradient Boosting | 8.57 | 11.90 | 0.8832 |
| Deep Neural Network | 8.59 | 11.72 | 0.8866 |
| Departure Delay Baseline | 10.26 | 13.33 | 0.8535 |

Linear Regression was selected based on its validation
MAE, interpretability, and computational efficiency.

## Final Held-Out Test Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean Baseline | 23.15 | 43.35 | -0.0008 |
| Median Baseline | 20.36 | 44.18 | -0.0395 |
| Departure Delay Baseline | 10.82 | 14.20 | 0.8926 |
| Linear Regression | 8.85 | 12.78 | 0.9130 |

### Final Model Achievements

- Test R²: 0.913
- Test MAE: 8.85 minutes
- Test RMSE: 12.78 minutes
- MAE reduction versus mean baseline: 61.8%
- MAE reduction versus departure delay baseline: 18.2%

The final model explains approximately 91.3% of the
variance in arrival delays on the held-out test set.

This does not mean that 91.3% of individual predictions
are correct.

## Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between predicted
and actual arrival delays.

Lower values indicate better performance.

### Root Mean Squared Error (RMSE)

Measures prediction error while placing greater emphasis
on large errors.

Lower values indicate better performance.

### R-Squared (R²)

Measures how much of the variation in the target variable
is explained by the model.

Higher values generally indicate better performance.

## Key Findings

1. Scheduled flight information alone has limited
   predictive power for estimating exact arrival delays.

2. More complex machine learning models do not
   necessarily outperform simpler models.

3. Hyperparameter optimization can improve performance,
   but cannot fully compensate for missing information.

4. Actual departure delay is highly informative when
   predicting arrival delay.

5. Linear Regression outperformed more complex models
   in post-departure validation MAE.

6. The final model improved upon both statistical
   baselines and the departure delay baseline.

7. Prediction accuracy depends heavily on which
   information is available at prediction time.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning |
| Streamlit | Interactive web application |
| Plotly | Interactive visualizations |
| SHAP | Explainable AI |
| TabPFN | Foundation model |
| Weights & Biases | Experiment tracking |
| Joblib | Model serialization |
| GitHub | Version control |
| GitHub Codespaces | Development environment |

## Repository Structure

    final_project/
    |
    |-- app.py
    |-- README.md
    |-- requirements.txt
    |-- .gitignore
    |
    |-- flights_sample.csv
    |-- cleaned_flights.csv
    |-- airlines.csv
    |-- airports.csv
    |
    |-- data_cleaning.py
    |-- train_models.py
    |-- train_tabpfn.py
    |-- tune_models.py
    |-- train_advanced_models.py
    |
    |-- model_results.csv
    |-- model_comparison.csv
    |-- tuning_results.csv
    |-- advanced_model_results.csv
    |-- tabpfn_training_data.csv
    |
    |-- models/
    |   |-- linear_regression.pkl
    |   |-- random_forest.pkl
    |   |-- gradient_boosting.pkl
    |   |-- deep_neural_network.pkl
    |   |-- advanced_best_model.pkl
    |   |-- historical_features.pkl
    |   |-- live_best_model.pkl
    |   |-- live_model_metadata.pkl
    |
    |-- pages/
        |-- Data Visualization
        |-- Flight Prediction
        |-- Explainable AI
        |-- Hyperparameter Tuning
        |-- Live Flight Prediction
        |-- Model Performance

The structure above highlights the principal project files.

## Installation and Usage

### 1. Clone the Repository

    git clone https://github.com/clairebears11/final_project.git

### 2. Navigate to the Project

    cd final_project

### 3. Install Dependencies

    pip install -r requirements.txt

### 4. Launch the Application

    streamlit run app.py

The application can then be accessed through the local
Streamlit URL.

The saved traditional machine learning models do not
require retraining to generate predictions.

TabPFN may require additional authentication, model
downloads, and computational resources on first use.

## Application Deployment

FlightIQ Analytics is deployed on Streamlit Community Cloud.

[Launch FlightIQ Analytics](https://flightiq-analytics.streamlit.app/)

The application can be accessed directly through a web browser
without installing Python or running the repository locally.

## Limitations

- The dataset represents historical flight operations
  from 2015.
- The application does not retrieve real-time flight data.
- Weather, mechanical disruptions, and live airport
  congestion are not directly incorporated.
- Pre-departure predictions have limited accuracy.
- Post-departure predictions require actual departure delay.
- TabPFN training was restricted by computational resources.
- Different experimental stages may use different data
  subsets and evaluation partitions.
- Historical test performance does not guarantee equivalent
  performance on future flights.
- Input validation uses practical heuristics and does not
  independently verify actual flight schedules.

## Future Improvements

- Integrate real-time flight tracking APIs.
- Incorporate weather and airport congestion data.
- Expand training to more recent flight datasets.
- Introduce prediction intervals and uncertainty estimates.
- Improve pre-departure delay classification.
- Evaluate model performance across different airlines
  and airports.
- Investigate additional foundation models.

## Conclusion

FlightIQ Analytics demonstrates the application of machine
learning to a real-world aviation problem.

Through data exploration, feature engineering, model
comparison, foundation models, hyperparameter optimization,
and explainable AI, the project investigates the relationship
between information availability and predictive performance.

The final post-departure Linear Regression model achieved
a held-out test R² of 0.913 and an MAE of 8.85 minutes,
demonstrating the value of incorporating actual departure
information into arrival delay predictions.

The project also highlights the importance of statistical
baselines, interpretability, appropriate model evaluation,
and transparent communication of limitations.

---

**FlightIQ Analytics**

Machine Learning Final Project | New York University
