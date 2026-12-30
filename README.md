# 📩 SMS Spam Message Filter
### Machine Learning-Based Spam Detection System

## 1. Project Overview

The SMS Spam Message Filter is a machine learning-based classification system designed to identify unwanted, fraudulent, and promotional SMS messages.

A mobile company wants to protect its users from fake offers, lottery notifications, suspicious promotional messages, and unwanted SMS communication.

Our solution uses **Multinomial Naive Bayes with TF-IDF feature extraction** to classify incoming messages into two categories:

- **Spam (1):** Unwanted or potentially fraudulent messages.
- **Ham (0):** Legitimate messages.

The system provides a REST API that allows a frontend application to submit SMS messages and receive real-time classification results.

## 2. Problem Statement

A mobile company wants to prevent users from receiving fake offer and lottery messages. Using a labelled SMS dataset, develop a machine learning model that reads a new message and determines whether it is Spam or Ham.

## 3. Proposed Solution

We developed a text classification pipeline using Natural Language Processing and supervised machine learning.

The system:
1. Accepts an SMS message as input.
2. Converts the message into numerical features using TF-IDF.
3. Applies a trained Multinomial Naive Bayes classifier.
4. Predicts whether the message is Spam or Ham.
5. Returns the prediction along with spam and ham probabilities through a REST API.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Feature extraction | TF-IDF |
| Classification algorithm | Multinomial Naive Bayes |
| Hyperparameter tuning | GridSearchCV |
| Backend API | FastAPI |
| API testing | Swagger UI |
| Development environment | Google Colab |
| API exposure | ngrok |
| Version control | GitHub |

## 5. Dataset Description

We used a labelled SMS spam dataset containing legitimate and spam messages.

**Original dataset size:** 5,572 records.

### Dataset preparation

- Removed duplicate messages.
- Checked missing values.
- Examined message length and word count.
- Investigated outliers using the IQR method.
- Identified conflicting labels.
- Preserved the original class distribution without oversampling or undersampling.

### Class distribution after duplicate removal

| Category | Records | Percentage |
|---|---:|---:|
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |
| Total | 5,169 | 100% |

We retained the natural class distribution because legitimate messages are expected to be more frequent than spam messages.

### Dataset features

| Column | Description |
|---|---|
| message_id | Unique message identifier |
| label | Original class label |
| message | SMS text |
| label_encoded | Numerical target (Ham = 0, Spam = 1) |
| message_length | Number of characters |
| word_count | Number of words |

## 6. Data Preprocessing and Feature Extraction

### TF-IDF Vectorization

Text messages cannot be directly processed by traditional machine learning algorithms. Therefore, we used Term Frequency–Inverse Document Frequency (TF-IDF) to convert SMS text into numerical feature vectors.

Our selected configuration:

- Maximum features: 5,000
- Minimum document frequency: 1
- N-gram range: (1, 2)
- Maximum document frequency: 0.95
- Lowercase conversion: Enabled
- Normalization: L2

Both unigrams and bigrams are considered to capture individual words and useful two-word combinations.

### Train-Test Split

We divided the dataset using stratified sampling:

- Training data: 80% (4,135 messages)
- Testing data: 20% (1,034 messages)

Stratification preserves the class distribution across both sets.

## 7. Machine Learning Algorithm

### Multinomial Naive Bayes

We selected Multinomial Naive Bayes because it is suitable for text classification using word-based numerical features.

The classifier uses Bayes' theorem to estimate the probability of a message belonging to each class.

### Hyperparameter Optimization

We experimented with different smoothing values and TF-IDF configurations using GridSearchCV with five-fold stratified cross-validation.

**Best configuration:**

| Parameter | Optimized value |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Alpha | 0.1 |
| Maximum features | 5,000 |
| Minimum document frequency | 1 |
| N-gram range | (1, 2) |
| Cross-validation folds | 5 |

Best cross-validation F1-score: **0.9367**

## 8. Model Evaluation Results

The optimized model achieved the following results on the held-out test split:

| Metric | Result |
|---|---:|
| Accuracy | 98.45% |
| Spam Precision | 98% |
| Spam Recall | 90% |
| Spam F1-score | 94% |
| Ham Precision | 99% |
| Ham Recall | 100% |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 900 | 3 |
| Spam | 13 | 118 |

### Performance Interpretation

- 900 legitimate messages were correctly classified.
- 118 spam messages were successfully detected.
- 3 legitimate messages were incorrectly identified as spam.
- 13 spam messages were missed.

Spam recall is particularly important because the system aims to detect as many unwanted messages as possible while minimizing false positives.

## 9. Backend API Implementation

We developed a REST API using FastAPI to make the trained ML pipeline accessible to frontend applications.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks API availability |
| POST | `/predict` | Classifies an SMS message |

### Request Example

```json
{
  "message": "Congratulations! You won a free lottery prize. Claim now!"
}
```

### Response Example

```json
{
  "message": "Congratulations! You won a free lottery prize. Claim now!",
  "prediction": "Spam",
  "spam_probability": 0.98,
  "ham_probability": 0.02
}
```

*Probability values are illustrative.*

The API uses the saved TF-IDF and Naive Bayes pipeline to process incoming messages without retraining the model.

## 10. System Architecture

```text
User / Frontend
      |
      v
SMS Message Input
      |
      v
FastAPI REST API
      |
      v
Saved ML Pipeline
      |
      v
TF-IDF Vectorization
      |
      v
Multinomial Naive Bayes
      |
      v
Spam / Ham Prediction
      |
      v
Probability Response
      |
      v
Frontend Result Display
```

## 11. Current Deployment

The trained model and FastAPI backend were executed using Google Colab and exposed through ngrok.

- Model development: Google Colab
- Model storage: Joblib (.pkl)
- API framework: FastAPI
- Public API access: ngrok tunnel
- API documentation: Swagger UI (`/docs`)

**Note:** The current ngrok URL is temporary and depends on the active Colab runtime. Permanent hosting is a planned deployment step.

## 12. Key Highlights

- Real-world SMS spam detection problem.
- Natural class distribution preserved.
- TF-IDF-based text feature extraction.
- Multinomial Naive Bayes classification.
- Five-fold cross-validation and hyperparameter optimization.
- 98.45% test accuracy.
- 90% spam recall.
- REST API integration for frontend applications.
- Probability-based classification output.

## 13. Future Enhancements

- Deploy the backend on a permanent cloud hosting platform.
- Integrate the API with a responsive web or mobile application.
- Introduce URL and suspicious phone-number analysis.
- Improve recognition of SMS abbreviations and unusual spellings.
- Evaluate the model on newer and more diverse SMS datasets.
- Add monitoring and periodic model updates.
- Explore multilingual spam detection.

## 14. Conclusion

The SMS Spam Message Filter demonstrates how machine learning and natural language processing can help identify unwanted and potentially fraudulent messages.

By combining TF-IDF feature extraction with Multinomial Naive Bayes, we developed a classification pipeline that achieved 98.45% accuracy and 90% spam recall on our held-out test dataset.

The FastAPI implementation makes the trained model accessible to external applications, providing a foundation for a practical SMS spam detection solution.

---

**Project Repository:** https://github.com/Santhosh77-git/spam-MF-bac

**Developed using:** Python | Scikit-learn | TF-IDF | Multinomial Naive Bayes | FastAPI
