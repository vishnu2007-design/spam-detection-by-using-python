# SMS Spam Detection Project

A machine learning project for detecting spam SMS messages using Naive Bayes classification and TF-IDF vectorization.

## 📋 Features

- **Text Preprocessing**: Cleans text by removing stopwords, punctuation, and special characters
- **TF-IDF Vectorization**: Converts text to numerical features
- **Naive Bayes Classification**: Fast and effective spam detection
- **Model Training & Evaluation**: Complete pipeline with accuracy and confusion matrix
- **CLI Interface**: Simple command-line interface for making predictions
- **Streamlit Web App**: (Optional) Web interface for easy interaction
- **Jupyter Notebook**: Data analysis and exploration notebook

## 📁 Project Structure

```
sms-spam-project/
│
├── data/
│   └── spam.csv                 # SMS dataset (ham/spam labels)
│
├── notebooks/
│   └── analysis.ipynb           # Data analysis & model training notebook
│
├── src/
│   ├── preprocess.py            # Text preprocessing functions
│   ├── train_model.py           # Model training script
│   └── predict.py               # Prediction module
│
├── model/
│   ├── model.pkl                # Trained Naive Bayes model
│   └── vectorizer.pkl           # Fitted TF-IDF vectorizer
│
├── app.py                       # CLI application
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Installation

1. **Clone or navigate to the project directory:**

   ```bash
   cd sms-spam-project
   ```

2. **Create a virtual environment (optional but recommended):**

   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment:**
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

5. **Download the spam dataset:**
   - Download from: [UCI SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
   - Place the CSV file in the `data/` directory
   - Ensure the file is named `spam.csv`

## 🏋️ Training the Model

Before making predictions, you need to train the model:

```bash
python src/train_model.py
```

This will:

- Load the dataset
- Preprocess text
- Vectorize using TF-IDF
- Train Naive Bayes model
- Save model and vectorizer to `model/` directory

## 💻 Usage

### Option 1: CLI Application

Run the command-line interface:

```bash
python app.py
```

Then enter SMS messages when prompted:

```
>> Congratulations! You've won a free iPhone!
```

The app will output:

```
RESULT: SPAM
Confidence: 95.23%
Spam Probability: 95.23%
```

### Option 2: Streamlit Web App

Run the web interface:

```bash
streamlit run app.py
```

Then open your browser to: `http://localhost:8501`

### Option 3: Jupyter Notebook

For data exploration and analysis:

```bash
jupyter notebook notebooks/analysis.ipynb
```

## 📊 Dataset

The project uses the **UCI SMS Spam Collection** dataset containing:

- 5,574 SMS messages
- 2 classes: Ham (Not Spam) and Spam
- Features: Message text

Dataset columns:

- `label`: "ham" or "spam"
- `message`: The SMS message text

## 📈 Model Performance

The Naive Bayes model typically achieves:

- **Accuracy**: ~95-97%
- **Precision**: ~95-98%
- **Recall**: ~90-95%

## 🔧 Key Components

### preprocess.py

- `clean_text(text)`: Cleans individual text messages
- `preprocess_dataframe(df)`: Applies cleaning to DataFrame

### train_model.py

- `load_data()`: Loads and prepares dataset
- `train_and_save_model()`: Complete training pipeline

### predict.py

- `SpamPredictor`: Class for making predictions
- `predict_spam()`: Quick prediction function

### app.py

- CLI interface for user interaction
- Streamlit web app function

## 📝 Example Usage

```python
from src.predict import predict_spam

# Make a prediction
result = predict_spam("Win free cash now! Click here!")
print(result['prediction'])  # Output: Spam
print(result['confidence'])  # Output: 98.45
```

## 🛠️ Technologies Used

- **Python 3.8+**
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning
- **NLTK**: Natural language processing
- **matplotlib & seaborn**: Data visualization
- **streamlit**: Web interface (optional)
- **Jupyter**: Notebooks for analysis

## 📚 Next Steps

- Improve model with different algorithms (SVM, Random Forest)
- Add deep learning models (Neural Networks)
- Deploy as web service (Flask, FastAPI)
- Create mobile app interface
- Fine-tune hyperparameters

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork, modify, and improve this project!

---

**Created**: 2024
**Status**: Complete & Ready to Use
