"""
Text preprocessing module for SMS spam detection.
Handles cleaning and normalization of text data.
"""

import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


def clean_text(text):
    """
    Clean and preprocess text data.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Join back to string
    cleaned_text = ' '.join(tokens)
    
    return cleaned_text


def preprocess_dataframe(df, text_column='message'):
    """
    Apply text cleaning to a DataFrame column.
    
    Args:
        df (pandas.DataFrame): Input dataframe
        text_column (str): Name of column containing text
        
    Returns:
        pandas.DataFrame: DataFrame with cleaned text
    """
    df_copy = df.copy()
    df_copy[text_column] = df_copy[text_column].apply(clean_text)
    return df_copy
