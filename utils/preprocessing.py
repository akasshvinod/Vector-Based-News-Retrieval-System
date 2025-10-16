import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text, remove_stopwords=True, do_lemmatize=True):
    if not isinstance(text, str):
        return ''  # Return empty string instead of True
    
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)  # remove punctuation

    tokens = word_tokenize(text)

    if remove_stopwords:
        tokens = [word for word in tokens if word not in stop_words]

    if do_lemmatize:
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return ' '.join(tokens)

def preprocess_corpus(df, text_columns=['headline', 'short_description']):
    for col in text_columns:
        df[col + '_clean'] = df[col].apply(clean_text)

    # Initialize 'text' column as first cleaned column (converted to string)
    df['text'] = df[text_columns[0] + '_clean'].astype(str)

    # Concatenate other cleaned columns if any
    if len(text_columns) > 1:
        for col in text_columns[1:]:
            df['text'] += ' ' + df[col + '_clean'].astype(str)

    return df
