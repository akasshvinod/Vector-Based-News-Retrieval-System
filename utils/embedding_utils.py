from gensim.models import FastText
import numpy as np
import pandas as pd

def load_fasttext_model(path=None, train_sentences=None, vector_size=300, window=5, min_count=2, sg=1, epochs=10):
    
    if path:
        model = FastText.load(path)
    elif train_sentences is not None:
        model = FastText(
            sentences=train_sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            epochs=epochs,
            workers=4
        )
        print("Custom FastText model trained on your corpus")
    else:
        raise ValueError("Either 'path' or 'train_sentences' must be provided")
    
    return model

def sentence_vector(sentence, model):
    """
    Convert a sentence to a vector by averaging word vectors from a FastText model
    """
    # Ensure consistent lowercase
    words = [w.lower() for w in sentence.split() if w.lower() in model.wv.key_to_index]

    if len(words) == 0:
        return np.zeros(model.vector_size)

    # Use model.wv[w] to access embeddings
    return np.mean([model.wv[w] for w in words], axis=0)

 
def generate_sentence_vectors(df, text_column='text', model=None):
    """
    Generate vectors for all sentences in dataframe
    """
    vectors = []
    for text in df[text_column]:
        vec = sentence_vector(text, model)
        vectors.append(vec)
    return np.array(vectors)