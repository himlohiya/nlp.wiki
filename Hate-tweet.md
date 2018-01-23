Detecting hate speech in tweets using bag-of-trick models and bi-LSTM networks.

### A tour of the dataset
Download and configure the data.world package (you can get an API key [here](https://data.world/))
```
pip install datadotworld
dw configure
```
Fetch the dataset provided by [Davidson et al. (2017)](https://github.com/t-davidson/hate-speech-and-offensive-language):
```
import datadotworld as dw
import numpy as np
import os
import random
from utils import clean

query = """SELECT does_this_tweet_contain_hate_speech, tweet_text
               FROM twitter_hate_speech_classifier_dfe_a845520"""
result = dw.query('crowdflower/hate-speech-identification', query)
df = result.dataframe

def translate(label):
    translation = {
        'The tweet contains hate speech': '__label__hate',
        'The tweet uses offensive language but not hate speech': '__label__offensive',
        'The tweet is not offensive': '__label__none'
    }
    return translation[label]

def split(df, treshold=0.8):
    mask = np.random.rand(len(df)) < treshold
    train, test = df[mask], df[~mask] 
    return (train, test) 

df.columns = ['label', 'text']
df['label'] = df['label'].apply(translate)
df['text'] = df['text'].apply(clean)
```
Create data directory with files
* tweets (full dataset)
* tweets_train (training set)
* tweets_test (test set).
```
os.makedirs('data', exist_ok=True)
df.to_csv('data/tweets', sep='\t', index=False, header=False)

train, test = split(df)
train.to_csv('data/tweets_train', sep='\t', index=False, header=False)
test.to_csv('data/tweets_test', sep='\t', index=False, header=False)
```
### Training the bag-of-tricks model
```
pip install cython
pip install fasttext
```
Train the fastText model: create a file classifier.bin in the bin/ directory.
```
import fasttext
import os

os.makedirs('bin', exist_ok=True)
classifier = fasttext.supervised('data/tweets_train', 'bin/classifier')
```
Check Models Results
```
result = classifier.test('data/tweets_test')
print('Precision: {}'.format(result.precision))
print('Recall: {}'.format(result.recall))
print('Number of examples: {}'.format(result.nexamples))
```