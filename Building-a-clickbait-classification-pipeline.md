ref : https://github.com/cytora/clickbait-workshop/blob/master/tutorial.ipynb

https://www.youtube.com/watch?v=NfaHA17CxrI

Classifier to detect clickbait from the article text and roll out the classifier into an app.
```
import pandas as pd
%matplotlib inline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from utils.plotting import print_top_features
from sklearn.model_selection import cross_val_predict
from utils.plotting import pipeline_performance
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV

vectorizer = CountVectorizer()
svc = LinearSVC()
```
Load in the data and get a broad overview of the data.
```
df = pd.read_csv('./data/training_data.csv')
df['full_content'] = df.description + ' ' + df.title
```
We'll create a pipeline with two steps:
* Transform textual data to a bag of words vector
* Predict label from the bag of words vector
```
steps = (
    ('vectorizer', CountVectorizer()),
    ('classifier', LinearSVC())
)
pipeline = Pipeline(steps)
```
Scikit-learn's train and test split shuffles our data and splits it into two sets.
```
training, testing = train_test_split(
    df,                # The dataset we want to split
    train_size=0.7,    # The proportional size of our training set
    stratify=df.label, # The labels are used for stratification
    random_state=400   # Use the same random state for reproducibility
)
```
Now we're ready to train!
```
pipeline = pipeline.fit(training.title, training.label)
```
Example
```
pipeline.predict(["10 things you need to do..."])
```
### Introspect our model
```
print_top_features(pipeline, n_features=10)
```
### Evaluating our model
```
predicted_labels = cross_val_predict(pipeline, training.title, training.label)
pipeline_performance(training.label, predicted_labels)
```
Inspect those samples that we got wrong.
```
training[training.label != predicted_labels]
```

### Improving the model
Use title and descritption
```
predicted_labels = cross_val_predict(pipeline, training.full_content, training.label)
pipeline_performance(training.label, predicted_labels)
```
TfidfVectorizer Transformer
```
steps = (
    ('vectorizer', TfidfVectorizer()),
    ('classifier', LinearSVC())
)
pipeline = Pipeline(steps)

predicted_labels = cross_val_predict(pipeline, training.full_content, training.label)
pipeline_performance(training.label, predicted_labels)
```
Some parameters we can fiddle:
* stop_words - we can ignore certain words.
* ngram_range - We could also try pairs of words.
* C - the SVM has a property C that performs regularisation
```
gs_params = {
    'vectorizer__stop_words': ['english', None],
    'vectorizer__ngram_range': [(1, 1), (1, 2), (2, 2)],
    'vectorizer__preprocessor': [mask_integers, None],
    'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100]
}
gs = GridSearchCV(pipeline, gs_params, n_jobs=-1)
gs.fit(training.full_content, training.label)
print(gs.best_params_)
print(gs.best_score_)
```
### Testing generality
Check performance on data that we have never seen before?
```
pipeline = gs.best_estimator_
predicted_labels = pipeline.predict(testing.full_content)
pipeline_performance(testing.label, predicted_labels)
```
### Save our classifier using the pickle tool
```
filename = 'classifiers/clickbait_svc_v1'
import pickle
with open(filename, 'wb') as f:
    pickle.dump(pipeline, f)
```
### Load our pre-trained classifier
```
import pickle
CLASSIFIER_PATH = './classifiers/clickbait_svc_v1'
with open(CLASSIFIER_PATH, 'rb') as f:
    classifier = pickle.load(f)
```
combined text field and handle any missing values (NaN values are replaced with empty strings)
```
df = pd.read_csv('./data/all_data.csv')
df['description'] = df['description'].fillna('')
df['title'] = df['title'].fillna('')
df['text'] = df['description'] + df['title']
predicted_labels = classifier.predict(df['text'])
df = df.assign(label=predicted_labels)
```