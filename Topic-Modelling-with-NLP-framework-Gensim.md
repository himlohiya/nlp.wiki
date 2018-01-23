ref : https://github.com/bhargavvader/personal/tree/master/notebooks/text_analysis_tutorial

https://www.youtube.com/watch?v=ZkAFJwi-G98

```
pip install numpy
pip install scipy
pip install gensim
pip install spacy
pip install matplotlib
pip install pyLDAvis
```

```
import matplotlib.pyplot as plt
import gensim
import numpy as np
import spacy

from gensim.models import CoherenceModel, LdaModel, LsiModel, HdpModel
from gensim.models.wrappers import LdaMallet
from gensim.corpora import Dictionary
import pyLDAvis.gensim

import os, re, operator, warnings
warnings.filterwarnings('ignore')  # Let's not pay heed to them right now
%matplotlib inline
```

### A tour of the dataset
Lee corpus which is a shortened version of the [Lee Background Corpus](http://www.socsci.uci.edu/~mdlee/lee_pincombe_welsh_document.PDF).

### Data cleaning and Setting up of corpus.
```
from spacy.en import English
nlp = spacy.load("en")
```
let's add some stopwords. 
```
my_stop_words = [u'say', u'\'s', u'Mr', u'be', u'said', u'says', u'saying']
for stopword in my_stop_words:
    lexeme = nlp.vocab[stopword]
    lexeme.is_stop = True
```
Lets get lemma and remove stop words
```
doc = nlp(text)
texts, article = [], []
for w in doc:
    # if it's not a stop word or punctuation mark, add it to our article!
    if w.text != '\n' and not w.is_stop and not w.is_punct and not w.like_num:
        article.append(w.lemma_)
    # if it's a new line, it means we're onto our next document
    if w.text == '\n':
        texts.append(article)
        article = []
```
Creating a bigram model and modifying our corpus accordingly.
```
bigram = gensim.models.Phrases(texts)
texts = [bigram[line] for line in texts]
```
Bag of Words
```
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]
```

### Topic Modeling - 

##### LSI (Latent Semantic Indeixing)
Works by decomposing the original matrix of words to maintain key topics.

Gensim's implementation uses an SVD.
```
lsimodel = LsiModel(corpus=corpus, num_topics=10, id2word=dictionary)
lsimodel.show_topics(num_topics=5)  # Showing only the top 5 topics
```
##### HDP (Hierarchical Dirichlet process)
Unsupervised topic model which figures out the number of topics on it's own.
```
hdpmodel = HdpModel(corpus=corpus, id2word=dictionary)
hdpmodel.show_topics()
```
##### LDA (Latent Dirichlet Allocation)
```
ldamodel = LdaModel(corpus=corpus, num_topics=10, id2word=dictionary)
ldamodel.show_topics()
``` 

### Visualizing topic models with pyLDAvis
```
pyLDAvis.enable_notebook()
pyLDAvis.gensim.prepare(ldamodel, corpus, dictionary)
```
### Topic Coherence
Topic Coherence is a new gensim functionality where we can identify which topic model is 'better'.
```
lsitopics = [[word for word, prob in topic] for topicid, topic in lsimodel.show_topics(formatted=False)]

hdptopics = [[word for word, prob in topic] for topicid, topic in hdpmodel.show_topics(formatted=False)]

ldatopics = [[word for word, prob in topic] for topicid, topic in ldamodel.show_topics(formatted=False)]
```
```
lsi_coherence = CoherenceModel(topics=lsitopics[:10], texts=texts, dictionary=dictionary, window_size=10).get_coherence()

hdp_coherence = CoherenceModel(topics=hdptopics[:10], texts=texts, dictionary=dictionary, window_size=10).get_coherence()

lda_coherence = CoherenceModel(topics=ldatopics, texts=texts, dictionary=dictionary, window_size=10).get_coherence()
```
```
def evaluate_bar_graph(coherences, indices):
    """
    Function to plot bar graph.
    
    coherences: list of coherence values
    indices: Indices to be used to mark bars. Length of this and coherences should be equal.
    """
    assert len(coherences) == len(indices)
    n = len(coherences)
    x = np.arange(n)
    plt.bar(x, coherences, width=0.2, tick_label=indices, align='center')
    plt.xlabel('Models')
    plt.ylabel('Coherence Value')
```
```
evaluate_bar_graph([lsi_coherence, hdp_coherence, lda_coherence],
                   ['LSI', 'HDP', 'LDA'])
```