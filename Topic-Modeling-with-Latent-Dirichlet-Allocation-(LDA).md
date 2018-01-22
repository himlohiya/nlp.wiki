Topic modeling can be used to describe and summarize the documents in a corpus according to a set of "topics". 

Document is represented as a vector of token counts. 
There are two layers in this model
* Documents and tokens 
* Size or dimensionality of the document vectors is the number of tokens in the corpus vocabulary. 

This approach has a number of disadvantages:
* Document vectors tend to be large (one dimension for each token -> lots of dimensions).
* They also tend to be very sparse. Any given document only contains a small fraction of all tokens in the vocabulary, so most values in the document's token vector are 0.
* The dimensions are fully independent from each other — there's no sense of connection between related tokens.

LDA injects a third layer into this conceptual model. 
* Documents are represented as a mixture of a pre-defined number of topics.
* Topics are represented as a mixture of the individual tokens in the vocabulary. 
* The number of topics is a model hyperparameter selected by the practitioner. 

LDA makes a prior assumption that the (document, topic) and (topic, token) mixtures follow Dirichlet probability distributions. This assumption encourages documents to consist mostly of a handful of topics, and topics to consist mostly of a modest set of the tokens.
![](https://camo.githubusercontent.com/c9c0a5734a0327838cb98052f4197d2f195b28f2/68747470733a2f2f73332e616d617a6f6e6177732e636f6d2f736b69706772616d2d696d616765732f4c44412e706e67)

LDA is fully unsupervised. 
The topics are "discovered" automatically from the data by trying to maximize the likelihood of observing the documents in your corpus. 

Gensim offers a high-performance parallelized implementation of LDA with its LdaMulticore class.
```
from gensim.corpora import Dictionary, MmCorpus
from gensim.models.ldamulticore import LdaMulticore
import pyLDAvis
import pyLDAvis.gensim
import warnings
import cPickle as pickle
```
```
trigram_reviews = LineSentence(trigram_reviews_filepath)

# learn the dictionary by iterating over all of the reviews
trigram_dictionary = Dictionary(trigram_reviews)
    
# filter tokens that are very rare or too common from
# the dictionary (filter_extremes) and reassign integer ids (compactify)
trigram_dictionary.filter_extremes(no_below=10, no_above=0.4)
trigram_dictionary.compactify()

trigram_dictionary.save(trigram_dictionary_filepath)
```
LDA uses bag-of-words model. In the bag-of-words model, a document is represented by the counts of distinct terms that occur within it. Additional information, such as word order, is discarded.


