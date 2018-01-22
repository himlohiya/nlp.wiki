ref : 

https://github.com/skipgram/modern-nlp-in-python/blob/master/executable/Modern_NLP_in_Python.ipynb

https://www.youtube.com/watch?v=6zm9NC9uRkk

### Modern NLP in Python

### - Or -

### What you can learn about food by analyzing a million Yelp reviews

This tutorial features an end-to-end data science & natural language processing pipeline, starting with raw data and running through preparing, modeling, visualizing, and analyzing the data. We'll touch on the following points:

* A tour of the dataset
* Text processing with spaCy
* Automatic phrase modeling
* Topic modeling with LDA
* Visualizing topic models with pyLDAvis
* Word vector models with word2vec
* Visualizing word2vec with t-SNE

### A tour of the dataset

#### The Yelp Dataset
The [Yelp Dataset](https://www.yelp.com/dataset_challenge/) is a dataset published by the business review service Yelp.
```
import os
import codecs
import json
from gensim.models import Phrases
from gensim.models.word2vec import LineSentence

from gensim.corpora import Dictionary, MmCorpus
from gensim.models.ldamulticore import LdaMulticore
import pyLDAvis
import pyLDAvis.gensim
import warnings
import cPickle as pickle
from gensim.models import Word2Vec
```
```
data_directory = os.path.join('..', 'data','yelp_dataset_challenge_academic_dataset')
businesses_filepath = os.path.join(data_directory,'yelp_academic_dataset_business.json')
review_json_filepath = os.path.join(data_directory,'yelp_academic_dataset_review.json')
intermediate_directory = os.path.join('..', 'intermediate')
review_txt_filepath = os.path.join(intermediate_directory,'review_text_all.txt')
unigram_sentences_filepath = os.path.join(intermediate_directory,'unigram_sentences_all.txt')
bigram_model_filepath = os.path.join(intermediate_directory, 'bigram_model_all')
bigram_sentences_filepath = os.path.join(intermediate_directory,'bigram_sentences_all.txt')
trigram_model_filepath = os.path.join(intermediate_directory,'trigram_model_all')
trigram_sentences_filepath = os.path.join(intermediate_directory,'trigram_sentences_all.txt')
trigram_reviews_filepath = os.path.join(intermediate_directory,'trigram_transformed_reviews_all.txt')
trigram_dictionary_filepath = os.path.join(intermediate_directory,'trigram_dict_all.dict')
trigram_bow_filepath = os.path.join(intermediate_directory,'trigram_bow_corpus_all.mm')
lda_model_filepath = os.path.join(intermediate_directory, 'lda_model_all')
LDAvis_data_filepath = os.path.join(intermediate_directory, 'ldavis_prepared')
word2vec_filepath = os.path.join(intermediate_directory, 'word2vec_model_all')
```
* Read in each business record and convert it to a Python dict
* Filter out business records that aren't about restaurants (not in "Restaurant" category)
* Create a frozenset of the business IDs for restaurants, which we'll use in the next step
```
restaurant_ids = set()

# open the businesses file
with codecs.open(businesses_filepath, encoding='utf_8') as f:
    
    # iterate through each line (json record) in the file
    for business_json in f:
        
        # convert the json record to a Python dict
        business = json.loads(business_json)
        
        # if this business is not a restaurant, skip to the next one
        if u'Restaurants' not in business[u'categories']:
            continue
            
        # add the restaurant business id to our restaurant_ids set
        restaurant_ids.add(business[u'business_id'])

# turn restaurant_ids into a frozenset, as we don't need to change it anymore
restaurant_ids = frozenset(restaurant_ids)

# print the number of unique restaurant ids in the dataset
print '{:,}'.format(len(restaurant_ids)), u'restaurants in the dataset.'
```

Next, we will create a new file that contains only the text from reviews about restaurants, with one review per line in the file.

```
review_count = 0

# create & open a new file in write mode
with codecs.open(review_txt_filepath, 'w', encoding='utf_8') as review_txt_file:

    # open the existing review json file
    with codecs.open(review_json_filepath, encoding='utf_8') as review_json_file:

        # loop through all reviews in the existing file and convert to dict
        for review_json in review_json_file:
            review = json.loads(review_json)

        # if this review is not about a restaurant, skip to the next one
        if review[u'business_id'] not in restaurant_ids:
            continue

        # write the restaurant review as a line in the new file
        # escape newline characters in the original review text
        review_txt_file.write(review[u'text'].replace('\n', '\\n') + '\n')
        review_count += 1

print u'''Text from {:,} restaurant reviews written to the new txt file.'''.format(review_count)    
```
### Text processing with spaCy
Helper functions for text normalization
* Iterate over reviews in the review_txt_all.txt we created before
* Segment the reviews into individual sentences
* Remove punctuation and excess whitespace
* Lemmatize the text
```
def punct_space(token):
    # eliminate tokens that are pure punctuation or whitespace
    return token.is_punct or token.is_space

def line_review(filename):
    # read in reviews from the file and un-escape the original line breaks in the text
    with codecs.open(filename, encoding='utf_8') as f:
        for review in f:
            yield review.replace('\\n', '\n')            
```
Lets Check data set after processing reviews with Spacy
```
def lemmatized_sentence_corpus(filename):
    # lemmatize the text, and yield sentences
    for parsed_review in nlp.pipe(line_review(filename),batch_size=10000, n_threads=4):
        for sent in parsed_review.sents:
            yield u' '.join([token.lemma_ for token in sent if not punct_space(token)])

with codecs.open(unigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for sentence in lemmatized_sentence_corpus(review_txt_filepath):
        f.write(sentence + '\n')
```
### Automatic phrase modeling
Learning combinations of tokens that together represent meaningful multi-word concepts. 

Apply first-order phrase model to transform sentences
```
unigram_sentences = LineSentence(unigram_sentences_filepath)
bigram_model = Phrases(unigram_sentences)
bigram_model.save(bigram_model_filepath)
with codecs.open(bigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for unigram_sentence in unigram_sentences:
        bigram_sentence = u' '.join(bigram_model[unigram_sentence])
        f.write(bigram_sentence + '\n')
```
Apply second-order phrase model to transform sentences
```
bigram_sentences = LineSentence(bigram_sentences_filepath)
trigram_model = Phrases(bigram_sentences)
trigram_model.save(trigram_model_filepath)
with codecs.open(trigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for bigram_sentence in bigram_sentences:
        trigram_sentence = u' '.join(trigram_model[bigram_sentence])
        f.write(trigram_sentence + '\n')
```
Run the complete text of the reviews through a pipeline which does normalization, phrase models and remove stopwords.
```
with codecs.open(trigram_reviews_filepath, 'w', encoding='utf_8') as f:
        
    for parsed_review in nlp.pipe(line_review(review_txt_filepath),batch_size=10000, n_threads=4):
            
        # lemmatize the text, removing punctuation and whitespace
        unigram_review = [token.lemma_ for token in parsed_review if not punct_space(token)]
            
        # apply the first-order and second-order phrase models
        bigram_review = bigram_model[unigram_review]
        trigram_review = trigram_model[bigram_review]
            
        # remove any remaining stopwords
        trigram_review = [term for term in trigram_review if term not in spacy.en.STOPWORDS]
            
        # write the transformed review as a line in the new file
        trigram_review = u' '.join(trigram_review)
        f.write(trigram_review + '\n')
```
### Topic modeling with LDA
Describe and summarize the documents in a corpus according to a set of latent "topics"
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
Generate bag-of-words(bow) representations for all reviews and save them as a matrix.
```
def trigram_bow_generator(filepath):
    # yield a bag-of-words representation
    for review in LineSentence(filepath):
        yield trigram_dictionary.doc2bow(review)
```
With the bag-of-words corpus, learn our topic model from the reviews.
```
MmCorpus.serialize(trigram_bow_filepath,trigram_bow_generator(trigram_reviews_filepath))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
        
    # workers => sets the parallelism, and should be
    # set to your number of physical cores minus one
    lda = LdaMulticore(trigram_bow_corpus,num_topics=50,id2word=trigram_dictionary,workers=3)
    lda.save(lda_model_filepath)
```
Inspect topics tokens to understand the patterns the model has discovered in the data.
```
def explore_topic(topic_number, topn=25):
    # On topic number and print out a formatted list of the top terms    
    print u'{:20} {}'.format(u'term', u'frequency') + u'\n'

    for term, frequency in lda.show_topic(topic_number, topn=25):
        print u'{:20} {:.3f}'.format(term, round(frequency, 3))
```
### Visualizing topic models with pyLDAvis
For deeper understanding of the topics - visualize top terms for each topic and how topic, terms related

pyLDAvis includes function to take topic models created with gensim and prepare their data for visualization.
```
LDAvis_prepared = pyLDAvis.gensim.prepare(lda, trigram_bow_corpus,trigram_dictionary)
with open(LDAvis_data_filepath, 'w') as f:
    pickle.dump(LDAvis_prepared, f)
pyLDAvis.display(LDAvis_prepared)
```
### Analyzing our LDA model
Working with domains, topic modeling can help to get such high-level patterns which may be much less obvious.
* 50 direct topics the model has learned
* Restaurant reviewers talk about two main things in their reviews, in general:
1. the food, and 
2. their overall restaurant experience. 

Beyond data exploration, one of the key uses for an LDA model is providing a compact, quantitative description of natural language text.

To use an LDA model to generate a vector representation of new text, you'll need to apply any text preprocessing steps you used on the model's training corpus to the new text, too.

The lda_description(...) function will perform all these steps for us, including printing the resulting topical description of the input text.
```
def get_sample_review(review_number):
    return list(it.islice(line_review(review_txt_filepath),review_number, review_number+1))[0]
```
Text of a new review : 
1. parse it with spaCy,
2. apply text pre-proccessing steps, 
3. create a bag-of-words representation 
4. create an LDA representation, and
5. print a sorted list of the top topics in the LDA representation    
```
def lda_description(review_text, min_topic_freq=0.05):
    
    # parse the review text with spaCy
    parsed_review = nlp(review_text)
    
    # lemmatize the text and remove punctuation and whitespace
    unigram_review = [token.lemma_ for token in parsed_review if not punct_space(token)]
    
    # apply the first-order and secord-order phrase models
    bigram_review = bigram_model[unigram_review]
    trigram_review = trigram_model[bigram_review]
    
    # remove any remaining stopwords
    trigram_review = [term for term in trigram_review if not term in spacy.en.STOPWORDS]
    
    # create a bag-of-words representation
    review_bow = trigram_dictionary.doc2bow(trigram_review)
    
    # create an LDA representation
    review_lda = lda[review_bow]
    
    # sort with the most highly related topics first
    review_lda = sorted(review_lda, key=lambda (topic_number, freq): -freq)
    
    for topic_number, freq in review_lda:
        if freq < min_topic_freq:
            break
            
        # print the most highly related topic names and frequencies
        print '{:25} {}'.format(topic_names[topic_number],round(freq, 3))
```
Lets check new analysis
```
sample_review = get_sample_review(50)
lda_description(sample_review)
```
### Word vector models with word2vec
Train word2vec model using the normalized sentences with our phrase models applied. 

We'll use 100-dimensional vectors, and set up our training process to run for twelve epochs.
```
trigram_sentences = LineSentence(trigram_sentences_filepath)
# initiate the model and perform the first epoch of training
food2vec = Word2Vec(trigram_sentences, size=100, window=5,min_count=20, sg=1, workers=4)
food2vec.save(word2vec_filepath)

# perform another 11 epochs of training
for i in range(1,12):
    food2vec.train(trigram_sentences)
    food2vec.save(word2vec_filepath)

# load the finished model from disk
food2vec = Word2Vec.load(word2vec_filepath)
food2vec.init_sims()

print u'{} training epochs so far.'.format(food2vec.train_count)
```
Let's take a peek at the word vectors our model has learned.
```
# build a list of the terms, integer indices,
# and term counts from the food2vec model vocabulary
ordered_vocab = [(term, voc.index, voc.count) for term, voc in food2vec.vocab.iteritems()]

# sort by the term counts, so the most common terms appear first
ordered_vocab = sorted(ordered_vocab, key=lambda (term, index, count): -count)

# unzip the terms, integer indices, and counts into separate lists
ordered_terms, term_indices, term_counts = zip(*ordered_vocab)

# create a DataFrame with the food2vec vectors as data,
# and the terms as row labels
word_vectors = pd.DataFrame(food2vec.syn0norm[term_indices, :],index=ordered_terms)

word_vectors
```
The first thing we can use them for is to simply look up related words and phrases for a given term of interest.
```
def get_related_terms(token, topn=10):
    # look up the topn most similar terms to token
    for word, similarity in food2vec.most_similar(positive=[token], topn=topn):
        print u'{:20} {}'.format(word, round(similarity, 3))
get_related_terms(u'burger_king')
get_related_terms(u'pasta', topn=20)
```

#### Word algebra!
```
def word_algebra(add=[], subtract=[], topn=1):
    # the vectors associated with the words add= and subtract=, topn most similar terms to the combined vector
    answers = food2vec.most_similar(positive=add, negative=subtract, topn=topn)
    
    for term, similarity in answers:
        print term

# Examples
word_algebra(add=[u'breakfast', u'lunch'])
word_algebra(add=[u'lunch', u'night'], subtract=[u'day'])
word_algebra(add=[u'taco', u'chinese'], subtract=[u'mexican'])
word_algebra(add=[u'bun', u'mexican'], subtract=[u'american'])
word_algebra(add=[u'coffee', u'snack'], subtract=[u'drink'])
```
### Visualizing word2vec with t-SNE
Dimensionality reduction technique to assist with visualizing high-dimensional datasets.
```
from sklearn.manifold import TSNE
tsne_input = word_vectors.drop(spacy.en.STOPWORDS, errors=u'ignore')
tsne_input = tsne_input.head(5000)
tsne_filepath = os.path.join(intermediate_directory,u'tsne_model')
tsne_vectors_filepath = os.path.join(intermediate_directory,u'tsne_vectors.npy')
tsne = TSNE()
tsne_vectors = tsne.fit_transform(tsne_input.values)
    
with open(tsne_filepath, 'w') as f:
    pickle.dump(tsne, f)

pd.np.save(tsne_vectors_filepath, tsne_vectors)
with open(tsne_filepath) as f:
    tsne = pickle.load(f)
    
tsne_vectors = pd.np.load(tsne_vectors_filepath)
tsne_vectors = pd.DataFrame(tsne_vectors,index=pd.Index(tsne_input.index),
                            columns=[u'x_coord', u'y_coord'])
tsne_vectors[u'word'] = tsne_vectors.index
```
##### Plotting with Bokeh
```
from bokeh.plotting import figure, show, output_notebook
from bokeh.models import HoverTool, ColumnDataSource, value

output_notebook()
```
```
# add our DataFrame as a ColumnDataSource for Bokeh
plot_data = ColumnDataSource(tsne_vectors)

# create the plot and configure the
# title, dimensions, and tools
tsne_plot = figure(title=u't-SNE Word Embeddings',
                   plot_width = 800,
                   plot_height = 800,
                   tools= (u'pan, wheel_zoom, box_zoom,'
                           u'box_select, resize, reset'),
                   active_scroll=u'wheel_zoom')

# add a hover tool to display words on roll-over
tsne_plot.add_tools( HoverTool(tooltips = u'@word') )

# draw the words as circles on the plot
tsne_plot.circle(u'x_coord', u'y_coord', source=plot_data,
                 color=u'blue', line_alpha=0.2, fill_alpha=0.1,
                 size=10, hover_line_color=u'black')

# configure visual elements of the plot
tsne_plot.title.text_font_size = value(u'16pt')
tsne_plot.xaxis.visible = False
tsne_plot.yaxis.visible = False
tsne_plot.grid.grid_line_color = None
tsne_plot.outline_line_color = None

# engage!
show(tsne_plot);
```