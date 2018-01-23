```
import spacy
import pandas as pd
import itertools as it
nlp = spacy.load('en')
parsed_text = nlp(sample_text)
```
#### Sentence detection and segmentation
```
for num, sentence in enumerate(parsed_text.sents):
    print 'Sentence {}:'.format(num + 1)
    print sentence
    print ''
```
#### Named Entity detection
```
for num, entity in enumerate(parsed_text.ents):
    print 'Entity {}:'.format(num + 1), entity, '-', entity.label_
    print ''
```
#### Part of speech tagging
```
token_text = [token.orth_ for token in parsed_text]
token_pos = [token.pos_ for token in parsed_text]
pd.DataFrame(zip(token_text, token_pos),
             columns=['token_text', 'part_of_speech'])
```
#### Stemming/Lemmatization, Relative Frequency and shape analysis
```
token_lemma = [token.lemma_ for token in parsed_text]
token_prob  = [token.prob for token in parsed_text]
token_shape = [token.shape_ for token in parsed_text]
pd.DataFrame(zip(token_text, token_prob, token_lemma, token_shape),
             columns=['token_text', 'token_prob', 'token_lemma', 'token_shape'])
```
#### Let's add some stopwords.
```
my_stop_words = [u'say', u'\'s', u'Mr', u'be', u'said', u'says', u'saying']
for stopword in my_stop_words:
    lexeme = nlp.vocab[stopword]
    lexeme.is_stop = True
```
### Helper functions for text normalization
* Iterate over line in the text.txt
* Segment the text into individual sentences
* Remove punctuation and excess whitespace
* Lemmatize the text
```
def punct_space(token):
    # eliminate tokens that are pure punctuation or whitespace
    return token.is_punct or token.is_space

def parse_line(filename):
    # read line from the file and un-escape the original line breaks in the text
    with codecs.open(filename, encoding='utf_8') as f:
        for text_line in f:
            yield text_line.replace('\\n', '\n')            

def lemmatized_sentence_corpus(filename):
    # lemmatize the text, and yield sentences
    for parsed_line in nlp.pipe(parse_line(filename),batch_size=10000, n_threads=4):
        for sent in parsed_line.sents:
            yield u' '.join([token.lemma_ for token in sent if not punct_space(token)])

for sentence in lemmatized_sentence_corpus(text.txt):
    print(sentence)
```