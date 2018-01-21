# Text processing with spaCy
```
import spacy
import pandas as pd
import itertools as it
nlp = spacy.load('en')
parsed_text = nlp(sample_text)
```
### Sentence detection and segmentation
```
for num, sentence in enumerate(parsed_text.sents):
    print 'Sentence {}:'.format(num + 1)
    print sentence
    print ''
```
### Named Entity detection
```
for num, entity in enumerate(parsed_text.ents):
    print 'Entity {}:'.format(num + 1), entity, '-', entity.label_
    print ''
```
### Part of speech tagging
```
token_text = [token.orth_ for token in parsed_text]
token_pos = [token.pos_ for token in parsed_text]
pd.DataFrame(zip(token_text, token_pos),
             columns=['token_text', 'part_of_speech'])
```
### Stemming/Lemmatization, Relative Frequency and shape analysis
```
token_lemma = [token.lemma_ for token in parsed_text]
token_prob  = [token.prob for token in parsed_text]
token_shape = [token.shape_ for token in parsed_text]
pd.DataFrame(zip(token_text, token_prob, token_lemma, token_shape),
             columns=['token_text', 'token_prob', 'token_lemma', 'token_shape'])
```
