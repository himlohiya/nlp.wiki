Learning combinations of tokens that together represent meaningful multi-word concepts. 

When model encounters two tokens in new text that identifies as a phrase, it will merge the two into a single new token.

Gensim library to help us with phrase modeling — the Phrases class in particular. 
```
from gensim.models import Phrases
from gensim.models.word2vec import LineSentence
```
For phrase modeling some iterative data transformation needed. Our roadmap for data preparation includes:
* Segment text of complete reviews into sentences & normalize text
* First-order phrase modeling -> apply first-order phrase model to transform sentences
* Second-order phrase modeling -> apply second-order phrase model to transform sentences
* Apply text normalization and second-order phrase model to text of complete reviews
### First-order phrase modeling -> apply first-order phrase model to transform sentences
```
bigram_model_filepath = "bigram_model"
bigram_sentences_filepath = "bigram_sentences.txt"

unigram_sentences = LineSentence(text.txt)
bigram_model = Phrases(unigram_sentences)
bigram_model.save(bigram_model_filepath)
with codecs.open(bigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for unigram_sentence in unigram_sentences:
        bigram_sentence = u' '.join(bigram_model[unigram_sentence])
        f.write(bigram_sentence + '\n')
```
* Second-order phrase modeling -> apply second-order phrase model to transform sentences
```
trigram_model_filepath = "trigram_model"
trigram_sentences_filepath = "trigram_sentences.txt"

bigram_sentences = LineSentence(bigram_sentences_filepath)
trigram_model = Phrases(bigram_sentences)
trigram_model.save(trigram_model_filepath)
with codecs.open(trigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for bigram_sentence in bigram_sentences:
        trigram_sentence = u' '.join(trigram_model[bigram_sentence])
        f.write(trigram_sentence + '\n')