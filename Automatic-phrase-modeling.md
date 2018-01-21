Learning combinations of tokens that together represent meaningful multi-word concepts. 

We turn to the indispensible gensim library to help us with phrase modeling — the Phrases class in particular. 

For phrase modeling some iterative data transformation needed. Our roadmap for data preparation includes:

* First-order phrase modeling -> apply first-order phrase model to transform sentences
```
unigram_sentences = LineSentence(unigram_sentences_filepath)
bigram_model = Phrases(unigram_sentences)
bigram_model.save(bigram_model_filepath)
with codecs.open(bigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for unigram_sentence in unigram_sentences:
        bigram_sentence = u' '.join(bigram_model[unigram_sentence])
        f.write(bigram_sentence + '\n')
```
* Second-order phrase modeling -> apply second-order phrase model to transform sentences
```
trigram_model = Phrases(bigram_sentences)
trigram_model.save(trigram_model_filepath)
with codecs.open(trigram_sentences_filepath, 'w', encoding='utf_8') as f:
    for bigram_sentence in bigram_sentences:
        trigram_sentence = u' '.join(trigram_model[bigram_sentence])
        f.write(trigram_sentence + '\n')