ref : https://speakerdeck.com/player/36e596fe10c9411693582a6f898560ab?#

https://www.youtube.com/watch?v=tAxrlAVw-Tk

https://gist.github.com/tmylk/690374ba266d90f11bc40221cc6d3d90

```
# get the text of PnP
!wget http://www.gutenberg.org/files/1342/1342-0.txt
```

```
def read_file(file_name):
    with open(file_name, 'r') as file:
        return file.read()#.decode('utf-8')
```

```
# Process `text` with Spacy NLP Parser
#filename = 'data/pride_and_prejudice.txt'
filename = '1342-0.txt'
text = read_file(filename)
```

```
# pre-processing with spacy
import spacy
nlp = spacy.load('en')
processed_text = nlp(text)
```

```
import gensim
from gensim.models import Word2Vec
import gensim, multiprocessing
```

```
processed_sentences = [sent.lemma_.split() for sent in processed_text.sents]
```
```
interchangeable_words_model = Word2Vec(
    sentences=processed_sentences,
    workers=multiprocessing.cpu_count() - 1, # use your cores
    window=2, sg=1)

len(interchangeable_words_model.wv.vocab)
```
Examples
```
for w,sim in interchangeable_words_model.most_similar(u'darcy'):
    print((w, sim))
for w,sim in interchangeable_words_model.most_similar(u'wickham'):
    print((w, sim))
```

```
attributes_of_model = Word2Vec(
    sentences=processed_sentences,
    workers=multiprocessing.cpu_count() - 1, # use your cores
    window=50, sg=1)

len(attributes_of_model.wv.vocab)
```

```
# fasttext
from gensim.models.wrappers import FastText
ft_home = '/gensim/gensim_dependencies/fastText'
ft_path = os.path.join(ft_home, 'fasttext') if ft_home else None

processed_file = 'processed.txt'
with open(processed_file, 'w') as f:
    f.write(" ".join(" ".join(s) for s in processed_sentences))
    

ft_interchangeable = FastText.train(ft_path, processed_file, window=2)
ft_attributes = FastText.train(ft_path, processed_file, window=50)
```



