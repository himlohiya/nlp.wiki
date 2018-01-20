ref : https://github.com/skipgram/modern-nlp-in-python/blob/master/executable/Modern_NLP_in_Python.ipynb

# Modern NLP in Python

# - Or -

# What you can learn about food by analyzing a million Yelp reviews

This tutorial features an end-to-end data science & natural language processing pipeline, starting with raw data and running through preparing, modeling, visualizing, and analyzing the data. We'll touch on the following points:

* A tour of the dataset
* Introduction to text processing with spaCy
* Automatic phrase modeling
* Topic modeling with LDA
* Visualizing topic models with pyLDAvis
* Word vector models with word2vec
* Visualizing word2vec with t-SNE

### The Yelp Dataset

The [Yelp Dataset](https://www.yelp.com/dataset_challenge/) is a dataset published by the business review service Yelp for academic research and educational purposes.

```
import os
import codecs

data_directory = os.path.join('..', 'data','yelp_dataset_challenge_academic_dataset')
businesses_filepath = os.path.join(data_directory,'yelp_academic_dataset_business.json')
review_json_filepath = os.path.join(data_directory,'yelp_academic_dataset_review.json')

with codecs.open(businesses_filepath, encoding='utf_8') as f:
    first_business_record = f.readline()

with codecs.open(review_json_filepath, encoding='utf_8') as f:
    first_review_record = f.readline()
    
print first_business_record
print first_review_record
```

* Read in each business record and convert it to a Python dict
* Filter out business records that aren't about restaurants (i.e., not in the "Restaurant" category)
* Create a frozenset of the business IDs for restaurants, which we'll use in the next step

```
import json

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
intermediate_directory = os.path.join('..', 'intermediate')

review_txt_filepath = os.path.join(intermediate_directory,'review_text_all.txt')
```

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