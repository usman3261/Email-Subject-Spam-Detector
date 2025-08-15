from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import  classification_report
import pandas as pd

data=pd.read_csv('spam.csv')
data['spam']=data['Category'].apply(lambda x: 1 if x=='spam' else 0)

X_train, X_test, y_train, y_test = train_test_split(data['Message'], data['spam'], test_size=0.2, random_state=42,stratify=data['spam'])
pipe= Pipeline([
    ('cv', CountVectorizer()),
    ('nb', MultinomialNB())
])

pipe.fit(X_train, y_train)
y_pred=pipe.predict(X_test)

print(classification_report(y_test, y_pred))
