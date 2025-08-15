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

##print(classification_report(y_test, y_pred))

test=['Congratulations! You have won a lottery of $1000. Click here to claim your prize.',
        'Meeting at 10 AM tomorrow in the conference room.',
        'Your account has been compromised. Please reset your password immediately.',
        'Get a free trial of our new product. Limited time offer!']

res=pipe.predict(test)
visual={0: 'Not Spam', 1: 'Spam'}
for message, label in zip(test, res):
    print(f"{visual[label]}\t{message}\n")
