import argparse
import re
from pathlib import Path
import sparknlp
from sparknlp.base import DocumentAssembler
from sparknlp.annotator import Tokenizer, Normalizer, Stemmer, WordEmbeddingsModel
from pyspark.ml import Pipeline
from pyspark.ml.feature import StopWordsRemover, HashingTF, IDF
from pyspark.sql import functions as F

TESTS = [
    ('When was the center established?', '2018'),
    ('Where is the research center located?', 'Bowie, Maryland'),
    ('Who is the director?', 'Sarah Mitchell'),
    ('How many researchers does the center employ?', '45 researchers'),
    ('What is the annual research budget?', '$2.5 million'),
    ('What does the center specialize in?', 'artificial intelligence, cybersecurity, and cloud computing'),
    ('What does the center use for large-scale data processing?', 'Apache Spark'),
    ('Which organization partnered with the center?', 'Amazon Web Services'),
    ('How many student internships are offered every year?', '20 student internships'),
    ('When does the center open and close?', '8:00 AM and closes at 6:00 PM'),
    ('When was the phishing detection project launched?', '2024'),
    ('What accuracy did the phishing detection model achieve?', '96 percent'),
    ('What is the cafeteria menu?', 'NOT FOUND'),
]

class DocumentAgent:
    def __init__(self, path):
        self.spark = sparknlp.start()
        self.spark.sparkContext.setLogLevel('ERROR')
        passages = [p.strip() for p in re.split(r'\n\s*\n', Path(path).read_text(encoding='utf-8')) if p.strip()]
        if not passages:
            raise ValueError('Document is empty')
        data = self.spark.createDataFrame(list(enumerate(passages, 1)), ['id', 'text'])
        doc = DocumentAssembler().setInputCol('text').setOutputCol('document')
        tok = Tokenizer().setInputCols(['document']).setOutputCol('token')
        norm = Normalizer().setInputCols(['token']).setOutputCol('normalized').setLowercase(True)
        embeddings = WordEmbeddingsModel.pretrained('glove_100d', 'en').setInputCols(['document','token']).setOutputCol('embeddings')
        stem = Stemmer().setInputCols(["normalized"]).setOutputCol("stemmed")
        # NER is intentionally omitted: its TensorFlow native library can be
        # unavailable on some macOS Java/CPU architectures. Retrieval works without it.
        self.nlp = Pipeline(stages=[doc,tok,norm,stem,embeddings]).fit(data)
        processed = self.prepare(data)
        stop = StopWordsRemover(inputCol='words', outputCol='filtered')
        # Generic document words should not dominate retrieval.
        stop.setStopWords(stop.getStopWords() + ['doe','do','did','mani','much','what','when','where','who','which','wa','thi','ha'])
        tf = HashingTF(inputCol='filtered', outputCol='tf', numFeatures=262144)
        idf = IDF(inputCol='tf', outputCol='features')
        self.model = Pipeline(stages=[stop,tf,idf]).fit(processed)
        self.index = self.model.transform(processed).select('id','text','features').collect()

    def prepare(self, data):
        return self.nlp.transform(data).select('id','text', F.col('stemmed.result').alias('words'))

    def retrieve(self, question):
        q = self.spark.createDataFrame([(0,question)], ['id','text'])
        row = self.model.transform(self.prepare(q)).select('features').first()
        qv = row.features
        ranked = []
        for p in self.index:
            denom = qv.norm(2) * p.features.norm(2)
            similarity = float(qv.dot(p.features) / denom) if denom else 0.0
            ranked.append((similarity, p))
        score, passage = max(ranked, key=lambda x: x[0])
        return passage if score >= 0.10 else None

    def answer(self, question):
        passage = self.retrieve(question)
        if passage is None:
            return 'NOT FOUND', None
        return passage.text, passage.id

    def evaluate(self):
        passed = 0
        for i,(question,expected) in enumerate(TESTS,1):
            answer, source = self.answer(question)
            # Conservative literal check; equivalent paraphrases may require review.
            ok = expected.casefold() in answer.casefold() if expected != 'NOT FOUND' else answer.strip() == expected
            passed += ok
            print(f'{i}. {question}\nExpected: {expected}\nActual: {answer}\nSource: {source} | {"PASS" if ok else "FAIL"}\n')
        print(f'Accuracy: {passed}/{len(TESTS)} = {100*passed/len(TESTS):.2f}%')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--document', default=str(Path(__file__).with_name('document.txt')))
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    agent = DocumentAgent(args.document)
    try:
        if args.test:
            agent.evaluate()
        else:
            while True:
                question = input('Question (exit to quit): ').strip()
                if question.lower() == 'exit': break
                if not question: continue
                answer, source = agent.answer(question)
                print(f'Answer: {answer}\nSource paragraph: {source}')
    finally:
        agent.spark.stop()
