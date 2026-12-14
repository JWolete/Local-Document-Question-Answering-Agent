# Local Document Question-Answering Agent

**Course Final Project**

**Project Partners:** Jaiden Wolete and Reuben Odedairo

## Project Description

This project is a local document question-answering system developed using Python, Apache Spark, and Spark NLP. It processes a text document and allows users to ask natural-language questions about its contents.

The system uses natural-language processing and information retrieval techniques to identify and return relevant passages from the document. If the answer cannot be found, the system returns "NOT FOUND."

## Technologies Used

- Python 3.11
- Apache Spark
- PySpark 3.5.3
- Spark NLP 5.5.3
- NumPy 1.26.4
- TF-IDF and cosine similarity
- Named Entity Recognition (NER)

## Project Files

- `agent.py` – Main application and built-in tests.
- `document.txt` – Sample knowledge document.
- `requirements.txt` – Required Python dependencies.
- `README.md` – Project documentation and instructions.

## Installation

1. Install Python 3.11 and Java 17.
2. Clone or download this repository.
3. Open a terminal in the project directory.
4. Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

5. Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Tests

Run the built-in test questions using:

```bash
python agent.py --test
```

## Running the Application

Start the interactive question-answering system:

```bash
python agent.py
```

Enter a question when prompted. Type `exit` to quit.

## Testing Results

The application includes 13 predefined test questions. The project team successfully ran the tests in its local Python 3.11 environment.

## Dataset Note

The supplied `document.txt` contains fictional sample information about Horizon Technology Research Center. It is used for demonstrating and testing the question-answering system.

## Project Partners

- Jaiden Wolete
- Reuben Odedairo
