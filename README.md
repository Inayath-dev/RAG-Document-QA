# Document Question Answering (RAG)

Upstart Interns | AI Internship - Task 03: Retrieval-augmented answers

This Python project answers questions from text documents using Gemini. It shows the answer, source file, chunk number and retrieved passages. When there is not enough information, it returns `Not in the documents.`

## How it works

1. Read the text files in the `documents` folder.
2. Split paragraphs into chunks of up to 75 words, with a 15-word overlap for longer paragraphs.
3. Create semantic vectors using Gemini's `gemini-embedding-001` model.
4. Embed the question and calculate cosine similarity using NumPy.
5. Retrieve up to three relevant chunks (similarity of at least 0.40).
6. Ask Gemini to select exact supporting text from those chunks. Check the returned quotes and print the answer with citations.

The program uses an in-memory index instead of a vector database to keep the project simple. The three sample documents contain fictional policies for demonstration purposes.

## Setup and run

Requirements: Python 3.10 or newer, internet access and a Gemini API key with access to the embedding and generation models.

Open the project folder in VS Code, then run these commands in PowerShell:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and enter your API key and a Gemini text-generation model available to your account. You can reuse the model that works in your previous Gemini project, or check [Google AI Studio](https://aistudio.google.com/). API availability and quotas depend on your account. Do not share your API key or commit `.env` to GitHub.

Run the program:

```powershell
python main.py
```

Type a question and press Enter. Type `exit` to stop. To ask a single question:

```powershell
python main.py --question "What are the library opening hours?"
```

On macOS or Linux, replace `Copy-Item .env.example .env` with `cp .env.example .env`.

## Example output (from a live test)

```text
DOCUMENT QUESTION ANSWERING
Creating Gemini embeddings...
Indexed 9 chunks from local text documents.

Question (or exit): When does the library open?

Answer: The library opening hours are 9 AM to 5 PM from Monday to Friday. [library.txt, chunk 1]

Retrieved passages:
[library.txt, chunk 1] Similarity: 0.769
The library opening hours are 9 AM to 5 PM from Monday to Friday. The library is closed on Sunday.
[lab.txt, chunk 1] Similarity: 0.696
The computer lab has 40 computers. The computer lab opens at 8 AM on weekdays.
[library.txt, chunk 3] Similarity: 0.652
Students need a college identity card to borrow books. Reference books can only be read inside the library.
```

Actual passages and similarity scores depend on the API results.

For an unsupported question, the following response was also observed in a live test (retrieved passages omitted here for brevity):

```text
Question (or exit): Who invented the telephone?

Answer: Not in the documents.
```

The program still displays retrieved passages when available, even if they do not contain the answer.

## Questions to try

| Question | Expected answer |
| --- | --- |
| What are the library opening hours? | 9 AM to 5 PM, Monday to Friday |
| When does the library open? | Same opening hours, with a citation |
| How many computers does the computer lab have? | 40 computers |
| What is the sample internship final project submission deadline? | 20 December 2026 (fictional sample date) |
| What is the library phone number? | Not in the documents. |
| What are the library opening hours on Saturday? | Not in the documents. |
| Who invented the telephone? | Not in the documents. |

## Testing

```powershell
python -m unittest -v
```

All 12 automated tests passed on Windows with Python 3.13. They cover document loading, chunk overlap, vector retrieval, ranking, quote validation and the missing-information response. They use simulated Gemini responses, so the tests do not require an API key. They do not measure real semantic retrieval accuracy or guarantee that every unsupported question will be rejected.

### Live Gemini test results (11 December 2026)

The program indexed nine chunks and was tested using a real Gemini API connection.

| Question type | Result |
| --- | --- |
| Direct questions | 3/3 correct |
| Rephrased questions | 3/3 correct |
| Related but missing information | 3/3 correctly rejected |
| Unrelated questions | 2/2 correctly rejected |
| Request to ignore the documents | 1/1 correctly rejected |
| Question asking for opening hours and phone number | Partially answered |

12 out of 13 distinct test questions were fully correct. The compound question returned the opening hours with a citation but did not explicitly state that the phone number was missing. One temporary API server error interrupted the test session; restarting the program allowed the remaining questions to be tested successfully. These are results from a small sample, not a general accuracy benchmark.

## Design choices

I kept the project as a terminal application with plain text documents and an in-memory index so the retrieval process is easy to understand. I chose semantic embeddings instead of keyword matching so that differently worded questions can find the same passage. Returning exact quotes with source labels makes it easier to check each answer against the original documents.

## Use your own documents

Add UTF-8 `.txt` files to `documents/` and restart the program. Remove the sample files if they are no longer needed. The program sends document text and questions to Google, so only use content you have permission to share. Do not publish sensitive documents in a public repository.

## Limitations

- Supports text files only, and is intended for small collections of documents.
- The similarity threshold is a simple heuristic, not a confidence score.
- Gemini selects exact quotes instead of writing a new explanation. Quote validation prevents invented quotes, but cannot guarantee that the selected quote fully answers a question.
- Questions with multiple parts may return only a supported portion without explicitly identifying the missing information.
- Requires internet access, an API key and available API quota. The index is rebuilt at startup.
- A temporary API error can end the session. Run `python main.py` again to restart.

## Files

```text
main.py           - RAG pipeline and terminal interface
documents/      - sample text documents
test_main.py     - automated tests
requirements.txt - Python dependencies
.env.example     - API configuration template
.gitignore       - excludes secrets and generated files
README.md        - setup instructions and explanation
```

Reference: [Gemini embeddings documentation](https://ai.google.dev/gemini-api/docs/embeddings).
