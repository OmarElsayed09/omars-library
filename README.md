# Omar’s Library

A local assistant for asking questions about your documents in Arabic or English. Upload a file, choose what to search, and open the cited PDF page to check the answer. Your documents, chat history, and model inference stay on your machine with the default local setup.

The API has no user authentication: keep it bound to localhost and avoid exposing it to untrusted users. A configured remote Ollama host changes the default local-inference privacy assumption. Retrieved citations are navigation aids, not proof that the answer is supported; check the source.

## Reviewer walkthrough

1. Start the API and frontend using the commands below.
2. Import the [Atlas sample](examples/atlas.md), select it, and ask “Which room is the Atlas workshop in?” Check that the excerpt actually names the room. Try the same question in Arabic.
3. For PDF page links, use one of the lecture PDFs described in the [evaluation notes](evaluation/RESULTS.md).

**Engineering decision.** The selected document limits retrieval and conversation context. This prevents answers from silently borrowing evidence from a different file. The evaluation notes distinguish page retrieval from answer correctness.

### Reproduce the bilingual upload walkthrough

The isolated test uploads an English PDF and Arabic Markdown, asks about each document, checks the expected room code, and verifies that the PDF citation points to page 2 and that the preview serves the original bytes. It also checks that the app reports insufficient evidence for an organizer phone number absent from the PDF.

With pytest and PyMuPDF installed in the project environment and Ollama serving `bge-m3` and `qwen2.5:3b`, run:

```powershell
$env:LIVE_SCOPE_DEMO='1'
$env:OLLAMA_MODEL='qwen2.5:3b'
$env:OLLAMA_CPU_ONLY='1'
$env:OLLAMA_NUM_CTX='2048'
python -m pytest -q tests/test_document_scope.py
```

The run passed three checks, two using live Ollama and one using a test double. This uses small synthetic fixtures through the API; it does not measure general answer quality or exercise browser controls.

## What it does

- Reads PDF, DOCX, CSV, text, Markdown, and supported source files.
- Combines keyword search (BM25) with semantic search (bge-m3 and ChromaDB).
- Shows cited excerpts and links to PDF pages.

## Screenshots

**Answer with page citations**

![Assembly lecture answer with links to the original PDF pages](screenshots/answer-and-sources.png)

**Start a conversation**

![Omar’s Library start screen with document selection and the message composer](screenshots/omars-library-workspace.png)

## Run locally on Windows

Install Python 3.11+, Node.js 22.12+, and Ollama. With Ollama running, open PowerShell in the project folder:

```powershell
ollama pull qwen2.5:latest
ollama pull bge-m3
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window, from the project folder:

```powershell
cd frontend
npm ci
npm run dev
```

Open [the local app](http://127.0.0.1:5173/). Import a file from **Your library**, select it next to the message box, and ask a question. You can try [this sample document](examples/atlas.md).

## Project notes

- React and TypeScript power the interface. FastAPI serves the API, and SQLite stores chat history.
- See [.env.example](.env.example) for settings. To load a copied `.env` file, add `--env-file .env` to the Uvicorn command.
- See the [evaluation notes](evaluation/RESULTS.md) for retrieval and answer-quality results.

## Checks

For machines with limited memory, pull `qwen2.5:3b` and set
`OLLAMA_MODEL=qwen2.5:3b` and `OLLAMA_NUM_CTX=4096` before starting the API.
Set `OLLAMA_CPU_ONLY=true` if Ollama fails with a CUDA error. CPU inference
can be slower.

Run `python -m unittest discover -s tests` from the project folder with the
virtual environment active. From `frontend`, run `npm run lint` and
`npm run build`.

In the audit environment, 47 backend tests ran successfully with two live-Ollama tests skipped; tests used separate temporary storage and mocked model calls. Frontend lint and production build passed. See the evaluation notes for measured answer-quality limitations rather than interpreting test success as evidence of answer accuracy.

A separate opt-in local test ran an Arabic question against two isolated sample documents with the installed bge-m3 and qwen2.5:3b models. Both synchronous and streaming source selection checks passed; one initial model call returned HTTP 500 before the test completed. This smoke test does not establish general answer accuracy. Upload batches are validated before files are written; files created by a failed indexing request are removed.

An additional isolated HTTP journey uploaded a bundled English MIT PDF and a small synthetic Arabic text file; source selection and the PDF page metadata passed with mocked embeddings and generation. The separate live test uses sample text documents and Arabic questions, not PDF upload.
