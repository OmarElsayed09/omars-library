"""Offline HTTP journey with an actual PDF and Arabic text in isolated storage."""
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient
import api
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.hybrid import HybridRetriever


class UploadJourneyTests(unittest.TestCase):
    def test_pdf_and_arabic_upload_with_scoped_citations(self):
        pdf = Path(__file__).resolve().parents[1] / 'evaluation' / 'lectures' / 'MIT18_06S10_L01.pdf'
        if not pdf.exists():
            self.skipTest('Bundled MIT lecture PDF is not available')
        collection = chromadb.EphemeralClient().create_collection('journey-' + uuid.uuid4().hex)
        index = BM25Index()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = root / 'docs'
            docs.mkdir()
            fake = SimpleNamespace(message=SimpleNamespace(content='See the retrieved evidence [1].'))
            with patch.object(api, 'CHAT_DB_PATH', root / 'chat.sqlite3'), \
                 patch.object(api.agent, 'DOCS_DIR', docs), \
                 patch.object(api.agent, 'collection', collection), \
                 patch.object(api.agent, 'bm25_index', index), \
                 patch.object(api.agent, 'hybrid_retriever', HybridRetriever(index)), \
                 patch.object(api.agent, 'embed', side_effect=lambda texts: [[1.0, 0.0] for _ in texts]), \
                 patch.object(api.agent.ollama_client, 'chat', return_value=fake), \
                 patch.dict(os.environ, {'BILINGUAL_QUERY': 'false'}), TestClient(api.app) as client:
                response = client.post('/api/documents/upload', files=[
                    ('files', ('lecture.pdf', pdf.read_bytes(), 'application/pdf')),
                    ('files', ('arabic.txt', 'الورشة في قاعة النيل بالمكتبة'.encode('utf-8'), 'text/plain')),
                ])
                self.assertEqual(response.status_code, 200, response.text)
                chat = client.post('/api/chats').json()['id']
                english = client.post(f'/api/chats/{chat}/messages', json={'message': 'linear algebra lecture', 'source': 'lecture.pdf'}).json()
                self.assertTrue(english['sources'])
                self.assertEqual(english['sources'][0]['source'], 'lecture.pdf')
                self.assertGreaterEqual(english['sources'][0]['page'], 1)
                arabic = client.post(f'/api/chats/{chat}/messages', json={'message': 'قاعة الورشة بالمكتبة', 'source': 'arabic.txt'}).json()
                self.assertTrue(arabic['sources'])
                self.assertEqual(arabic['sources'][0]['source'], 'arabic.txt')
                self.assertIn('قاعة النيل', arabic['sources'][0]['content'])
