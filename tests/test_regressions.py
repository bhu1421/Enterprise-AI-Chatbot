import io
import json
import os
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psycopg
from fastapi.testclient import TestClient
from langsmith import Client as LangSmithClient, tracing_context
from langsmith.schemas import LangSmithInfo

from app import aws, graph, main, memory, reranker, retriever
from app.auth import Principal, principal
from app.config import Settings
from worker import ingest


class CitationTests(unittest.TestCase):
    @patch.object(graph, 'require_safe')
    @patch.object(aws, 'get_groq_client')
    def test_checks_claim_against_only_cited_evidence(self, groq, guard):
        messages = groq.return_value.chat.completions.create
        state = {
            'answer': 'The pantry opens at 9 AM. [1]',
            'retrieved_sources': [
                {'index': 1, 'title': 'Pantry policy'}, {'index': 2, 'title': 'Other policy'}
            ],
            'passages': [{'metadata': {'text': 'The pantry opens at 8 AM.'}},
                         {'metadata': {'text': 'The gym opens at 9 AM.'}}],
        }
        messages.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=verdict))])
            for verdict in ('UNSUPPORTED', 'SUPPORTED')
        ]
        self.assertEqual(graph.validate(state)['status'], 'abstained')
        sent = json.loads(messages.call_args.kwargs['messages'][1]['content'])
        self.assertEqual(sent['cited_passages'], {'1': 'The pantry opens at 8 AM.'})
        guard.assert_called_once()
        state['answer'] = 'The pantry opens at 8 AM. [1]'
        self.assertEqual(graph.validate(state)['status'], 'answered')

    def test_retries_an_unverified_answer_once_with_the_same_evidence(self):
        question = "What are the company's working days?"
        passage = 'The standard workweek is Monday to Friday.'
        hits = [{
            'score': 0.8,
            'metadata': {'title': 'Employee handbook', 'page': 1, 'text': passage},
        }]
        first_answer = 'The company works Monday to Saturday. [1]'
        retry_answer = passage + ' [1]'

        for supported in (True, False):
            with self.subTest(retry_supported=supported):
                with (
                    patch.object(graph, 'require_safe'),
                    patch.object(retriever, 'settings', return_value=Settings(_env_file=None, rerank_enabled=False)),
                    patch.object(retriever, 'embed', return_value=[0.1]),
                    patch.object(retriever, 'search', return_value=hits) as search,
                    patch.object(graph, 'answer', side_effect=[first_answer, retry_answer]) as answer,
                    patch.object(graph, 'citations_supported', side_effect=[False, supported]) as verify,
                ):
                    result = graph.chat(Principal('member', 'member', False), question)

                search.assert_called_once()
                self.assertEqual(search.call_args.kwargs["limit"], 5)
                self.assertEqual(answer.call_count, 2)
                self.assertEqual(verify.call_count, 2)
                self.assertEqual(verify.call_args.args, (retry_answer, {'1': passage}))
                if supported:
                    self.assertEqual(result['status'], 'answered')
                    self.assertEqual(result['answer'], retry_answer)
                    self.assertEqual(result['sources'][0]['excerpt'], passage)
                else:
                    self.assertEqual(result['status'], 'abstained')
                    self.assertEqual(result['answer'], aws.ABSTENTION_ANSWER)
                    self.assertEqual(result['sources'], [])


class RerankerTests(unittest.TestCase):
    def test_reranks_only_eligible_chunks_and_rebuilds_citation_indexes(self):
        principal = Principal("member", "member", False)
        hits = [
            {"score": 0.48, "metadata": {"document_id": str(i), "page": i + 1, "text": f"chunk {i}"}}
            for i in range(6)
        ]
        low_score = {"score": 0.47, "metadata": {"text": "below the threshold"}}
        model = Mock()
        model.predict.return_value = [0.1, 0.3, 0.8, 0.8, 0.2, 0.9]
        config = Settings(_env_file=None, rerank_enabled=True, rerank_candidates=8, min_relevance=0.48)

        with (
            patch.object(retriever, "settings", return_value=config),
            patch.object(retriever, "embed", return_value=[0.1]),
            patch.object(retriever, "search", return_value=[*hits, low_score]) as search,
            patch.object(reranker, "get_reranker", return_value=model),
        ):
            result = retriever.retrieve({"question": "question", "principal": principal})

        search.assert_called_once_with(principal.tenant, [0.1], principal.groups, principal.subject, limit=8)
        model.predict.assert_called_once_with(
            [("question", f"chunk {i}") for i in range(6)], batch_size=16, show_progress_bar=False,
        )
        order = [5, 2, 3, 1, 4]
        self.assertEqual(
            result["passages"],
            [{**hits[i], "rerank_score": model.predict.return_value[i]} for i in order],
        )
        self.assertTrue(all("rerank_score" not in hit for hit in hits))
        self.assertEqual([source["document_id"] for source in result["retrieved_sources"]], [str(i) for i in order])
        self.assertEqual([source["index"] for source in result["retrieved_sources"]], list(range(1, 6)))

    @patch.object(reranker, "get_reranker")
    def test_empty_or_single_candidate_does_not_load_the_model(self, load_model):
        self.assertEqual(reranker.rerank("question", []), [])
        hit = {"metadata": {"text": "one passage"}}
        self.assertEqual(reranker.rerank("question", [hit]), [hit])
        load_model.assert_not_called()

    @patch("sentence_transformers.CrossEncoder")
    def test_caches_one_cpu_model(self, cross_encoder):
        reranker.get_reranker.cache_clear()
        self.addCleanup(reranker.get_reranker.cache_clear)
        self.assertIs(reranker.get_reranker(), reranker.get_reranker())
        cross_encoder.assert_called_once_with("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu")

    @patch.object(reranker, "get_reranker")
    def test_reranker_span_redacts_query_and_passages(self, load_model):
        load_model.return_value.predict.return_value = [0.1, 0.9]
        hits = [{"metadata": {"text": "sensitive one"}}, {"metadata": {"text": "sensitive two"}}]
        client = LangSmithClient(api_url="http://127.0.0.1:9", info=LangSmithInfo(), auto_batch_tracing=False)
        finished = []
        with tracing_context(enabled="local", client=client):
            reranker.rerank("sensitive query", hits, langsmith_extra={"on_end": finished.append})

        span, = finished
        self.assertEqual(span.name, "ATLAS reranker")
        self.assertEqual(span.inputs, {"candidate_count": 2})
        self.assertFalse(span.outputs)
        self.assertIsNotNone(span.end_time)


@unittest.skipUnless(os.getenv('ATLAS_TEST_DATABASE_URL'), 'Requires a disposable PostgreSQL database')
class DatabaseRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.url = os.environ['ATLAS_TEST_DATABASE_URL']
        schema = Path(__file__).resolve().parents[1] / 'infra' / 'schema.sql'
        with psycopg.connect(cls.url) as conn:
            conn.execute(schema.read_text(encoding='utf-8'))

    def setUp(self):
        self.settings = Settings(_env_file=None, database_url=self.url, s3_bucket='fixture')
        self.tenant = str(uuid.uuid4())
        self.member = Principal('member', 'member', False, tenant=self.tenant)
        self.admin = Principal('admin', 'admin', True, tenant=self.tenant)
        self.user = self.member
        main.app.dependency_overrides[principal] = lambda: self.user
        self.addCleanup(main.app.dependency_overrides.pop, principal)
        self.enterContext(patch('app.db.settings', return_value=self.settings))
        self.client = self.enterContext(TestClient(main.app))

    def document(self, status='pending'):
        document_id = uuid.uuid4()
        with psycopg.connect(self.url) as conn:
            conn.execute(
                """INSERT INTO documents(id,tenant_id,title,owner_sub,allowed_groups,s3_key,status)
                   VALUES (%s,%s,'Fixture','admin',ARRAY['workspace'],%s,%s)""",
                (document_id, self.tenant, f'{document_id}.txt', status),
            )
        return str(document_id)

    def test_feedback_updates_and_survives_room_deletion(self):
        room = uuid.uuid4()
        answer_id = memory.save_turn(self.tenant, 'member', room, 'Question', 'Answer')
        for rating in (1, 1, -1):
            response = self.client.post('/api/feedback', json={'answer_id': answer_id, 'rating': rating, 'note': 'Note'})
            self.assertEqual(response.status_code, 200, response.text)
        path = f'/api/conversations/{room}/messages'
        self.assertEqual(self.client.get(path).json()['messages'][-1]['feedback'], {'rating': -1, 'note': 'Note'})
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.user = self.admin
        self.assertEqual(self.client.get('/api/admin/metrics').json()['feedback'], [{'rating': -1, 'total': 1}])

    def test_document_filter_is_applied_before_pagination(self):
        older = self.document('retired')
        with psycopg.connect(self.url) as conn:
            conn.execute(
                """INSERT INTO documents(id,tenant_id,title,owner_sub,allowed_groups,s3_key,status)
                   SELECT id,%s,'Ready','admin',ARRAY['workspace'],id::text,'ready'
                   FROM (SELECT gen_random_uuid() AS id FROM generate_series(1,101)) docs""",
                (self.tenant,),
            )
        self.user = self.admin
        first = self.client.get('/api/documents').json()
        second = self.client.get('/api/documents?page=2').json()
        retired = self.client.get('/api/documents?status=retired').json()
        self.assertEqual(len(first['documents']), 100)
        self.assertTrue(first['has_more'])
        self.assertEqual(len(second['documents']), 2)
        self.assertFalse(second['has_more'])
        self.assertEqual([doc['id'] for doc in retired['documents']], [older])
        self.user = self.member
        self.assertEqual(self.client.get('/api/documents?status=retired').json()['documents'], [])

    def test_failed_upload_retries_and_cleans_up(self):
        self.user = self.admin
        document_id = self.document()
        storage = Mock()
        storage.get_object.side_effect = lambda **kwargs: {'ContentLength': 6, 'Body': io.BytesIO(b'Policy')}
        with (
            patch.object(main, 'settings', return_value=self.settings),
            patch.object(ingest, 'settings', return_value=self.settings),
            patch.object(main, 'client', return_value=storage),
            patch.object(ingest, 'client', return_value=storage),
            patch.object(ingest, 'embed', return_value=[0.0]),
            patch.object(ingest, 'upsert', side_effect=RuntimeError('Fixture failure')) as upsert,
            patch.object(main, 'delete_vectors') as delete_vectors,
        ):
            response = self.client.post('/api/documents/complete', json={'document_id': document_id})
        self.assertEqual(response.status_code, 422)
        self.assertIn('re-upload', response.json()['detail'])
        self.assertEqual(upsert.call_count, 2)
        delete_vectors.assert_called_once_with(self.tenant, document_id)
        storage.delete_object.assert_called_once_with(Bucket='fixture', Key=f'{document_id}.txt')
        self.assertEqual(self.client.get('/api/documents').json()['documents'], [])
