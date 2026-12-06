import logging
import time
from functools import lru_cache
from uuid import UUID

from pinecone import Pinecone, ServerlessSpec

from app.config import settings
from app.db import connection
from app.observability import trace


log = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def index():
    """Return an initialized Pinecone index. Safe for repeated requests in one process."""
    s = settings()
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing from .env")
    if not s.pinecone_index_name:
        raise RuntimeError("PINECONE_INDEX_NAME is missing from .env")
    pc = Pinecone(api_key=s.pinecone_api_key)
    name = s.pinecone_index_name
    # Describe rather than list: avoids listing every index and works for existing indexes.
    try:
        info = pc.describe_index(name)
    except Exception as exc:
        # Only create on an actual 404; never hide auth/network failures.
        if getattr(exc, 'status', None) != 404:
            raise
        log.info('Creating Pinecone index %s (dimension=%d, metric=cosine)', name, s.embed_dim)
        try:
            pc.create_index(name=name, dimension=s.embed_dim, metric='cosine',
                spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region))
        except Exception as create_exc:
            # Another process may have created the index concurrently.
            if getattr(create_exc, 'status', None) != 409:
                raise
        info = pc.describe_index(name)
    if int(info.dimension) != s.embed_dim:
        raise ValueError(f'Pinecone index {name} dimension={info.dimension}, expected {s.embed_dim}. '
                         'Use a different index name or matching EMBED_DIM.')
    if str(info.metric).lower() != 'cosine':
        raise ValueError(f'Pinecone index {name} must use cosine metric, got {info.metric}')
    deadline = time.monotonic() + s.pinecone_ready_timeout
    while not info.status['ready']:
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Pinecone index {name} was not ready within {s.pinecone_ready_timeout}s')
        time.sleep(3)
        info = pc.describe_index(name)
    log.info('Pinecone index %s ready', name)
    return pc.Index(name)

def namespace(tenant):
    return 'tenant-' + tenant


@trace("upsert")
def upsert(tenant, records):
    return index().upsert(vectors=records, namespace=namespace(tenant))


@trace("search")
def search(tenant, vector, groups, owner, limit=5):
    groups = list(groups)
    acl = {'$or': [{'allowed_groups': {'$in': groups}},
                   {'owner_sub': {'$eq': owner}}]}
    # Fetch extra candidates so stale vectors do not take every result slot.
    result = index().query(vector=vector, top_k=limit * 2, include_metadata=True,
                           namespace=namespace(tenant), filter=acl)
    candidates = []
    for match in result.matches:
        metadata = match.metadata or {}
        try:
            document_id = UUID(str(metadata.get('document_id')))
        except ValueError:
            continue
        candidates.append((document_id, match))
    if not candidates:
        return []

    document_ids = list({document_id for document_id, _ in candidates})
    with connection() as conn:
        rows = conn.execute("""
            SELECT id FROM documents
            WHERE tenant_id=%s AND id=ANY(%s) AND status='ready'
              AND (allowed_groups && %s::text[] OR owner_sub=%s)
        """, (tenant, document_ids, groups, owner)).fetchall()
    ready_ids = {row['id'] for row in rows}
    return [{'id': match.id, 'score': match.score, 'metadata': match.metadata}
            for document_id, match in candidates if document_id in ready_ids][:limit]

def delete_document(tenant, document_id):
    index().delete(
        filter={'document_id': {'$eq': document_id}},
        namespace=namespace(tenant),
    )
