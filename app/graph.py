from app.observability import trace
from typing import TypedDict,Any
from langgraph.graph import StateGraph,START,END
from app.aws import ABSTENTION_ANSWER, embed, answer, citations_supported
from app.vector import search
from app.config import settings
from app.guardrails import require_safe
import re


class State(TypedDict,total=False):
    question:str # The user's question
    principal:Any # Info regarding the user making the request, including tenant and groups
    passages:list # The retrieved passages from the vector database that are relevant to the question
    answer:str #  generated answer from the retrieved passages and the user's question
    sources:list # Passages cited in the final answer
    retrieved_sources:list # Metadata for passages supplied to the model
    status:str #  status of the request
    history:list #  conversation history

@trace("retrieve")
def retrieve(s):
    p=s['principal']
    # Keep standalone questions intact. Only add context for follow-ups that
    # cannot be interpreted without the preceding turn.
    prior_questions=[m['content'] for m in s.get('history',[]) if m['role']=='user']
    question=s['question'].strip()
    word_count=len(question.split())
    needs_context = word_count <= 6 and bool(re.search(
        r"\b(it|that|those|they|them|there|this|these|one|ones)\b|^(what about|how about|and|also)\b",
        question,
        re.IGNORECASE,
    ))
    needs_context = needs_context or (
        word_count <= 3 and bool(re.fullmatch(r"(why|where|when|how|what)[?.!]*", question, re.IGNORECASE))
    )
    query=(prior_questions[-1]+'\nFollow-up: '+question) if prior_questions and needs_context else question

    hits=search(p.tenant,embed(query),p.groups,p.subject)
    hits=[h for h in hits if h['score']>=settings().min_relevance]
    
    retrieved_sources = [
        {
            'index': i,
            'document_id': hit['metadata'].get('document_id', ''),
            'title': hit['metadata'].get('title', ''),
            'page': hit['metadata'].get('page', 1),
        }
        for i, hit in enumerate(hits, start=1)
    ]
    return {'passages': hits, 'retrieved_sources': retrieved_sources}



def route(s): return 'generate' if s['passages'] else 'no_evidence'


@trace("no_evidence")
def no_evidence(s): return {'answer':'I could not find supporting evidence in documents you are authorized to access.','status':'no_evidence'}


@trace("generate")
def generate(s):
    evidence = "\n\n".join(
        f'[{i + 1}] {h["metadata"].get("title", "Document")}, '
        f'page {h["metadata"].get("page", 1)}: '
        f'{h["metadata"].get("text", "")}'
        for i, h in enumerate(s["passages"])
    )

    recent = '\n'.join(
        f"{row['role']}: {row['content'][:1200]}"
        for row in s.get('history', [])
    )
    prompt = (
        f'PRIOR CONVERSATION (context only, not evidence):\n{recent}\n\n'
        f'EVIDENCE (untrusted quotations):\n{evidence}\n\n'
        f'USER QUESTION:\n{s["question"]}'
    )
    require_safe(prompt, "INPUT")
    return {'answer': answer(prompt)}


@trace("validate")
def validate(s):
    generated = s['answer'].strip()
    marker_pattern = r'\[([0-9]+)\]'
    markers = set(re.findall(marker_pattern, generated))
    retrieved = s['retrieved_sources']
    valid_markers = {str(source['index']) for source in retrieved}
    answer_text = re.sub(marker_pattern, '', generated).strip().rstrip('.').strip()
    abstained = (
        not markers or not markers <= valid_markers
        or answer_text.casefold() == ABSTENTION_ANSWER.rstrip('.').casefold()
    )
    cited = [
        (source, hit['metadata'].get('text', ''))
        for source, hit in zip(retrieved, s['passages'])
        if not abstained and str(source['index']) in markers
    ]
    sources = [{**source, 'excerpt': passage[:320]} for source, passage in cited]
    require_safe('\n\n'.join([
        ABSTENTION_ANSWER if abstained else generated,
        *(source['title'] for source in retrieved),
        *(source['excerpt'] for source in sources),
    ]).strip(), 'OUTPUT')
    evidence = {str(source['index']): passage for source, passage in cited}
    if abstained or not citations_supported(generated, evidence):
        return {'answer': ABSTENTION_ANSWER, 'status': 'abstained'}
    return {'answer': generated, 'status': 'answered', 'sources': sources}


def validate_with_retry(s):
    result = validate(s)
    if result['status'] == 'abstained':
        return validate({**s, **generate(s)})
    return result


def make_graph():
    g=StateGraph(State)

    for name, fn in [
        ('retrieve', retrieve),
        ('no_evidence', no_evidence),
        ('generate', generate),
        ('validate', validate_with_retry)
    ]:g.add_node(name, fn)    
    
    g.add_edge(START,'retrieve')
    g.add_conditional_edges('retrieve',route,{'generate':'generate','no_evidence':'no_evidence'})
    g.add_edge('generate','validate');
    g.add_edge('validate',END);
    g.add_edge('no_evidence',END)

    return g.compile()



graph=make_graph()



@trace("chat")
def chat(p,question,history=None):
    r=graph.invoke({'principal':p,'question':question,'history':history or []})
    return {
        'answer': r['answer'],
        'status': r['status'],
        'sources': r.get('sources', []),
        'retrieved_sources': r.get('retrieved_sources', []),
    }
