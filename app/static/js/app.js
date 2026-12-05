
const $ = id => document.getElementById(id);
const isAdmin = document.body.dataset.admin === 'true';
const conversationKey = `atlas_conversation_id:${document.body.dataset.account}`;

let conversationId = null;
let chatRevision = 0;
let messagesBefore = null;
let conversationsBefore = null;
let historyRequest = 0;

const toast = msg => {
    const el = $('toast');
    el.textContent = msg;
    el.style.display = 'block';
    setTimeout(() => el.style.display = 'none', 4000);
};

function rememberConversation(id) {
    conversationId = id;
    if (id) sessionStorage.setItem(conversationKey, id);
    else sessionStorage.removeItem(conversationKey);
}

function clearConversation() {
    chatRevision += 1;
    rememberConversation(null);
    messagesBefore = null;
    $('olderMessages').hidden = true;
    $('olderMessages').disabled = false;
    $('sendChat').disabled = false;
    $('question').value = '';
    $('messages').replaceChildren();
    $('welcome').classList.remove('hidden');
}

$('newChat').onclick = () => {
    clearConversation();
    $('question').focus();
    toast('Started a new conversation');
};

const api = async (path, options = {}) => {
    const res = await fetch(path, {
        ...options,
        headers: {
            'Content-Type': 'application/json',
            ...(options.headers || {})
        }
    });
    if (res.status === 401) window.location.replace('/');
    const raw = await res.text();
    let data = {};
    try { data = raw ? JSON.parse(raw) : {}; } catch (_) { /* show proxy/server text below */ }
    if (!res.ok) {
        const bodyMessage = data.detail || data.message || raw.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
        throw Error(`HTTP ${res.status}${bodyMessage ? `: ${bodyMessage.slice(0, 220)}` : ` ${res.statusText}`}`);
    }
    return data;
};

$('signOut').onclick = async () => {
    const button = $('signOut');
    button.disabled = true;
    try {
        await api('/api/auth/logout', { method: 'POST' });
        sessionStorage.removeItem(conversationKey);
        window.location.replace('/');
    } catch (err) {
        toast(err.message);
        button.disabled = false;
    }
};

function view(name) {
    ['chat', 'history', 'profile', 'docs', 'approval', 'admin', 'members'].forEach(x => {
        $(x + 'View')?.classList.toggle('hidden', x !== name);
        $(x + 'Tab')?.classList.toggle('active', x === name);
    });

    $('heading').textContent = {
        chat: 'Knowledge chat',
        history: 'Chat history',
        profile: 'Profile',
        docs: 'Documents',
        approval: 'Review queue',
        admin: 'Workspace metrics',
        members: 'Members'
    }[name];

    if (name === 'docs') loadDocs();
    if (name === 'admin') loadMetrics();
    if (name === 'approval') loadApprovals();
    if (name === 'history') loadConversations();
}

$('chatTab').onclick = () => view('chat');
$('brandHome').onclick = e => { e.preventDefault(); view('chat'); };
$('moreConversations').onclick = () => loadConversations(conversationsBefore);

if (!isAdmin) {
    $('historyTab').onclick = () => view('history');
    $('profileTab').onclick = () => view('profile');
}

if (isAdmin) {
    $('openChatHistory').onclick = () => view('history');
    $('docsTab').onclick = () => view('docs');
    $('adminTab').onclick = () => view('admin');
    $('refreshDocs').onclick = loadDocs;
    $('refreshMetrics').onclick = loadMetrics;
    $('approvalTab').onclick = () => view('approval');
    $('refreshApprovals').onclick = loadApprovals;
    $('documentStatusFilter').addEventListener('change', loadDocs);
    $('file').addEventListener('change', event => {
        const file = event.target.files[0];
        const label = event.target.closest('.file-picker');
        if (file) label.firstChild.textContent = file.name;
    });
    $('uploadForm').onsubmit = uploadDocument;
    $('membersTab').onclick = () => view('members');
    $('memberForm').onsubmit = async event => {
        event.preventDefault();
        const form = event.currentTarget;
        const button = form.querySelector('button[type="submit"]');
        const status = $('memberStatus');
        status.textContent = '';
        status.classList.remove('error');
        button.disabled = true;
        try {
            const member = await api(form.action, {
                method: 'POST',
                body: JSON.stringify(Object.fromEntries(new FormData(form)))
            });
            form.reset();
            status.textContent = `${member.username} can now sign in.`;
        } catch (error) {
            status.classList.add('error');
            status.textContent = error.message;
        } finally {
            button.disabled = false;
        }
    };
}

function addMessage(content, kind, sources = [], target = $('messages')) {
    $('welcome').classList.add('hidden');
    const el = document.createElement('div');
    el.className = 'message ' + kind;
    el.textContent = content;

    if (sources.length) {
        const wrap = document.createElement('div');
        wrap.className = 'sources';

        sources.forEach(s => {
            const d = document.createElement('details');
            const title = document.createElement('summary');

            title.textContent =
                `[${s.index}] ${s.title} — page ${s.page}`;

            const excerpt = document.createElement('p');
            excerpt.textContent = s.excerpt;

            d.append(title, excerpt);
            wrap.append(d);
        });

        el.append(wrap);

        const feedback = document.createElement('div');
        feedback.className = 'feedback-form';
        let rating = 0;

        const helpful = document.createElement('button');
        helpful.type = 'button';
        helpful.textContent = '\u{1F44D} Helpful';
        helpful.setAttribute('aria-label', 'Thumbs up: helpful');
        const notHelpful = document.createElement('button');
        notHelpful.type = 'button';
        notHelpful.textContent = '\u{1F44E} Not helpful';
        notHelpful.setAttribute('aria-label', 'Thumbs down: not helpful');
        [helpful, notHelpful].forEach(button => {
            button.className = 'feedback-rating';
            button.onclick = () => {
                rating = button === helpful ? 1 : -1;
                helpful.classList.toggle('selected', rating === 1);
                notHelpful.classList.toggle('selected', rating === -1);
            };
        });

        const note = document.createElement('textarea');
        note.maxLength = 500;
        note.placeholder = 'Write a review (optional)';
        const submit = document.createElement('button');
        submit.type = 'button';
        submit.className = 'feedback-submit';
        submit.textContent = 'Send feedback';
        const status = document.createElement('span');
        status.className = 'feedback-status';

        submit.onclick = async () => {
            submit.disabled = true;
            try {
                await api('/api/feedback', {
                    method: 'POST',
                    body: JSON.stringify({ rating, note: note.value.trim() })
                });
                status.textContent = 'Feedback saved';
                helpful.disabled = notHelpful.disabled = note.disabled = true;
            } catch (e) {
                submit.disabled = false;
                status.textContent = e.message;
            }
        };

        feedback.append(helpful, notHelpful, note, submit, status);
        el.append(feedback);
    }

    target.append(el);
    if (target === $('messages')) target.scrollTo({ top: target.scrollHeight, behavior: 'smooth' });
    return el;
}

async function loadConversations(before = null) {
    const request = ++historyRequest;
    const list = $('conversationList');
    const status = $('historyStatus');
    const more = $('moreConversations');
    if (before === null) {
        conversationsBefore = null;
        list.replaceChildren();
        more.hidden = true;
    }
    status.textContent = 'Loading conversations…';
    more.disabled = true;
    try {
        const page = await api(`/api/conversations${before ? `?before=${encodeURIComponent(before)}` : ''}`);
        if (request !== historyRequest) return;

        for (const item of page.conversations) {
            const row = document.createElement('button');
            row.type = 'button';
            row.className = 'conversation-row';
            row.onclick = () => openConversation(item.conversation_id);
            const title = document.createElement('strong');
            title.textContent = item.title;
            const updated = document.createElement('time');
            updated.dateTime = item.updated_at;
            updated.textContent = new Date(item.updated_at).toLocaleDateString();
            row.append(title, updated);
            list.append(row);
        }
        conversationsBefore = page.next_before;
        status.textContent = list.childElementCount ? '' : 'No saved conversations yet.';
    } catch (error) {
        if (request === historyRequest) status.textContent = error.message;
    } finally {
        if (request === historyRequest) {
            more.disabled = false;
            more.hidden = conversationsBefore === null;
        }
    }
}

function addHistoryMessages(rows) {
    const fragment = document.createDocumentFragment();
    for (const row of rows) addMessage(row.content, row.role, [], fragment);
    return fragment;
}

async function openConversation(id) {
    clearConversation();
    const revision = chatRevision;
    view('chat');
    $('sendChat').disabled = true;
    const loading = addMessage('Loading conversation…', 'assistant');
    try {
        const page = await api(`/api/conversations/${encodeURIComponent(id)}/messages`);
        if (revision !== chatRevision) return;
        if (!page.messages.length) throw Error('This conversation has no saved messages.');

        const messages = $('messages');
        messages.replaceChildren(addHistoryMessages(page.messages));
        messages.scrollTop = messages.scrollHeight;
        rememberConversation(id);
        messagesBefore = page.next_before;
        $('olderMessages').hidden = messagesBefore === null;
    } catch (error) {
        if (revision !== chatRevision) return;
        loading.remove();
        $('welcome').classList.remove('hidden');
        toast(error.message);
    } finally {
        if (revision === chatRevision) $('sendChat').disabled = false;
    }
}

$('olderMessages').onclick = async () => {
    if (!conversationId || !messagesBefore) return;
    const revision = chatRevision;
    const button = $('olderMessages');
    button.disabled = true;
    try {
        const page = await api(`/api/conversations/${encodeURIComponent(conversationId)}/messages?before=${encodeURIComponent(messagesBefore)}`);
        if (revision !== chatRevision) return;

        const messages = $('messages');
        const height = messages.scrollHeight;
        const top = messages.scrollTop;
        messages.prepend(addHistoryMessages(page.messages));
        messages.scrollTop = top + messages.scrollHeight - height;
        messagesBefore = page.next_before;
        button.hidden = messagesBefore === null;
    } catch (error) {
        if (revision === chatRevision) toast(error.message);
    } finally {
        if (revision === chatRevision) button.disabled = false;
    }
};

// CHAT
$('chatForm').onsubmit = async e => {
    e.preventDefault();

    const q = $('question').value.trim();
    if (!q || $('sendChat').disabled) return;

    const revision = chatRevision;
    $('sendChat').disabled = true;
    addMessage(q, 'user');
    $('question').value = '';

    const loading = addMessage('Searching approved documents...', 'assistant');

    try {
        const r = await api('/api/chat', {
            method: 'POST',
            body: JSON.stringify({
                question: q,
                conversation_id: conversationId
            })
        });

        if (revision !== chatRevision) return;
        if (r.conversation_id && r.status !== 'guardrail_blocked') rememberConversation(r.conversation_id);

        loading.remove();
        addMessage(r.answer, 'assistant', r.sources || []);

        if (isAdmin && r.status === 'pending_approval') {
            const btn = document.createElement('button');

            btn.textContent = 'Review approval request →';
            btn.onclick = () => view('approval');

            $('messages').lastElementChild.append(btn);
        }
    } catch (err) {
        if (revision === chatRevision) loading.textContent = err.message;
    } finally {
        if (revision === chatRevision) $('sendChat').disabled = false;
    }
};

const lastConversation = sessionStorage.getItem(conversationKey);
if (lastConversation) openConversation(lastConversation);

// Suggested questions
document.querySelectorAll('[data-q]').forEach(b => {
    b.onclick = () => {
        $('question').value = b.dataset.q;
        $('question').focus();
    };
});

// DOCUMENTS
async function loadDocs() {
    try {
        const r = await api('/api/documents');
        const root = $('docs');
        root.replaceChildren();
        const selectedStatus = $('documentStatusFilter').value;
        const visibleDocuments = selectedStatus === 'all'
            ? r.documents
            : r.documents.filter(document => String(document.status).toLowerCase() === selectedStatus);
        if (!visibleDocuments.length) {
            const empty = document.createElement('div');
            empty.className = 'empty-state';
            empty.textContent = r.documents.length
                ? `No ${selectedStatus} documents.`
                : 'No documents yet. Upload an approved file to build your knowledge library.';
            root.append(empty);
            return;
        }
        for (const d of visibleDocuments) {
            const row = document.createElement('article');
            row.className = 'document-row';
            const icon = document.createElement('span');
            icon.className = 'document-icon';
            icon.textContent = (d.title.split('.').pop() || 'DOC').toUpperCase().slice(0, 3);
            const info = document.createElement('span');
            info.className = 'document-info';
            const title = document.createElement('strong');
            title.textContent = d.title;
            const version = document.createElement('small');
            version.textContent = `Version ${d.current_version}`;
            info.append(title, version);
            const status = document.createElement('span');
            status.className = `doc-status ${String(d.status).toLowerCase()}`;
            status.textContent = d.status;
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'button document-delete';
            remove.textContent = 'Request deletion';
            remove.setAttribute('aria-label', `Request deletion of ${d.title}`);
            remove.onclick = async () => {
                if (!window.confirm(`Send a deletion request for "${d.title}" for administrator review?`)) return;
                remove.disabled = true;
                try {
                    await api(`/api/documents/${encodeURIComponent(d.id)}/delete-request`, { method: 'POST' });
                    toast('Deletion request sent for administrator review');
                    await loadDocs();
                } catch (e) {
                    remove.disabled = false;
                    toast(e.message);
                }
            };
            row.append(icon, info, status);
            if (d.can_delete) row.append(remove);
            root.append(row);
        }
    } catch (e) {
        $('docs').textContent = e.message;
    }
}

// METRICS
async function loadMetrics() {
    try {
        const [metrics, guardrails] = await Promise.all([
            api('/api/admin/metrics'),
            api('/api/admin/guardrails')
        ]);
        const renderRows = (rootId, rows, emptyText) => {
            const root = $(rootId);
            root.replaceChildren();
            if (!rows.length) {
                const empty = document.createElement('span');
                empty.className = 'empty-state';
                empty.textContent = emptyText;
                root.append(empty);
                return;
            }
            for (const item of rows) {
                const row = document.createElement('div');
                row.className = 'metric-row';
                const label = document.createElement('span');
                label.textContent = item.label;
                const value = document.createElement('strong');
                value.textContent = item.value;
                row.append(label, value);
                root.append(row);
            }
        };
        const documentRows = metrics.documents || [];
        const total = documentRows.reduce((sum, row) => sum + Number(row.total || 0), 0);
        renderRows('metrics', [
            { label: 'Total documents', value: total },
            ...documentRows.map(row => ({ label: `${row.status} documents`, value: row.total }))
        ], 'No documents have been uploaded yet.');
        renderRows('guardrailMetrics', (guardrails.events || []).map(row => ({
            label: String(row.action).replaceAll('_', ' '),
            value: row.total
        })), 'No guardrail events recorded.');
    } catch (e) {
        $('metrics').textContent = e.message;
    }
}

// DOCUMENT UPLOAD
async function uploadDocument(e) {
    e.preventDefault();
    const f = $('file').files[0];
    if (!f) return;
    if (f.size > 10485760) {
        toast('Maximum file size is 10 MB');
        return;
    }

    let stage = 'Request an upload URL';
    const submit = e.currentTarget.querySelector('button[type="submit"]');
    submit.disabled = true;
    try {
        const r = await api('/api/documents/uploads', {
            method: 'POST',
            body: JSON.stringify({ filename: f.name })
        });

        stage = 'Upload file to S3';
        const up = await fetch(r.upload_url, {
            method: 'PUT',
            headers: r.headers,
            body: f
        });
        if (!up.ok) {
            const body = await up.text();
            throw Error(`S3 returned HTTP ${up.status}${body ? `: ${body.slice(0, 180)}` : ''}`);
        }

        stage = 'Process and index document';
        toast('Uploaded. Processing the document...');
        await api('/api/documents/complete', {
            method: 'POST',
            body: JSON.stringify({ document_id: r.document_id })
        });
        toast('Document indexed and ready.');
        $('uploadForm').reset();
        const fileLabel = document.querySelector('.file-picker');
        if (fileLabel) fileLabel.firstChild.textContent = 'Choose a file';
        await loadDocs();
    } catch (err) {
        toast(`${stage}: ${err.message}`);
        console.error(`${stage} failed:`, err);
        loadDocs();
    } finally {
        submit.disabled = false;
    }
}

// APPROVALS
async function loadApprovals() {
    const root = $('approvalList');
    root.textContent = 'Loading approvals...';

    try {
        const response = await api('/api/approvals');

        if (!Array.isArray(response.approvals)) {
            throw Error(
                'Unexpected API response: approvals list missing'
            );
        }

        const approvals = response.approvals;

        const pending = approvals.filter(
            a => String(a.status).trim().toLowerCase() === 'pending'
        ).length;

        $('approvalSummary').textContent =
            `${pending} pending · ${approvals.length} total (most recent 100)`;

        root.replaceChildren();

        if (!approvals.length) {
            root.textContent =
                'No approval requests yet. Try asking the chatbot to delete a document.';
            return;
        }

        for (const a of approvals) {
            const card = document.createElement('article');
            card.className = 'approval-card';

            const header = document.createElement('div');
            header.className = 'approval-header';

            const title = document.createElement('strong');
            title.textContent = a.question;

            const badge = document.createElement('span');
            badge.className = 'approval-status ' + a.status;
            badge.textContent = a.status;

            header.append(title, badge);
            card.append(header);

            const meta = document.createElement('p');
            meta.textContent =
                `Requested by ${a.requester} · ${new Date(a.created_at).toLocaleString()}`;

            card.append(meta);

            if (
                isAdmin && String(a.status).trim().toLowerCase() === 'pending'
            ) {
                const actions = document.createElement('div');
                actions.className = 'approval-actions';

                for (const [label, approve] of [
                    ['Approve', true],
                    ['Reject', false]
                ]) {
                    const button = document.createElement('button');
                    button.textContent = label;

                    button.className = approve
                        ? 'approve-button'
                        : 'reject-button';

                    button.onclick = async () => {
                        const decision = approve ? 'approve' : 'reject';

                        const prompt = approve && a.action === 'delete_document'
                            ? `Approve deletion of this document from S3 and Pinecone? This cannot be undone.`
                            : `Are you sure you want to ${decision} this request?`;
                        if (!confirm(prompt)) {
                            return;
                        }

                        button.disabled = true;

                        try {
                            const r = await api(
                                `/api/approvals/${encodeURIComponent(a.id)}/decision`,
                                {
                                    method: 'POST',
                                    body: JSON.stringify({ approve })
                                }
                            );

                            toast(r.status === 'executed'
                                ? 'Approved: document deleted from S3 and Pinecone.'
                                : r.message || `Request ${r.status}.`);

                            await loadApprovals();

                        } catch (e) {
                            toast(e.message);
                            button.disabled = false;
                        }
                    };

                    actions.append(button);
                }

                card.append(actions);

            } else if (a.status !== 'pending') {
                const info = document.createElement('p');

                const outcome = a.status === 'executed'
                    ? 'Document deleted from S3 and Pinecone.'
                    : a.status === 'execution_failed'
                        ? 'Deletion failed. Check server logs and submit a new request to retry.'
                        : a.action === 'delete_document' ? 'No deletion performed.' : 'No action executed.';
                info.textContent =
                    `Reviewed by ${a.reviewer || 'unknown'} · ${a.reviewed_at ? new Date(a.reviewed_at).toLocaleString() : ''} · ${outcome}`;

                card.append(info);
            }

            root.append(card);
        }

    } catch (e) {
        root.textContent =
            `Unable to load approvals: ${e.message}. Check /api/approvals and your Uvicorn terminal.`;

        console.error('Approvals loading failed:', e);
    }
}
