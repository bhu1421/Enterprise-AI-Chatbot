
const $ = id => document.getElementById(id);
const isAdmin = document.body.dataset.admin === 'true';
const conversationKey = `atlas_conversation_id:${document.body.dataset.account}`;

let conversationId = null;
let chatRevision = 0;
let roomsRevision = 0;
let docsPage = 1;
let docsRevision = 0;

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
    $('sendChat').disabled = false;
    $('question').value = '';
    $('messages').replaceChildren();
    $('welcome').classList.remove('hidden');
}

$('newChat').onclick = () => {
    clearConversation();
    $('question').focus();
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

const conversationMessagesPath = id => `/api/conversations/${encodeURIComponent(id)}/messages`;

$('openChatRooms').onclick = () => {
    $('chatRoomsDialog').showModal();
    loadChatRooms();
};

async function loadChatRooms() {
    const revision = ++roomsRevision;
    const list = $('chatRoomList');
    const status = $('chatRoomStatus');
    status.textContent = 'Loading conversations…';
    try {
        const { conversations } = await api('/api/conversations');
        if (revision !== roomsRevision) return;
        list.replaceChildren();
        status.textContent = conversations.length ? '' : 'No saved conversations yet.';
        for (const room of conversations) {
            const item = document.createElement('li');
            const open = document.createElement('button');
            open.type = 'button';
            open.className = 'button button-quiet room-open';
            open.textContent = open.title = room.title;
            open.onclick = () => {
                $('chatRoomsDialog').close();
                if (room.conversation_id !== conversationId) openConversation(room.conversation_id);
            };
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'button button-quiet';
            remove.textContent = 'Delete';
            remove.setAttribute('aria-label', `Delete ${room.title}`);
            remove.onclick = async () => {
                if (!window.confirm('Delete this chat room and its messages?')) return;
                open.disabled = remove.disabled = true;
                try {
                    await api(conversationMessagesPath(room.conversation_id), { method: 'DELETE' });
                    if (conversationId === room.conversation_id) clearConversation();
                    item.remove();
                    await loadChatRooms();
                } catch (error) {
                    status.textContent = error.message;
                    open.disabled = remove.disabled = false;
                }
            };
            item.append(open, remove);
            list.append(item);
        }
    } catch (error) {
        if (revision === roomsRevision) status.textContent = error.message;
    }
}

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
    ['chat', 'profile', 'docs', 'admin', 'members'].forEach(x => {
        $(x + 'View')?.classList.toggle('hidden', x !== name);
        $(x + 'Tab')?.classList.toggle('active', x === name);
    });

    $('heading').textContent = {
        chat: 'Knowledge chat',
        profile: 'Profile',
        docs: 'Documents',
        admin: 'Workspace metrics',
        members: 'Members'
    }[name];

    if (name === 'docs') loadDocs();
    if (name === 'admin') loadMetrics();
}

$('chatTab').onclick = () => view('chat');
$('brandHome').onclick = e => { e.preventDefault(); view('chat'); };

if (!isAdmin) {
    $('profileTab').onclick = () => view('profile');
}

if (isAdmin) {
    $('docsTab').onclick = () => view('docs');
    $('adminTab').onclick = () => view('admin');
    $('refreshDocs').onclick = () => loadDocs(docsPage);
    $('previousDocs').onclick = () => loadDocs(docsPage - 1);
    $('nextDocs').onclick = () => loadDocs(docsPage + 1);
    $('refreshMetrics').onclick = loadMetrics;
    $('documentStatusFilter').addEventListener('change', () => loadDocs());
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

function sourceLabel(source) {
    return `[${source.index}] ${source.title} — page ${source.page}`;
}

function addMessage(content, kind, { sources = [], answerId, savedFeedback, target = $('messages') } = {}) {
    $('welcome').classList.add('hidden');
    const el = document.createElement('div');
    el.className = 'message ' + kind;
    el.textContent = content;

    if (sources.length) {
        const wrap = document.createElement('div');
        wrap.className = 'sources';

        sources.forEach(s => {
            if (!s.excerpt) {
                const reference = document.createElement('span');
                reference.className = 'source-reference';
                reference.textContent = sourceLabel(s);
                wrap.append(reference);
                return;
            }
            const d = document.createElement('details');
            const title = document.createElement('summary');
            title.textContent = sourceLabel(s);

            const excerpt = document.createElement('p');
            excerpt.textContent = s.excerpt;

            d.append(title, excerpt);
            wrap.append(d);
        });

        el.append(wrap);
    }

    if (answerId) {
        const feedback = document.createElement('div');
        feedback.className = 'feedback-form';
        feedback.setAttribute('role', 'group');
        feedback.setAttribute('aria-label', 'Was this answer helpful?');
        const question = document.createElement('p');
        question.className = 'feedback-question';
        question.textContent = 'Was this answer helpful?';
        let rating = savedFeedback?.rating ?? 0;

        const helpful = document.createElement('button');
        helpful.type = 'button';
        helpful.textContent = '\u{1F44D} Thumbs Up';
        const notHelpful = document.createElement('button');
        notHelpful.type = 'button';
        notHelpful.textContent = '\u{1F44E} Thumbs Down';
        const note = document.createElement('textarea');
        note.maxLength = 500;
        note.value = savedFeedback?.note ?? '';
        note.placeholder = 'Share additional feedback (optional)';
        note.setAttribute('aria-label', note.placeholder);
        const submit = document.createElement('button');
        submit.type = 'button';
        submit.textContent = savedFeedback ? 'Update feedback' : 'Submit feedback';
        const status = document.createElement('span');
        status.className = 'feedback-status';
        status.setAttribute('role', 'status');

        function setRating(value) {
            rating = value;
            helpful.classList.toggle('selected', rating === 1);
            notHelpful.classList.toggle('selected', rating === -1);
            helpful.setAttribute('aria-pressed', String(rating === 1));
            notHelpful.setAttribute('aria-pressed', String(rating === -1));
            submit.disabled = !rating;
        }
        helpful.onclick = () => setRating(1);
        notHelpful.onclick = () => setRating(-1);
        setRating(rating);

        submit.onclick = async () => {
            if (submit.disabled || !rating) return;
            submit.disabled = helpful.disabled = notHelpful.disabled = note.disabled = true;
            try {
                await api('/api/feedback', {
                    method: 'POST',
                    body: JSON.stringify({ answer_id: answerId, rating, note: note.value.trim() })
                });
                status.textContent = 'Thank you for your feedback.';
                submit.textContent = 'Update feedback';
            } catch (e) {
                status.textContent = e.message;
            } finally {
                submit.disabled = helpful.disabled = notHelpful.disabled = note.disabled = false;
            }
        };

        feedback.append(question, helpful, notHelpful, note, submit, status);
        el.append(feedback);
    }

    target.append(el);
    if (target === $('messages')) target.scrollTo({ top: target.scrollHeight, behavior: 'smooth' });
    return el;
}

async function openConversation(id) {
    clearConversation();
    const revision = chatRevision;
    rememberConversation(id);
    $('sendChat').disabled = true;
    const messages = $('messages');
    const loading = addMessage('Loading conversation…', 'assistant');
    try {
        const page = await api(conversationMessagesPath(id));
        if (revision !== chatRevision) return;
        loading.remove();
        if (!page.messages.length) {
            clearConversation();
            return;
        }
        const fragment = document.createDocumentFragment();
        for (const row of page.messages) {
            addMessage(row.content, row.role, {
                sources: row.sources || [], answerId: row.answer_id, savedFeedback: row.feedback, target: fragment
            });
        }
        messages.append(fragment);
        messages.scrollTop = messages.scrollHeight;
    } catch (error) {
        if (revision !== chatRevision) return;
        clearConversation();
        toast(error.message);
    } finally {
        if (revision === chatRevision) $('sendChat').disabled = false;
    }
}

// CHAT
$('chatForm').onsubmit = async e => {
    e.preventDefault();

    const draft = $('question');
    const q = draft.value.trim();
    if (!q || $('sendChat').disabled) return;

    const revision = chatRevision;
    const id = conversationId;
    $('sendChat').disabled = true;
    const pendingQuestion = addMessage(q, 'user');
    draft.value = '';

    const loading = addMessage('Searching approved documents...', 'assistant');

    try {
        const r = await api('/api/chat', {
            method: 'POST',
            body: JSON.stringify({
                question: q,
                conversation_id: id
            })
        });

        if (revision !== chatRevision) return;
        loading.remove();
        addMessage(r.answer, 'assistant', { sources: r.sources || [], answerId: r.answer_id });
        if (r.answer_id) rememberConversation(r.conversation_id);
    } catch (err) {
        if (revision === chatRevision) {
            loading.remove();
            if (!draft.value) {
                draft.value = q;
                pendingQuestion.remove();
                if (!$('messages').childElementCount) $('welcome').classList.remove('hidden');
                draft.focus();
            }
            toast(err.message);
        }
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
async function loadDocs(page = 1) {
    const revision = ++docsRevision;
    const selectedStatus = $('documentStatusFilter').value;
    const filter = selectedStatus === 'all' ? '' : `&status=${encodeURIComponent(selectedStatus)}`;
    $('previousDocs').disabled = $('nextDocs').disabled = true;
    try {
        const r = await api(`/api/documents?page=${page}${filter}`);
        if (revision !== docsRevision) return;
        if (!r.documents.length && page > 1) return loadDocs(page - 1);
        docsPage = page;
        $('previousDocs').disabled = page === 1;
        $('nextDocs').disabled = !r.has_more;
        $('docsPageLabel').textContent = `Page ${page}`;
        const root = $('docs');
        root.replaceChildren();
        if (!r.documents.length) {
            const empty = document.createElement('div');
            empty.className = 'empty-state';
            empty.textContent = selectedStatus === 'all' ? 'No documents yet.' : `No ${selectedStatus} documents.`;
            root.append(empty);
            return;
        }
        for (const d of r.documents) {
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
            row.append(icon, info, status);
            if (d.status === 'processing' || d.status === 'failed') {
                const retry = document.createElement('button');
                retry.type = 'button';
                retry.className = 'button button-quiet document-delete';
                retry.textContent = 'Retry upload';
                retry.setAttribute('aria-label', `Retry upload for ${d.title}`);
                retry.onclick = async () => {
                    retry.disabled = true;
                    showUploadStatus('Retrying document processing…');
                    try {
                        await completeDocumentUpload(d.id);
                        showUploadStatus('Document indexed and ready.');
                    } catch (error) {
                        showUploadStatus(error.message);
                        toast(error.message);
                    } finally {
                        await loadDocs(docsPage);
                    }
                };
                row.append(retry);
            }
            const remove = document.createElement('button');
            remove.type = 'button';
            remove.className = 'button button-quiet document-delete';
            remove.textContent = d.status === 'retired' ? 'Retry deletion' : 'Delete';
            remove.setAttribute('aria-label', `${remove.textContent} for ${d.title}`);
            remove.disabled = d.status === 'processing';
            remove.onclick = async () => {
                if (!window.confirm(`Delete "${d.title}" from Atlas? This removes the file and its search records.`)) return;
                remove.disabled = true;
                try {
                    await api(`/api/documents/${encodeURIComponent(d.id)}`, { method: 'DELETE' });
                    toast('Document deleted.');
                } catch (error) {
                    toast(error.message);
                } finally {
                    await loadDocs(docsPage);
                    remove.disabled = false;
                }
            };
            row.append(remove);
            root.append(row);
        }
    } catch (e) {
        if (revision === docsRevision) $('docs').textContent = e.message;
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
        const ratings = new Map((metrics.feedback || []).map(row => [row.rating, row.total]));
        renderRows('feedbackMetrics', [
            { label: 'Total positive feedback', value: ratings.get(1) ?? 0 },
            { label: 'Total negative feedback', value: ratings.get(-1) ?? 0 }
        ]);
    } catch (e) {
        $('metrics').textContent = e.message;
        $('feedbackMetrics').textContent = e.message;
    }
}

// DOCUMENT UPLOAD
function showUploadStatus(message) {
    const status = $('uploadStatus');
    status.textContent = message;
    status.hidden = !message;
}

const completeDocumentUpload = documentId => api('/api/documents/complete', {
    method: 'POST',
    body: JSON.stringify({ document_id: documentId })
});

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
    showUploadStatus('');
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
        showUploadStatus('Uploaded. Processing the document…');
        await completeDocumentUpload(r.document_id);
        showUploadStatus('Document indexed and ready.');
        $('uploadForm').reset();
        const fileLabel = document.querySelector('.file-picker');
        if (fileLabel) fileLabel.firstChild.textContent = 'Choose a file';
        await loadDocs();
    } catch (err) {
        showUploadStatus(`${stage}: ${err.message}`);
        console.error(`${stage} failed:`, err);
        loadDocs();
    } finally {
        submit.disabled = false;
    }
}
