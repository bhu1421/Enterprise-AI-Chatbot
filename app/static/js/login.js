const form = document.getElementById('loginForm');
const error = document.getElementById('loginError');
const submit = form.querySelector('button');

form.addEventListener('submit', async event => {
    event.preventDefault();
    error.textContent = '';
    submit.disabled = true;
    try {
        const response = await fetch(form.action, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(Object.fromEntries(new FormData(form)))
        });
        if (response.ok) {
            window.location.replace('/');
            return;
        }
        const data = await response.json();
        error.textContent = typeof data.detail === 'string' ? data.detail : 'Unable to sign in.';
    } catch {
        error.textContent = 'Unable to reach Atlas. Try again.';
    } finally {
        form.elements.password.value = '';
        submit.disabled = false;
    }
});
